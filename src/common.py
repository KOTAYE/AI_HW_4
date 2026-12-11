"""Shared utilities for HW4: data, answer parsing / canonical formatting, model loading, batched generation,
and execution of model-written Python code (tool use)."""
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
os.environ.setdefault("HF_HOME", "D:/hf_cache")

MODELS = {
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "gemma": "google/gemma-3-4b-it",
    "qwen": "Qwen/Qwen3-4B",
}


# ----------------------------------------------------------------------------------------------- data
def load_split():
    """Fixed validation split (scripts/make_split.py): returns (train_part, val) data frames."""
    tr = pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False)
    val_ids = set((DATA / "val_ids.txt").read_text().split())
    return tr[~tr.id.isin(val_ids)].reset_index(drop=True), tr[tr.id.isin(val_ids)].reset_index(drop=True)


def load_test():
    return pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)


# ------------------------------------------------------------------------------- answer formatting
DEC_IN_TEXT = re.compile(r"\d[,.]\d")


def to_fraction(s):
    """Parse a number written by the model ('1 220', '17,7', '3/4', '2 1/3', '-5') into a Fraction."""
    s = s.strip().replace("\u00a0", " ").replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d)[ \u202f'](?=\d{3}\b)", "", s)  # thousands separators
    s = s.replace(",", ".")
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number
    if m:
        whole, num, den = map(int, m.groups())
        sign = -1 if whole < 0 else 1
        return Fraction(whole) + sign * Fraction(num, den)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    return Fraction(s)


def is_finite_decimal(f):
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def fmt_decimal(f):
    sign = "-" if f < 0 else ""
    f = abs(f)
    k = 0
    while (f * 10**k).denominator != 1:
        k += 1
    n = int(f * 10**k)
    s = str(n).rjust(k + 1, "0")
    s = s if k == 0 else s[:-k] + "." + s[-k:]
    return sign + s


def canonical(value, statement=""):
    """Canonical answer string. A non-integer is written as a decimal when the statement itself contains a
    decimal number (and the value is a finite decimal), otherwise as a reduced fraction a/b. This mirrors the
    convention of train.csv (checked in scripts/make_split.py): it only chooses the notation, never the value."""
    f = value if isinstance(value, Fraction) else to_fraction(str(value))
    if f.denominator == 1:
        return str(f.numerator)
    if DEC_IN_TEXT.search(statement) and is_finite_decimal(f):
        return fmt_decimal(f)
    return f"{f.numerator}/{f.denominator}"


NUM = r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?"
ANS_RE = re.compile(r"(?:Відповідь|Answer|ВІДПОВІДЬ)\s*[:：]?\s*\**\s*(?:\$?\\boxed\{)?\s*(" + r"-?\d+\s+\d+\s*/\s*\d+|" + NUM + ")")


def extract_answer(text, statement=""):
    """Number after the last 'Відповідь:'; falls back to \\boxed{} and then to the last number in the text."""
    text = text.replace("**", "")
    m = list(ANS_RE.finditer(text))
    cands = [m[-1].group(1)] if m else []
    if not cands:
        b = re.findall(r"\\boxed\{([^}]*)\}", text)
        if b:
            cands = re.findall(NUM, b[-1])[-1:]
    if not cands:
        cands = re.findall(NUM, text)[-1:]
    for c in cands:
        try:
            return canonical(c, statement)
        except (ValueError, ZeroDivisionError):
            pass
    return None


# -------------------------------------------------------------------------------------- tool use
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

RUNNER = r'''
import sys, json, io, contextlib, math
from fractions import Fraction as _Fraction


def _exact(x):
    # school numbers are written in decimal: Fraction(5.7) means 57/10, not the binary float; "5,7" means 5.7
    if isinstance(x, float):
        return _Fraction(repr(x))
    if isinstance(x, str):
        return _Fraction(x.strip().replace(",", ".").replace(" ", ""))
    return _Fraction(x)


class Fraction(_Fraction):
    def __new__(cls, numerator=0, denominator=None):
        v = _exact(numerator) if denominator is None else _exact(numerator) / _exact(denominator)
        return _Fraction(v)


src = open(sys.argv[1], encoding="utf-8").read()
import re
src = re.sub(r"^(\s*)from fractions import .*$", r"\1pass", src, flags=re.M)
src = re.sub(r"\bfractions\.Fraction\b", "Fraction", src)
g = {"Fraction": Fraction, "math": math, "__name__": "__main__"}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(src, g)
    ans = g.get("answer", None)
    if ans is None:
        out = buf.getvalue().strip().splitlines()
        ans = out[-1] if out else None
    if isinstance(ans, float):
        ans = Fraction(repr(round(ans, 9)))
    print(json.dumps({"ok": True, "answer": str(ans)}))
except Exception as e:
    print(json.dumps({"ok": False, "error": type(e).__name__ + ": " + str(e)[:200]}))
'''


def extract_code(text):
    m = CODE_RE.findall(text)
    if m:
        return m[-1]
    if "answer" in text and "=" in text:  # unterminated block
        return text.split("```python")[-1].split("```")[0]
    return None


def run_code(code, timeout=10):
    """Execute model-written code in a separate isolated Python process; returns the value of `answer`."""
    if not code:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", "-c", RUNNER, path], capture_output=True, text=True,
                           timeout=timeout, encoding="utf-8")
        res = json.loads(r.stdout.strip().splitlines()[-1])
        return res.get("answer") if res["ok"] else None
    except Exception:
        return None
    finally:
        os.unlink(path)


def run_codes(codes, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_code, codes))


def answer_from_code(text, statement=""):
    val = run_code(extract_code(text))
    if val is None:
        return None
    try:
        return canonical(val, statement)
    except (ValueError, ZeroDivisionError):
        return None


# ------------------------------------------------------------------------------------------ models
def load_model(name, adapter=None, four_bit=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    path = MODELS.get(name, name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    kw = dict(dtype=torch.bfloat16, device_map={"": 0})
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
    cls = AutoModelForImageTextToText if "gemma" in path.lower() or "mamay" in path.lower() else AutoModelForCausalLM
    model = cls.from_pretrained(path, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def chat_text(tok, messages, qwen=False):
    kw = {"enable_thinking": False} if qwen else {}
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)


def generate(model, tok, texts, max_new_tokens=512, batch_size=16, do_sample=False, temperature=0.7,
             num_return_sequences=1, desc="gen", cache_path=None):
    """Batched generation over chat-formatted texts (sorted by length to reduce padding).
    Returns a list (one per text) of lists of `num_return_sequences` completions."""
    import torch
    from tqdm import tqdm

    stop = [tok.eos_token_id]
    for t in ("<end_of_turn>", "<|im_end|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            stop.append(i)
    # On Windows the driver silently spills GPU memory into system RAM (10x slower) instead of raising OOM.
    # Cap PyTorch's allocator so we get a real OOM, and then split the batch.
    if not getattr(generate, "_capped", False):
        free, total = torch.cuda.mem_get_info()
        used_by_others = total - free - torch.cuda.memory_reserved()
        torch.cuda.set_per_process_memory_fraction(max(0.5, (total - used_by_others - 600 * 2**20) / total))
        generate._capped = True

    out = [None] * len(texts)
    done = {}
    if cache_path and os.path.exists(cache_path):  # resume after an interruption
        for line in open(cache_path, encoding="utf-8"):
            j = json.loads(line)
            done[j["i"]] = j["out"]
    for i, o in done.items():
        out[i] = o
    order = sorted((i for i in range(len(texts)) if i not in done), key=lambda i: -len(texts[i]))

    def run(idx):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        g, oom = None, False
        try:
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                   temperature=temperature if do_sample else None,
                                   top_p=0.95 if do_sample else None, top_k=None,
                                   num_return_sequences=num_return_sequences, eos_token_id=stop,
                                   pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            oom = True  # handled outside the except block: the traceback keeps the activations alive
        if oom:
            del enc, g
            gc.collect()
            torch.cuda.empty_cache()
            if len(idx) == 1:  # a single sequence does not fit: give up on it rather than crash the run
                return [[""] * num_return_sequences]
            h = len(idx) // 2
            return run(idx[:h]) + run(idx[h:])
        g = g[:, enc["input_ids"].shape[1]:]
        dec = tok.batch_decode(g, skip_special_tokens=True)
        del g, enc
        torch.cuda.empty_cache()
        return [dec[j * num_return_sequences:(j + 1) * num_return_sequences] for j in range(len(idx))]

    bs = max(1, batch_size // num_return_sequences)
    cache = open(cache_path, "a", encoding="utf-8") if cache_path else None
    for s in tqdm(range(0, len(order), bs), desc=desc, mininterval=30):
        idx = order[s:s + bs]
        for i, o in zip(idx, run(idx)):
            out[i] = o
            if cache:
                cache.write(json.dumps({"i": i, "out": o}, ensure_ascii=False) + "\n")
        if cache:
            cache.flush()
    if cache:
        cache.close()
    return out
