"""Teacher data: Qwen3-4B (no thinking) writes Python (PoT) solutions in exactly the student's prompt format.

  python scripts/teacher_generate.py --source train      # train part only (validation rows never used)
  python scripts/teacher_generate.py --source synth      # synthetic problems from scripts/make_synthetic.py

train: a solution is kept only if its executed answer equals the gold answer (greedy first, then up to
--retries sampled attempts for the failures).
synth: problems have no gold answer; a problem is kept only if the PoT answer of the teacher agrees with an
independent chain-of-thought answer of the same teacher (agreement filter).
Output: data/teacher_<source>.jsonl with id, skill, statement, answer, solution.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA, answer_from_code, chat_text, extract_answer, generate, load_model, load_split  # noqa
from src.prompts import cot, pot  # noqa: E402


def clean(sol):
    """Keep only the code block so that the student learns a compact, executable answer."""
    from src.common import extract_code
    code = extract_code(sol)
    return f"```python\n{code.strip()}\n```" if code else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="train", choices=["train", "val", "synth"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    if args.source in ("train", "val"):
        df = load_split()[0 if args.source == "train" else 1]
    else:
        df = pd.read_csv(DATA / "synthetic.csv", dtype=str, keep_default_na=False)
    model, tok = load_model("qwen")
    texts = [chat_text(tok, pot(r), qwen=True) for _, r in df.iterrows()]
    gens = [g[0] for g in generate(model, tok, texts, max_new_tokens=640, batch_size=args.bs, desc="teacher-pot",
                                 cache_path=DATA / f"_cache_{args.source}_pot.jsonl")]
    preds = [answer_from_code(g, r["statement"]) for g, (_, r) in zip(gens, df.iterrows())]

    keep = {}
    if args.source in ("train", "val"):
        for i, (g, p, (_, r)) in enumerate(zip(gens, preds, df.iterrows())):
            if p == r["answer"] and clean(g):
                keep[i] = clean(g)
        print(f"greedy verified {len(keep)}/{len(df)}", flush=True)
        miss = [i for i in range(len(df)) if i not in keep]
        if miss and args.retries:
            sg = generate(model, tok, [texts[i] for i in miss], max_new_tokens=640, batch_size=args.bs,
                          do_sample=True, temperature=0.8, num_return_sequences=args.retries, desc="teacher-retry",
                          cache_path=DATA / f"_cache_{args.source}_retry.jsonl")
            for i, outs in zip(miss, sg):
                r = df.iloc[i]
                for g in outs:
                    if answer_from_code(g, r["statement"]) == r["answer"] and clean(g):
                        keep[i] = clean(g)
                        break
        print(f"after retries verified {len(keep)}/{len(df)}", flush=True)
        answers = df.answer.tolist()
    else:
        def school_like(ans, skill):
            # random numbers can make a problem "unschool-like" (e.g. 79 km at 6 km/h); keep integer answers,
            # short decimals, and fractions only where the skill itself is about fractions / division by 10^k
            if ans is None or ans.startswith("-"):
                return False
            if "/" in ans:
                return skill in ("F-MIXED", "F-REDUCE", "D-MUL10")
            return "." not in ans or len(ans.split(".")[1]) <= 4
        ok = [i for i, p in enumerate(preds) if school_like(p, df.iloc[i]["skill"]) and clean(gens[i])]
        print(f"synthetic with school-like PoT answers {len(ok)}/{len(df)}", flush=True)
        cg = generate(model, tok, [chat_text(tok, cot(df.iloc[i]), qwen=True) for i in ok], max_new_tokens=768,
                      batch_size=args.bs, desc="teacher-cot-check",
                      cache_path=DATA / f"_cache_{args.source}_cot.jsonl")
        answers = [None] * len(df)
        for i, g in zip(ok, cg):
            if extract_answer(g[0], df.iloc[i]["statement"]) == preds[i]:
                keep[i] = clean(gens[i])
                answers[i] = preds[i]
        print(f"synthetic kept (PoT == CoT) {len(keep)}/{len(df)}", flush=True)

    out = DATA / f"teacher_{args.source}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for i, sol in sorted(keep.items()):
            r = df.iloc[i]
            f.write(json.dumps({"id": r["id"], "skill": r["skill"], "statement": r["statement"],
                                "answer": answers[i], "solution": sol}, ensure_ascii=False) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
