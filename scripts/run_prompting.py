"""Evaluate one model with one or more prompting strategies on the fixed validation split (or predict on test).

  python scripts/run_prompting.py --model mamay --strategies direct cot pot fewshot
  python scripts/run_prompting.py --model mamay --strategies cot --sc 5        # self-consistency, 5 samples
  python scripts/run_prompting.py --model mamay --adapter models/lora_mamay --strategies cot --tag lora
Generations go to results/gens/<model>[_<tag>]_<strategy>_<split>.jsonl, accuracies to results/val_scores.csv.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RESULTS, answer_from_code, chat_text, extract_answer, generate, load_model, load_split, load_test  # noqa
from src.prompts import CODE_STRATEGIES, STRATEGIES  # noqa: E402


def parse(strategy, text, statement):
    return answer_from_code(text, statement) if strategy in CODE_STRATEGIES else extract_answer(text, statement)


def vote(answers):
    a = [x for x in answers if x is not None]
    return Counter(a).most_common(1)[0][0] if a else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mamay")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--strategies", nargs="+", default=["cot"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=768)
    ap.add_argument("--sc", type=int, default=1, help="self-consistency samples (1 = greedy)")
    ap.add_argument("--solutions", default=None, help="jsonl of verified solutions for few-shot turns")
    args = ap.parse_args()

    pool, val = load_split()
    df = val if args.split == "val" else load_test()
    if args.limit:
        df = df.head(args.limit)
    sols = None
    if args.solutions:
        sols = {j["id"]: j["solution"] for j in map(json.loads, open(args.solutions, encoding="utf-8"))}

    model, tok = load_model(args.model, adapter=args.adapter)
    (RESULTS / "gens").mkdir(parents=True, exist_ok=True)
    name = args.model + (f"_{args.tag}" if args.tag else "")
    for strat in args.strategies:
        build = STRATEGIES[strat]
        texts = [chat_text(tok, build(r, pool=pool, solutions=sols), qwen=args.model == "qwen")
                 for _, r in df.iterrows()]
        t0 = time.time()
        sname = strat + (f"_sc{args.sc}" if args.sc > 1 else "")
        (RESULTS / "gens" / "_cache").mkdir(exist_ok=True)
        gens = generate(model, tok, texts, max_new_tokens=args.max_new, batch_size=args.bs,
                        do_sample=args.sc > 1, num_return_sequences=args.sc, desc=f"{name}/{strat}",
                        cache_path=RESULTS / "gens" / "_cache" / f"{name}_{sname}_{args.split}.jsonl")
        dt = time.time() - t0
        rows = []
        for (_, r), g in zip(df.iterrows(), gens):
            answers = [parse(strat, x, r["statement"]) for x in g]
            pred = vote(answers)
            rows.append({"id": r["id"], "skill": r["skill"], "gold": r.get("answer"), "pred": pred,
                         "answers": answers, "gen": g if args.sc > 1 else g[0]})
        out = RESULTS / "gens" / f"{name}_{sname}_{args.split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        if args.split == "val":
            acc = sum(x["pred"] == x["gold"] for x in rows) / len(rows)
            none = sum(x["pred"] is None for x in rows)
            print(f"[{name}/{sname}] acc={acc:.4f} n={len(rows)} unparsed={none} time={dt / 60:.1f}min", flush=True)
            rec = pd.DataFrame([{"model": name, "strategy": sname, "acc": round(acc, 4), "n": len(rows),
                                 "unparsed": none, "minutes": round(dt / 60, 1)}])
            f = RESULTS / "val_scores.csv"
            rec.to_csv(f, mode="a", header=not f.exists(), index=False)
        else:
            sub = pd.DataFrame({"id": [x["id"] for x in rows], "answer": [x["pred"] or "0" for x in rows]})
            (RESULTS / "submissions").mkdir(exist_ok=True)
            p = RESULTS / "submissions" / f"{name}_{sname}.csv"
            sub.to_csv(p, index=False)
            print(f"wrote {p}; unparsed={sum(x['pred'] is None for x in rows)} time={dt / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
