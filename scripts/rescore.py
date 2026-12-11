"""Re-parse saved generations (e.g. after a fix of the code runner / answer parser) without regenerating.

  python scripts/rescore.py results/gens/mamay_pot_val.jsonl [...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_prompting import parse, vote  # noqa: E402
from src.common import load_split  # noqa: E402

_, val = load_split()
stmt = dict(zip(val.id, val.statement))
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    strat = "pot" if "_pot" in Path(f).stem else "cot"
    for r in rows:
        gens = r["gen"] if isinstance(r["gen"], list) else [r["gen"]]
        r["answers"] = [parse(strat, g, stmt[r["id"]]) for g in gens]
        r["pred"] = vote(r["answers"])
    with open(f, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    print(f"{Path(f).stem}: acc={acc:.4f} unparsed={sum(r['pred'] is None for r in rows)}")
