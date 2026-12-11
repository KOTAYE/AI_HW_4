"""Analysis of all saved validation generations (CPU only):
  results/summary.csv     accuracy per model/strategy (+ share of unparsed answers, typical-error matches)
  results/per_skill.csv   accuracy per skill for every model/strategy
  results/errors.csv      every wrong validation answer with its error category
  images/*.png            figures for the report
Error categories: no_answer (no parsable answer / the code crashed), typical (the wrong answer equals one of
the dataset's `typical_errors` values, i.e. a known misconception), format (same value as gold, different
notation), other.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import RESULTS, load_split, to_fraction  # noqa: E402

IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)
_, val = load_split()
typical = {r.id: {e["value"] for e in json.loads(r.typical_errors)} if r.typical_errors else set()
           for r in val.itertuples()}


def category(pred, gold, rid):
    if pred is None:
        return "no_answer"
    if pred in typical[rid]:
        return "typical"
    try:
        if to_fraction(pred) == to_fraction(gold):
            return "format"
    except (ValueError, ZeroDivisionError):
        pass
    return "other"


rows, errs = [], []
for f in sorted((RESULTS / "gens").glob("*_val.jsonl")):
    run = f.stem[:-4]
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        ok = r["pred"] == r["gold"]
        rows.append({"run": run, "skill": r["skill"], "ok": ok})
        if not ok:
            errs.append({"run": run, "id": r["id"], "skill": r["skill"], "gold": r["gold"], "pred": r["pred"],
                         "category": category(r["pred"], r["gold"], r["id"])})
df, er = pd.DataFrame(rows), pd.DataFrame(errs)

summary = df.groupby("run").ok.agg(acc="mean", n="size").reset_index()
cats = er.pivot_table(index="run", columns="category", values="id", aggfunc="count", fill_value=0)
summary = summary.merge(cats, left_on="run", right_index=True, how="left").fillna(0)
summary = summary.sort_values("acc", ascending=False)
summary.to_csv(RESULTS / "summary.csv", index=False)
per_skill = df.pivot_table(index="skill", columns="run", values="ok", aggfunc="mean").round(3)
per_skill.to_csv(RESULTS / "per_skill.csv")
er.to_csv(RESULTS / "errors.csv", index=False)
print(summary.to_string(index=False))

# figure 1: accuracy per run
fig, ax = plt.subplots(figsize=(8, 0.35 * len(summary) + 1))
s = summary.sort_values("acc")
ax.barh(s.run, s.acc * 100, color=["#1f6f8b" if "lora" in r else "#9aa5b1" for r in s.run])
for y, v in enumerate(s.acc * 100):
    ax.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=8)
ax.set_xlabel("validation accuracy, % (300 problems)")
ax.set_xlim(max(0, s.acc.min() * 100 - 10), 101)
fig.tight_layout()
fig.savefig(IMG / "accuracy_by_run.png", dpi=150)

# figure 2: per-skill heatmap
order = summary.run.tolist()
ps = per_skill[order]
fig, ax = plt.subplots(figsize=(1.0 * len(order) + 3, 9))
im = ax.imshow(ps.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(ps)), ps.index, fontsize=8)
for i in range(ps.shape[0]):
    for j in range(ps.shape[1]):
        v = ps.values[i, j]
        if v == v:
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, fraction=0.03)
fig.tight_layout()
fig.savefig(IMG / "per_skill_heatmap.png", dpi=150)
print("figures ->", IMG)
