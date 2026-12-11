"""Fixed validation split: 300 rows of train.csv, stratified by skill (seed 42). Also checks that the
canonical formatter reproduces every gold answer of train.csv from its own value."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA, canonical, to_fraction  # noqa: E402

tr = pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False)
_, val = train_test_split(tr, test_size=300, stratify=tr.skill, random_state=42)
(DATA / "val_ids.txt").write_text("\n".join(sorted(val.id)))
print(f"train part {len(tr) - len(val)}, val {len(val)}")

bad = [(r.statement, r.answer) for r in tr.itertuples() if canonical(to_fraction(r.answer), r.statement) != r.answer]
print(f"canonical formatter mismatches on train.csv: {len(bad)}")
for s, a in bad[:10]:
    print("  ", a, "|", s[:120])
