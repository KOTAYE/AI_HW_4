"""Synthetic problems from my own code: every problem of the training part (never validation / test) is
rewritten with new random numbers of the same shape (same number of digits / decimal places). Answers are
NOT computed here: the teacher solves the new problems and only answers on which two independent teacher
solutions agree are kept (scripts/teacher_generate.py --source synth).

  python scripts/make_synthetic.py --variants 1
"""
import argparse
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA, load_split  # noqa: E402

NUM = re.compile(r"(?<![\w/])(\d+)(?:,(\d+))?(?![\w/])")
KEEP = {"10", "100", "1000", "10000", "100000", "1000000"}


def rand_digits(n, rnd, nonzero_last=False):
    if n == 1:
        return str(rnd.randint(2, 9))
    s = str(rnd.randint(1, 9)) + "".join(str(rnd.randint(0, 9)) for _ in range(n - 1))
    if nonzero_last and s[-1] == "0":
        s = s[:-1] + str(rnd.randint(1, 9))
    return s


def perturb(text, rnd):
    def repl(m):
        whole, frac = m.group(1), m.group(2)
        if whole in KEEP and frac is None:
            return m.group(0)
        if frac is None and len(whole) == 1 and rnd.random() < 0.5:  # keep many small constants (e.g. "на 3")
            return whole
        w = rand_digits(len(whole), rnd) if whole != "0" else "0"
        return w if frac is None else w + "," + rand_digits(len(frac), rnd, nonzero_last=True)[::-1]
    # fractions a/b are kept as text but get new values that stay proper/improper like the original
    def repl_frac(m):
        a, b = int(m.group(1)), int(m.group(2))
        nb = rnd.randint(max(2, b // 2), b * 2)
        na = rnd.randint(1, nb - 1) if a < b else rnd.randint(nb + 1, nb * 4)
        return f"{na}/{nb}"
    text = re.sub(r"(\d+)/(\d+)", repl_frac, text)
    return NUM.sub(repl, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weak", nargs="*", default=["N-ROUND", "U-MASS", "U-LEN", "U-TIME", "D-ADD", "D-SUB", "D-MUL10",
                                                   "F-REDUCE", "F-MIXED", "EQ-MUL", "N-POWER", "P-PCT", "G-VOL"],
                    help="skills where the base model is weakest on validation: get --weak_variants variants")
    ap.add_argument("--weak_variants", type=int, default=3)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    tr, _ = load_split()
    rows = []
    for _, r in tr.iterrows():
        for v in range(args.weak_variants if r["skill"] in args.weak else args.variants):
            s = perturb(r["statement"], rnd)
            if s != r["statement"]:
                rows.append({"id": f"syn_{r['id']}_{v}", "skill": r["skill"], "statement": s})
    df = pd.DataFrame(rows).drop_duplicates("statement")
    df.to_csv(DATA / "synthetic.csv", index=False)
    print(f"{len(df)} synthetic problems ->", DATA / "synthetic.csv")
    for s in df.sample(5, random_state=0).statement:
        print("  ", s[:150])


if __name__ == "__main__":
    main()
