"""R as a function of the words' strength g (see cfg.py).  D is taken against g=0 (P scored the same way)."""
import argparse
from collections import defaultdict
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--words", required=True)
a = ap.parse_args()

for f in a.eval.split(","):
    rows = lff.read_jsonl(f)
    lT = [sum(x) for x in lff.load_lp(f, a.T, "none")]
    for w in a.words.split(","):
        res = lff.load_lp(f, f"{a.P}+cfg-{w}", "none")
        G = list(next(r for r in res if r).keys())
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if res[i]:
                by[r["set"]].append(i)
        print(f"{f}  words={w}   R at g = " + " ".join(G))
        for s, idx in sorted(by.items()):
            D = np.mean([lT[i] - res[i]["0.0"] for i in idx])
            R = [1 - np.mean([lT[i] - res[i][g] for i in idx]) / D for g in G]
            print(f"  {s:10s} n={len(idx):4d} D={D:6.1f}  " + " ".join(f"{x:6.2f}" for x in R))
