"""Behaviour on the complete benchmarks, one sampled response per prompt (recipes/sampling-checks.sh):
AlpacaEval reward-model score and length, IFEval strict accuracy, GSM8K and MATH-500 accuracy.
For each condition: mean and 95% bootstrap interval over prompts, and the difference from T paired by prompt [95% CI].
Greedy conditions (<name>.greedy) are compared with greedy T, sampled ones with sampled T.
usage: python code/behfull.py <dir of *.jsonl with .beh.json> [--json out.json]   (T is T.none.jsonl in that dir)"""
import argparse, glob, json, os
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--ref", default="T.none", help="condition the differences are taken from")
ap.add_argument("--split", default="all", help="all, or test: leave out the quarter of each benchmark that the prompts were written on")
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--json", default="")
a = ap.parse_args()
METRICS = [("alpaca", "rm", "RM"), ("alpaca", "ntok", "Len"), ("ifeval", "if_strict", "IFEval"),
           ("gsm8k", "correct", "GSM8K"), ("math", "correct", "MATH")]
rng = np.random.default_rng(0)


keep = lambda i: a.split == "all" or lff.split_of(i) == a.split


def load(f):
    rows, beh = lff.read_jsonl(f), json.load(open(f + ".beh.json"))
    out = {}
    for s, k, name in METRICS:
        out[name] = {r["id"]: float(b[k]) for r, b in zip(rows, beh) if r["set"] == s and b.get(k) is not None and keep(r["id"])}
    out["trunc"] = {s: float(np.mean([b["trunc"] for r, b in zip(rows, beh) if r["set"] == s])) for s in ("alpaca", "ifeval", "gsm8k", "math")}
    return out


files = sorted(f for f in glob.glob(os.path.join(a.dir, "*.jsonl")) if os.path.exists(f + ".beh.json"))
conds = {os.path.basename(f)[:-len(".jsonl")]: load(f) for f in files}
res = {}
print("%-26s" % "condition" + "".join("%-30s" % n for _, _, n in METRICS) + "truncated at 1,024 (alpaca/ifeval/gsm8k/math)")
for c, d in conds.items():
    ref = conds[a.ref + ".greedy"] if c.endswith(".greedy") and a.ref + ".greedy" in conds else conds[a.ref]
    res[c] = {}
    line = "%-26s" % c
    for _, _, name in METRICS:
        v = np.array(list(d[name].values()))
        b = v[rng.integers(0, len(v), (a.boot, len(v)))].mean(1)
        ids = [i for i in d[name] if i in ref[name]]
        x = np.array([d[name][i] - ref[name][i] for i in ids])
        bd = x[rng.integers(0, len(x), (a.boot, len(x)))].mean(1)
        res[c][name] = dict(n=len(v), mean=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                            n_paired=len(ids), diff=float(x.mean()), dlo=float(np.percentile(bd, 2.5)), dhi=float(np.percentile(bd, 97.5)))
        r = res[c][name]
        f = "%.1f" if name in ("RM", "Len") else "%.3f"
        line += ("%-30s" % ((f + " (d " + f + " [" + f + ", " + f + "]) n%d") % (r["mean"], r["diff"], r["dlo"], r["dhi"], r["n"])))
    res[c]["trunc"] = d["trunc"]
    print(line + "  " + "/".join("%.2f" % d["trunc"][s] for s in ("alpaca", "ifeval", "gsm8k", "math")))
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
