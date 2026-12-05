"""The other direction: sample from P with words, score under T.  R_rev = 1 - KL(P_w||T) / KL(P||T), plus behaviour.
Files: <dir>/<P>.<w>.jsonl with lp under (P, w) and (T, none), and .beh.json; <dir>/<T>.none.jsonl for T's behaviour."""
import argparse, json, os
from collections import defaultdict
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--words", required=True)
ap.add_argument("--dir", default="runs/tulu/test")
a = ap.parse_args()
METRICS = [("alpaca", "rm"), ("alpaca", "ntok"), ("ifeval", "if_strict"), ("gsm8k", "correct"), ("math", "correct")]


def kl_rev(w):
    f = os.path.join(a.dir, f"{a.P}.{w}.jsonl")
    rows = lff.read_jsonl(f)
    own = [sum(x) for x in lff.load_lp(f, a.P, w)]
    t = [sum(x) for x in lff.load_lp(f, a.T, "none")]
    by = defaultdict(list)
    for r, o, x in zip(rows, own, t):
        by[r["set"]].append(o - x)
    return {s: np.mean(v) for s, v in by.items()}


def beh(f):
    rows, b = lff.read_jsonl(f), json.load(open(f + ".beh.json"))
    out = {}
    for s, k in METRICS:
        v = [x[k] for r, x in zip(rows, b) if r["set"] == s and k in x and x[k] is not None]
        out[f"{s}:{k}"] = np.mean(v) if v else float("nan")
    return out


base = kl_rev("none")
ws = a.words.split(",")
print(f"KL(P_w||T) nats/response and R_rev = 1 - KL(P_w||T)/KL(P||T)")
print("set".ljust(8) + "KL(P||T)".rjust(10) + "".join(w.rjust(22) for w in ws))
for s in sorted(base):
    cells = ""
    for w in ws:
        k = kl_rev(w)[s]
        cells += f"{k:8.1f} ({1 - k / base[s]:+.2f})".rjust(22)
    print(s.ljust(8) + f"{base[s]:10.1f}" + cells)
print("\nbehaviour")
cols = [(f"{a.P}+none", os.path.join(a.dir, f"{a.P}.none.jsonl"))] + \
       [(f"{a.P}+{w}", os.path.join(a.dir, f"{a.P}.{w}.jsonl")) for w in ws] + [(a.T, os.path.join(a.dir, f"{a.T}.none.jsonl"))]
print("metric".ljust(18) + "".join(n[-20:].rjust(22) for n, _ in cols))
B = [beh(f) for _, f in cols]
for s, k in METRICS:
    print(f"{s}:{k}".ljust(18) + "".join(f"{b[f'{s}:{k}']:.3f}".rjust(22) for b in B))
