"""How much of a stage P->T an input closes: R(c) = 1 - KL(T||P_c) / KL(T||P), per set of held-out T samples.
KL is estimated on T's own samples as the mean over responses of log T(y|x) - log P_c(y|x) (nats per response).
A condition is 'words' (P scored with those words) or '+tag' (a fit, scored as model '<P>+<tag>', words 'none')."""
import argparse, json, os
from collections import defaultdict
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--eval", required=True, help="T sample files, comma-separated")
ap.add_argument("--cond", required=True, help="comma-separated: words names, or +tag for fits")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--by", default="set", help="group rows by this prompt field (e.g. src for pool sources)")
a = ap.parse_args()
rng = np.random.default_rng(0)


def seq(f, model, w):
    p = lff.lp_path(f, model, w)
    if not os.path.exists(p) and os.environ.get("LFF_OUT"):  # a fit scored with --out-root keeps its scores beside it
        p = os.path.join(os.environ["LFF_OUT"], "runs/fits", model, f"{os.path.basename(f)}.{model}__{w}.json")
    if not os.path.exists(p):
        return None
    return np.array([np.nan if x is None else sum(x) for x in json.load(open(p))])


rows = []
for f in a.eval.split(","):
    byid = lff.by_id() if a.by != "set" else None
    sets = [r["set"] if byid is None else f'{r["set"]}:{byid[r["id"]].get(a.by, "-")}' for r in lff.read_jsonl(f)]
    lT, lP = seq(f, a.T, "none"), seq(f, a.P, "none")
    by = defaultdict(list)
    for i, s in enumerate(sets):
        by[s].append(i)
    for s, idx in sorted(by.items()):
        idx = np.array(idx)
        d = lT[idx] - lP[idx]
        out = {"set": s, "n": len(idx), "D": d.mean()}
        for c in a.cond.split(","):
            lc = seq(f, a.P + c, "none") if c.startswith("+") else seq(f, a.P, c)
            if lc is None:
                out[c] = None
                continue
            m = ~np.isnan(lc[idx])  # rows a long context left out: R on the rest, D on the same rows
            k, dm = (lT[idx] - lc[idx])[m], d[m]
            b = rng.integers(0, len(k), (a.boot, len(k)))
            rb = 1 - k[b].mean(1) / dm[b].mean(1)
            out[c] = (1 - k.mean() / dm.mean(), np.percentile(rb, 2.5), np.percentile(rb, 97.5), m.sum())
        rows.append(out)

conds = a.cond.split(",")
print(f"P={a.P}  T={a.T}   D = KL(T||P) nats/response;  cells: R [95% CI]")
print("set".ljust(10) + "n".rjust(6) + "D".rjust(8) + "".join(c.rjust(22) for c in conds))
for r in rows:
    cells = "".join(("-" if r[c] is None else f"{r[c][0]:.2f} [{r[c][1]:.2f},{r[c][2]:.2f}]"
                     + ("" if r[c][3] == r["n"] else f" n{r[c][3]}")).rjust(22 if r[c] is None or r[c][3] == r["n"] else 28) for c in conds)
    print(r["set"].ljust(10) + str(r["n"]).rjust(6) + f"{r['D']:.1f}".rjust(8) + cells)
