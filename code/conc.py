"""Share of D on the top q% tokens by (log T - log P), and what each condition closes there (as where.py,
which reports only the top 5%). Also the first-token bin.  usage: conc.py P T eval cond,cond"""
import sys, numpy as np
import lff
P, T, f, conds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
lT, lP = lff.load_lp(f, T, "none"), lff.load_lp(f, P, "none")
C = [lff.load_lp(f, P + c, "none") if c.startswith("+") else lff.load_lp(f, P, c) for c in conds]
keep = [i for i in range(len(lT)) if all(x[i] is not None for x in [lP] + C)]
d = np.concatenate([np.array(lT[i]) - np.array(lP[i]) for i in keep]); s = np.sort(d)[::-1]
print(f, "n", len(keep), "tokens", len(d))
first = np.array([lT[i][0] - lP[i][0] for i in keep])
for q in (100, 20):
    top = d >= s[len(s) // q]
    print(f"top {100/q:.0f}%: share of D {s[:len(s)//q].sum()/d.sum():.4f}")
    for c, X in zip(conds, C):
        dc = np.concatenate([np.array(lT[i]) - np.array(X[i]) for i in keep])
        print(f"   {c:22s} closes {1 - dc[top].sum()/d[top].sum():+.4f}")
print("first token: share", f"{first.sum()/d.sum():.4f}")
for c, X in zip(conds, C):
    fc = np.array([lT[i][0] - X[i][0] for i in keep]); print(f"   {c:22s} first-token R {1 - fc.sum()/first.sum():+.4f}")
