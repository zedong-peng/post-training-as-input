"""Where in the response a stage lives: split D = sum_t log T - log P over response positions (bins), and per bin the
share each condition closes, 1 - sum(log T - log P_c) / sum(log T - log P).  Also how concentrated D is in few tokens.
usage: python code/where.py --P olmo1b-sft --T olmo1b-dpo --eval runs/olmo/sft-dpo/T.hold.jsonl --cond s1-search-1,+soft16"""
import argparse
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--cond", required=True)
ap.add_argument("--bins", default="0,1,5,20,100,300")
a = ap.parse_args()
edges = [int(x) for x in a.bins.split(",")] + [10 ** 9]


def lp(model, w):
    return lff.load_lp(a.eval, model, w)


def cond_lp(c):
    return lp(f"{a.P}+{c[1:]}", "none") if c.startswith("+") else lp(a.P, c)


T, P = lp(a.T, "none"), lp(a.P, "none")
conds = a.cond.split(",")
C = [cond_lp(c) for c in conds]
keep = [i for i in range(len(T)) if all(x[i] is not None for x in [P] + C)]
n = len(keep)


def binned(X):
    """per bin, sum over responses of log T - log X; the last token (end of turn) is its own bin."""
    out = np.zeros(len(edges))
    for i in keep:
        d = np.array(T[i]) - np.array(X[i])
        out[-1] += d[-1]
        d = d[:-1]
        for b in range(len(edges) - 1):
            out[b] += d[edges[b]:edges[b + 1]].sum()
    return out / n


gap = binned(P)
names = [f"{edges[b]}-{edges[b + 1] - 1}" if edges[b + 1] < 10 ** 9 else f"{edges[b]}+" for b in range(len(edges) - 1)] + ["end"]
print(f"{a.eval}  n {n}  D {gap.sum():.1f} nats/response")
print("positions".ljust(10) + "D".rjust(7) + "share".rjust(7) + "".join(c[-14:].rjust(15) for c in conds))
G = [binned(x) for x in C]
for b, nm in enumerate(names):
    print(nm.ljust(10) + f"{gap[b]:7.1f}" + f"{gap[b] / gap.sum():7.2f}" + "".join(f"{1 - g[b] / gap[b]:15.2f}" for g in G))
print("all".ljust(10) + f"{gap.sum():7.1f}" + f"{1:7.2f}" + "".join(f"{1 - g.sum() / gap.sum():15.2f}" for g in G))

# concentration: share of D carried by the tokens with the largest log T - log P
d = np.concatenate([np.array(T[i]) - np.array(P[i]) for i in keep])
s = np.sort(d)[::-1]
tot = d.sum()
print(f"\n{len(d)} tokens; D from the top 1% of tokens {s[:len(s) // 100].sum() / tot:.2f}, top 5% {s[:len(s) // 20].sum() / tot:.2f}, "
      f"top 20% {s[:len(s) // 5].sum() / tot:.2f}; tokens with log T < log P carry {s[s < 0].sum() / tot:.2f}")
# on the top 5% tokens of the gap, how much does each condition close?
top = d >= s[len(s) // 20]
for c, X in zip(conds, C):
    dc = np.concatenate([np.array(T[i]) - np.array(X[i]) for i in keep])
    print(f"{c:>22}: closes {1 - dc[top].sum() / d[top].sum():+.2f} on the top 5% tokens, {1 - dc[~top].sum() / d[~top].sum():+.2f} on the rest")
