"""Numbers behind the geometry figure on OLMo-2-1B SFT->DPO, from saved scores and directions (CPU):
per-layer cosine between each text's mean residual shift and the stage's (dirs.py), the share of the stage's shift inside the span
of many texts' shifts (span.py), per-response and per-token correlation of log P_c/P with log T/P, and the share of D by response position.
usage: python code/geom.py   (run from the repo root after the recipes for the ladder, dirs and span)"""
import numpy as np, torch
import lff
d = "runs/olmo/sft-dpo/dirs/"
P0 = torch.load(d + "P.none.pt").double(); dT = torch.load(d + "T.none.pt").double() - P0
print("2b per-layer cos(P.w - P.none, T - P), layers 1..16")
for w in ["u-search-1", "sftdpo-demo8", "s1-paragraph", "generic"]:
    dw = torch.load(d + f"P.{w}.pt").double() - P0
    c = torch.nn.functional.cosine_similarity(dw, dT, dim=1)
    print(f"  {w:14s}", " ".join(f"{x:.3f}" for x in c.tolist()))
for nm, f in [("span-words", "span-words.pt"), ("span-random", "span-random.pt")]:
    pr = torch.load(d + f).double()
    fr = (pr.norm(dim=1) ** 2 / dT.norm(dim=1) ** 2)
    print(f"  {nm} fraction of |T-P|^2, final layer {fr[-1]:.3f}; all layers", " ".join(f"{x:.3f}" for x in fr.tolist()))

def corr(f, P, T, conds):
    lT, lP = lff.load_lp(f, T, "none"), lff.load_lp(f, P, "none")
    for c in conds:
        try:
            lc = lff.load_lp(f, P + c, "none") if c.startswith("+") else lff.load_lp(f, P, c)
        except FileNotFoundError:  # the texts scored after the main runs
            print(f"  {c:16s} not scored yet")
            continue
        keep = [i for i in range(len(lT)) if lc[i] is not None]
        x = np.array([sum(lc[i]) - sum(lP[i]) for i in keep]); y = np.array([sum(lT[i]) - sum(lP[i]) for i in keep])
        n = np.array([len(lT[i]) for i in keep])
        xt = np.concatenate([np.array(lc[i]) - np.array(lP[i]) for i in keep]); yt = np.concatenate([np.array(lT[i]) - np.array(lP[i]) for i in keep])
        print(f"  {c:16s} n={len(keep):5d}  per-response r={np.corrcoef(x, y)[0,1]:+.3f}  per-response len-normalised r={np.corrcoef(x/n, y/n)[0,1]:+.3f}  pooled per-token r={np.corrcoef(xt, yt)[0,1]:+.3f}")
print("2c 1B test (runs/olmo/sft-dpo/T.test.jsonl)")
corr("runs/olmo/sft-dpo/T.test.jsonl", "olmo1b-sft", "olmo1b-dpo",
     ["sftdpo-demo8", "generic", "s1-paragraph", "s1-sentence", "s1-auto-sentence", "s1-auto-paragraph", "s1-search-1", "u-search-1", "+hard16", "+hard64", "+soft1", "+soft16", "+soft16-lr3e-2", "+soft64", "+bias", "+lora1", "+lora64"])
print("2c 8B test (runs/tulu/sft-dpo/T.test.jsonl)")
corr("runs/tulu/sft-dpo/T.test.jsonl", "tulu-sft", "tulu-dpo",
     ["generic", "s1-sentence", "s1-paragraph", "s1-search-1", "u-search-1", "s1-auto-sentence", "s1-auto-paragraph", "+soft16", "+bias", "+lora64"])

print("2d exact position shares (hold)")
f = "runs/olmo/sft-dpo/T.hold.jsonl"
T, P = lff.load_lp(f, "olmo1b-dpo", "none"), lff.load_lp(f, "olmo1b-sft", "none")
edges = [0, 1, 5, 20, 100, 300, 10**9]; out = np.zeros(7)
for t, p in zip(T, P):
    dd = np.array(t) - np.array(p); out[-1] += dd[-1]; dd = dd[:-1]
    for b in range(6): out[b] += dd[edges[b]:edges[b+1]].sum()
print("  shares", " ".join(f"{x/out.sum():.4f}" for x in out), " first20", f"{out[:3].sum()/out.sum():.4f}", " D", f"{out.sum()/len(T):.3f}")
