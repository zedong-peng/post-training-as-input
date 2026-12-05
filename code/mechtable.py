"""Table for the stages built from one sentence (OLMo-2-1B SFT, p-dpo hold, n=300), with 95% prompt-bootstrap CIs.
Forward (on T's own holdout samples, as cfgtable.py): D = KL(T||P) against g=0, R(w) at g=1, best-strength R(w) over --grid.
Reverse (on fresh P_w holdout samples): KL(P_w||T) and R_rev = 1 - KL(P_w||T)/KL(P_w||P).
Rows: the seed-0 runs made by dpo.py and ctxd.py (DPO in runs/olmo/c4-*, distillation in c5-*, SFT in c6-*) at step 100 and the end,
and the adapters trained by synth_mech.py (--tags; runs/olmo/m1-<tag> under $LFF_OUT).
usage: python code/mechtable.py --words short-sentence --tags dpo-concise-seed1-s100,dpo-concise-seed1-send [--json out.json]"""
import argparse, json, os
import numpy as np
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--words", default="short-sentence")
ap.add_argument("--tags", default="", help="new adapter tags, comma-separated")
ap.add_argument("--grid", default="0.25,0.5,0.75,1.0,1.5", help="g grid for best-strength R")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--json", default="")
a = ap.parse_args()
OUT = os.environ.get("LFF_OUT", lff.LFF)
P = "olmo1b-sft"
grid = [float(g) for g in a.grid.split(",")]
pw_hold = os.path.join(OUT, "runs/olmo/synth-hold", f"Pw-{a.words}.hold.jsonl")
rng = np.random.default_rng(0)


def summed(f, model, words="none"):
    p = lff.lp_path(f, model, words)
    return np.array([sum(x) for x in json.load(open(p))]) if os.path.exists(p) else None


pw_W, pw_P = summed(pw_hold, P, a.words), summed(pw_hold, P)
BI = rng.integers(0, 300, (a.boot, 300))


def ci(stat, *arrs):
    """Point estimate and 95% bootstrap interval of stat(*arrs) resampling prompts jointly."""
    pt = stat(*arrs)
    bs = np.array([stat(*[x[ix] for x in arrs]) for ix in BI[:, :len(arrs[0])] % len(arrs[0])])
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def row(label, hold, tmodel, pw_tmodel):
    out = dict(label=label)
    rows = lff.read_jsonl(hold)
    lT = summed(hold, tmodel)
    cfg = json.load(open(lff.lp_path(hold, f"{P}+cfg-{a.words}", "none")))
    idx = np.array([i for i, r in enumerate(cfg) if r])
    lT = lT[idx]
    C = {g: np.array([cfg[i][str(g)] for i in idx]) for g in [0.0] + grid}
    out["n"] = int(len(idx))
    out["medL"] = float(np.median([len(rows[i]["ids"]) for i in idx]))
    out["medL_stop"] = float(np.median([len(rows[i]["ids"]) for i in idx if rows[i].get("finish", "stop") == "stop"]))
    out["frac_stop"] = float(np.mean([rows[i].get("finish", "stop") == "stop" for i in idx]))
    d = lT - C[0.0]
    out["D"] = ci(lambda d: d.mean(), d)
    r1 = lT - C[1.0]
    out["R1"] = ci(lambda d, r: 1 - r.mean() / d.mean(), d, r1)
    Rg = {g: 1 - (lT - C[g]).mean() / d.mean() for g in grid}
    gb = max(Rg, key=Rg.get)
    out["g_best"] = gb
    out["Rbest"] = ci(lambda d, r: 1 - r.mean() / d.mean(), d, lT - C[gb])
    if pw_tmodel and pw_W is not None:
        pT = summed(pw_hold, pw_tmodel)
        if pT is not None:
            out["KLwT"] = ci(lambda w, t: (w - t).mean(), pw_W, pT)
            out["Rrev"] = ci(lambda w, t, p: 1 - (w - t).mean() / (w - p).mean(), pw_W, pT, pw_P)
    return out


L = lff.LFF
W = a.words
base_rows = []
for name, cdir, mname in [("distill", "c5", f"OLMo-2-0425-1B-SFT-ctxd-{W}"), ("sft", "c6", f"OLMo-2-0425-1B-SFT-sftw-{W}"),
                          ("dpo", "c4", f"OLMo-2-0425-1B-SFT-dpo-w-{W}-path")]:
    for s in ("s100", "send"):
        hold = os.path.join(L, "runs/olmo", f"{cdir}-{W}-{s}", "T.hold.jsonl")
        tm = mname if s == "send" else f"{mname}-{s}"
        base_rows.append(row(f"{name}-seed0-{s}", hold, tm, mname if s == "send" else None))
new_rows = []
for tag in [t for t in a.tags.split(",") if t]:
    hold = os.path.join(OUT, "runs/olmo", f"m1-{tag}", "T.hold.jsonl")
    new_rows.append(row(tag, hold, tag, tag))

kl_wp = ci(lambda w, p: (w - p).mean(), pw_W, pw_P) if pw_W is not None else None
fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
print(f"words={W}  holdout KL(P_w||P) = {kl_wp[0]:.2f} [{kl_wp[1]:.2f}, {kl_wp[2]:.2f}]  (R_best grid {grid})")
for nm, f in [("P", os.path.join(OUT, "runs/olmo/synth-hold/P.hold.jsonl")), ("P_w", pw_hold)]:
    rs = lff.read_jsonl(f)
    print(f"  {nm}: median length all {np.median([len(r['ids']) for r in rs]):.1f}, finished-only "
          f"{np.median([len(r['ids']) for r in rs if r['finish'] == 'stop']):.1f}, finished {np.mean([r['finish'] == 'stop' for r in rs]):.2f}")
print(f"{'row':34s} {'n':>4s} {'D':>20s} {'R1':>22s} {'Rbest (g*)':>28s} {'KL(Pw||T)':>20s} {'Rrev':>22s} {'medL':>6s} {'stop':>6s} {'fin':>5s}")
for r in base_rows + new_rows:
    kl = fmt(r["KLwT"]) if "KLwT" in r else "—"
    rr = fmt(r["Rrev"]) if "Rrev" in r else "—"
    print(f"{r['label']:34s} {r['n']:4d} {fmt(r['D']):>20s} {fmt(r['R1']):>22s} {fmt(r['Rbest']) + ' (' + str(r['g_best']) + ')':>28s} {kl:>20s} {rr:>22s} {r['medL']:6.1f} {r['medL_stop']:6.1f} {r['frac_stop']:5.2f}")
if a.json:
    json.dump(dict(words=W, kl_wp=kl_wp, grid=grid, rows=base_rows + new_rows), open(a.json, "w"), indent=1)
