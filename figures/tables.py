#!/usr/bin/env python3
"""Print the LaTeX rows of the tables that are filled from the JSON summaries in data/.
data/mech-<stage>.json: code/mechtable.py --json (stages built from one sentence).
data/beh-<1b|8b>.json:  code/behfull.py --json   (behaviour on the complete benchmarks).
usage: python3 tables.py synth | synth-app | beh | beh-app | beh-notes | t07"""
import json, os, sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ld = lambda n: json.load(open(os.path.join(D, n)))
sg = lambda v, nd=2: ("$+" if v >= 0 else "$-") + f"{abs(v):.{nd}f}$"
up = lambda v: f"{int(v + 0.5)}"  # medians of 300 lengths end in .0 or .5; round half up
ci = lambda t: f"{sg(t[0])} {{\\scriptsize [{sg(t[1])}, {sg(t[2])}]}}"


def mech_rows(stage):
    return {r["label"]: r for r in ld(f"mech-{stage}.json")["rows"]}


def synth():
    for stage, name, rows in [
        ("short-sentence", "Concise", [("distill-seed0-send", "Context distillation"), ("sft-k4-concise-send", "SFT, 4 samples"),
                                       ("sft-seed0-send", "SFT"), ("dpo-seed0-send", "DPO, seed 0"),
                                       ("dpo-concise-seed1-send", "DPO, seed 1"), ("dpo-concise-seed2-send", "DPO, seed 2")]),
        ("s1-paragraph", "Paragraph", [("distill-seed0-send", "Context distillation"), ("sft-k4-para-send", "SFT, 4 samples"),
                                       ("sft-seed0-send", "SFT"), ("dpo-seed0-send", "DPO, seed 0"),
                                       ("dpo-para-seed1-send", "DPO, seed 1"), ("dpo-para-seed2-send", "DPO, seed 2")]),
    ]:
        m, R = ld(f"mech-{stage}.json"), mech_rows(stage)
        rows = [(k, n) for k, n in rows if k in R]
        head = f"\\multirow{{{len(rows)}}}{{*}}{{\\shortstack[l]{{{name}\\\\($\\KL(P_w \\| P) = {m['kl_wp'][0]:.1f}$)}}}}"
        for i, (k, n) in enumerate(rows):
            r = R[k]
            print(f"    {head if i == 0 else ''} & {n} & ${r['D'][0]:.1f}$ & {sg(r['R1'][0])} & {ci(r['Rbest'])} & {ci(r['Rrev'])} & {int(r['medL'] + 0.5)} \\\\")
        if stage == "short-sentence":
            print("    \\midrule")


def synth_app():
    for stage, sname, tag in (("short-sentence", "Concise", "concise"), ("s1-paragraph", "Paragraph", "para")):
        R, first = mech_rows(stage), True
        for run, name in [(f"dpo-{tag}-seed1", "DPO, seed 1"), (f"dpo-{tag}-seed2", "DPO, seed 2"), (f"sft-k4-{tag}", "SFT, 4 samples")]:
            for i, (st, lab) in enumerate([("s100", "100"), ("s200", "200"), ("send", "End")]):
                r = R.get(f"{run}-{st}")
                if r is None:
                    continue
                print(f"    {sname if first else ''} & {name if i == 0 else ''} & {lab} & ${r['D'][0]:.2f}$ & {r['Rbest'][0]:.2f} ({r['g_best']:g}) & {sg(r['R1'][0])} & {ci(r['Rrev'])} & {int(r['medL'] + 0.5)} \\\\")
                first = False
        if stage == "short-sentence" and not first:
            print("    \\midrule")


M = ("RM", "Len", "IFEval", "GSM8K", "MATH")
F = dict(RM="{:+.1f}", Len="{:+.0f}", IFEval="{:+.2f}", GSM8K="{:+.2f}", MATH="{:+.2f}")
ROWS = {
    "8b": [("P.none", "$P$ (SFT)"), ("P.generic", "$P$ + generic"), ("P.s1-paragraph", "$P$ + hand paragraph"),
           ("P.s1-auto-paragraph", "$P$ + 27B paragraph"), ("P.u-search-1", "$P$ + searched text"),
           ("P+soft16", "$P$ + soft ($k{=}16$)"), ("P+bias", "$P$ + per-layer bias"), ("T.none", "$T$ (real DPO)")],
    "1b": [("P.none", "$P$ (SFT)"), ("P.generic", "$P$ + generic"), ("P.s1-auto-paragraph", "$P$ + 27B paragraph"),
           ("P.u-search-1", "$P$ + searched text"),
           ("P.sftdpo-demo8", "$P$ + 8 demos ($T$, $\\le 600$t)"), ("P+hard16", "$P$ + PEZ ($k{=}16$)"), ("P+soft1", "$P$ + soft ($k{=}1$)"),
           ("P+soft16-lr3e-2", "$P$ + soft ($k{=}16$)"), ("P+bias", "$P$ + per-layer bias"), ("T.none", "$T$ (real DPO)")],
    "32b": [("P.none", "$P$ (SFT)"), ("P+soft16-3k", "$P$ + soft ($k{=}16$)"), ("T.none", "$T$ (real DPO)")],
}
SOFT = {"8b": "P+soft16", "1b": "P+soft16-lr3e-2", "32b": "P+soft16-3k"}
MAIN = ("P.none", "P.generic", "P.s1-auto-paragraph", "P.u-search-1", "P+soft16", "P+soft16-lr3e-2", "P+soft16-3k", "P+bias", "T.none")  # the same rows for 1B and 8B
GREEDY = ("P.none", "P.s1-auto-paragraph", "P.u-search-1", "P+soft16", "P+soft16-lr3e-2", "T.none")
MODELS = (("8b", "T{\\\"u}lu-3 8B"), ("1b", "OLMo-2 1B"), ("32b", "\\shortstack[l]{OLMo-2 32B\\\\(NF4)}"))
num = lambda m, v: "$" + F[m].format(v).replace("-", "-") + "$"


def row(B, key, name, hl, first=""):
    r = B[key]
    cells = [name, f"${r['RM']['mean']:+.1f}$", f"{r['Len']['mean']:.0f}"] + [f"{r[k]['mean']:.2f}" for k in M[2:]]
    if hl:
        cells = ["\\hl{" + c + "}" for c in cells]
    return f"      {first} & " + " & ".join(cells) + " \\\\"


def diff(B, key, label="Soft ($k{=}16$) $-$ $T$"):
    r = B[key]
    a = f"       & {label} & " + " & ".join(num(m, r[m]["diff"]) for m in M) + " \\\\"
    b = "       & \\quad 95\\% CI & " + " & ".join(f"{{\\scriptsize [{num(m, r[m]['dlo'])}, {num(m, r[m]['dhi'])}]}}" for m in M) + " \\\\"
    return a + "\n" + b


def beh_main():
    models = [(m, n) for m, n in MODELS if os.path.exists(os.path.join(D, f"beh-{m}.json"))]
    for j, (model, name) in enumerate(models):
        B = ld(f"beh-{model}.json")
        rows = [(k, n) for k, n in ROWS[model] if k in B and k in MAIN]
        for i, (k, n) in enumerate(rows):
            print(row(B, k, n, k == SOFT[model], f"\\multirow{{{len(rows) + 2}}}{{*}}{{{name}}}" if i == 0 else ""))
        print("      \\cmidrule(l){2-7}")
        print(diff(B, SOFT[model]))
        if j + 1 < len(models):
            print("    \\midrule")


def beh_app():
    models = (("1b", "OLMo-2 1B"), ("8b", "T{\\\"u}lu-3 8B"))
    for model, name in models:
        B = ld(f"beh-{model}.json")
        rows = [(k, n) for k, n in ROWS[model] if k in B]
        for i, (k, n) in enumerate(rows):
            print(row(B, k, n, k == SOFT[model], f"\\multirow{{{len(rows)}}}{{*}}{{\\shortstack[l]{{{name}\\\\sampled}}}}" if i == 0 else ""))
        print("    \\midrule")
    for model, name in models:
        B = ld(f"beh-{model}.json")
        rows = [(k + ".greedy", n) for k, n in ROWS[model] if k in GREEDY and k + ".greedy" in B]
        for i, (k, n) in enumerate(rows):
            print(row(B, k, n, k == SOFT[model] + ".greedy", f"\\multirow{{{len(rows) + 2}}}{{*}}{{\\shortstack[l]{{{name}\\\\greedy}}}}" if i == 0 else ""))
        if SOFT[model] + ".greedy" in B:
            print("      \\cmidrule(l){2-7}")
            print(diff(B, SOFT[model] + ".greedy"))
        if model == "1b":
            print("    \\midrule")


def beh_notes():
    for model, _ in MODELS:
        if not os.path.exists(os.path.join(D, f"beh-{model}.json")):
            continue
        B = ld(f"beh-{model}.json")
        for k in B:
            r = B[k]
            gap = "  share of P->T: " + " ".join(f"{m} {(r[m]['mean'] - B['P.none'][m]['mean']) / (B['T.none'][m]['mean'] - B['P.none'][m]['mean']):+.2f}" for m in M) if not k.endswith(".greedy") else ""
            print(f"% {model} {k}: " + "; ".join(f"{m} {r[m]['mean']:.3f} d {r[m]['diff']:+.3f} [{r[m]['dlo']:+.3f}, {r[m]['dhi']:+.3f}]" for m in M) + gap
                  + "  trunc " + "/".join(f"{r['trunc'][s]:.2f}" for s in ("alpaca", "ifeval", "gsm8k", "math")))


def t07():
    """data/rtable-1b-t07.txt: output of code/rtable.py on T's answers sampled at temperature 0.7, top-p 0.9."""
    import re
    L = open(os.path.join(D, "rtable-1b-t07.txt")).read().splitlines()
    conds = L[1].split()[3:]
    T = {}
    for l in L[2:]:
        t = l.split()
        T[t[0]] = (float(t[2]), [float(x) for x in re.findall(r"(-?\d\.\d\d) \[", l)])
    order = ["p-dpo", "alpaca", "gsm8k", "ifeval", "math"]
    print("    $D$ (nats) & " + " & ".join(f"${T[k][0]:.1f}$" for k in order) + " \\\\\n    \\midrule")
    names = {"generic": "Generic prompt", "s1-auto-paragraph": "27B paragraph", "s1-search-1": "Searched text (system)", "u-search-1": "Searched text (user turn)",
             "s1-paragraph": "Hand-written paragraph", "+soft1": "Soft prompt ($k{=}1$)",
             "+soft16-lr3e-2": "Soft prompt ($k{=}16$)", "+bias": "Per-layer bias", "+lora64": "LoRA ($r{=}64$)"}
    for i, c in enumerate(conds):
        cells = [names[c]] + [sg(T[k][1][i]) for k in order]
        if c == "+soft16-lr3e-2":
            cells = ["\\hl{" + x + "}" for x in cells]
        print("    " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    {"synth": synth, "synth-app": synth_app, "beh": beh_main, "beh-app": beh_app, "beh-notes": beh_notes, "t07": t07}[sys.argv[1]]()
