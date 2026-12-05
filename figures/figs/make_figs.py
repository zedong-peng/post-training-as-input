#!/usr/bin/env python3
"""Generate self-contained HTML figures for paper/v2/figs/ using verified metrics."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))

BASE_CSS = """
@font-face { font-family: "Figure Helvetica"; font-weight: 400; src: url(fonts/texgyreheros-regular.ttf) format("truetype"); }
@font-face { font-family: "Figure Helvetica"; font-weight: 600 900; src: url(fonts/texgyreheros-bold.ttf) format("truetype"); }
@font-face { font-family: "Latin Modern Math"; src: url(fonts/latinmodern-math.ttf) format("truetype"); }
:root {
  --ink: #1d1d1d;
  --ink2: #444444;
  --muted: #727272;
  --rule: #cfcfcf;
  --grid: #e8e8e8;
  --blue-dark: #17427e;
  --blue: #2f6db5;
  --blue-light: #8fb6e6;
  --blue-tint: #dce8f7;
  --orange-dark: #b4481d;
  --orange: #eb6834;
  --orange-light: #f4b48c;
  --gray: #8f8f8f;
  --gray-light: #dcdcdc;
  --font: "Figure Helvetica", "Latin Modern Math", sans-serif;
}
@page { size: 560px 600px; margin: 0; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html, body { margin: 0; padding: 0; background: #ffffff; }
/* geometricPrecision: without it Chrome snaps each glyph to whole pixels at these sizes and the letter spacing comes out uneven */
svg { display: block; width: 528px; height: auto; font-family: var(--font); text-rendering: geometricPrecision; }
.p { font-size: 10.8px; fill: var(--ink); font-weight: 400; }
.pl { font-size: 10.8px; fill: var(--ink); font-weight: 700; }
.lab { font-size: 10.2px; fill: var(--ink2); font-weight: 400; }
.tk { font-size: 9.2px; fill: var(--muted); font-weight: 400; }
.val { font-size: 9.0px; font-weight: 400; }
.ax { stroke: var(--rule); stroke-width: 0.9; fill: none; }
.gr { stroke: var(--grid); stroke-width: 0.8; fill: none; }
.zero { stroke: var(--muted); stroke-width: 0.9; stroke-dasharray: 2.5 2.5; fill: none; }
.halo { paint-order: stroke; stroke: #ffffff; stroke-width: 3px; stroke-linejoin: round; }
"""

def wrap_html(title, w, h, body):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{BASE_CSS}</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
{body}
</svg>
</body>
</html>
"""

def star_path(cx, cy, r=5.2, ri=2.2):
    import math
    pts = []
    for i in range(10):
        ang = -math.pi/2 + i * math.pi/5
        rad = r if i % 2 == 0 else ri
        pts.append(f"{cx + rad*math.cos(ang):.2f},{cy + rad*math.sin(ang):.2f}")
    return "M" + " L".join(pts) + " Z"

def diamond_path(cx, cy, r=3.8):
    return f"M{cx:.2f},{cy-r:.2f} L{cx+r:.2f},{cy:.2f} L{cx:.2f},{cy+r:.2f} L{cx-r:.2f},{cy:.2f} Z"

# ==============================================================================
# Figure 1: fig-headline.html (528 x 212)
# (a) Recovery on SFT->DPO across 1B, 8B, 32B (horizontal dot-rail comparison)
# (b) Downstream behavior at Tulu-3-8B (P -> T normalized progress dumbbell)
# ==============================================================================
def make_headline():
    w, h = 528, 212
    s = []
    # Top legend strip (sparse, shape + color)
    leg_y = 12
    s.append(f'<circle cx="10" cy="{leg_y}" r="3.6" fill="var(--orange)"/>')
    s.append(f'<text x="18" y="{leg_y+3.3}" class="lab">Best text</text>')
    s.append(f'<circle cx="77" cy="{leg_y}" r="3.8" fill="var(--blue)"/>')
    s.append(f'<text x="85" y="{leg_y+3.3}" class="lab">16 vectors</text>')
    s.append(f'<path d="{diamond_path(149, leg_y, 4.0)}" fill="var(--blue-dark)"/>')
    s.append(f'<text x="157" y="{leg_y+3.3}" class="lab">Per-layer bias</text>')
    s.append(f'<line x1="235" y1="{leg_y-4.5}" x2="235" y2="{leg_y+4.5}" stroke="var(--ink)" stroke-width="1.8"/>')
    s.append(f'<text x="242" y="{leg_y+3.3}" class="lab">LoRA-64 ceiling</text>')

    # Panel titles (bold ONLY on (a) and (b))
    s.append('<text x="2" y="36" class="p"><tspan class="pl">(a)</tspan> SFT&#8594;DPO recovery, held-out pool</text>')
    s.append('<text x="294" y="36" class="p"><tspan class="pl">(b)</tspan> T&#252;lu-3 8B behavior, P &#8594; T</text>')

    # --- Panel (a): x in [-0.25, 1.0] mapped to [72, 268] ---
    ax0, ax1 = 72.0, 268.0
    def xa(v): return ax0 + (v - (-0.25)) / (1.0 - (-0.25)) * (ax1 - ax0)

    # Grid lines and ticks
    y_top, y_bot = 52, 180
    for tv in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = xa(tv)
        cls = "zero" if tv == 0.0 else "gr"
        s.append(f'<line x1="{xx:.1f}" y1="{y_top}" x2="{xx:.1f}" y2="{y_bot}" class="{cls}"/>')
        lbl = "0" if tv == 0.0 else ("1" if tv == 1.0 else f"{tv:g}")
        s.append(f'<text x="{xx:.1f}" y="{y_bot+13}" text-anchor="middle" class="tk">{lbl}</text>')
    s.append(f'<line x1="{ax0}" y1="{y_bot}" x2="{ax1}" y2="{y_bot}" class="ax"/>')
    s.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{y_bot+26}" text-anchor="middle" class="tk">KL recovery fraction R(c)</text>')

    rows_a = [
        ("OLMo-2 1B", "D = 71", 74,  {"text": -0.04, "s16": 0.64, "bias": 0.77, "lora": 0.89}),
        ("T&#252;lu-3 8B", "D = 28", 118, {"text": -0.04, "s16": 0.66, "bias": 0.67, "lora": 0.74}),
        ("OLMo-2 32B", "D = 73", 162, {"text":  0.02, "s16": 0.67, "bias": 0.75, "lora": 0.81}),
    ]
    for name, sub, yy, vals in rows_a:
        s.append(f'<text x="66" y="{yy-1}" text-anchor="end" class="lab">{name}</text>')
        s.append(f'<text x="66" y="{yy+10}" text-anchor="end" class="tk">{sub}</text>')
        # Horizontal guide rail
        s.append(f'<line x1="{ax0}" y1="{yy}" x2="{ax1}" y2="{yy}" stroke="var(--grid)" stroke-width="1"/>')
        # Subtle connecting bar from 0 to bias/s16
        hi_v = vals.get("bias", vals["s16"])
        s.append(f'<line x1="{xa(0):.1f}" y1="{yy}" x2="{xa(hi_v):.1f}" y2="{yy}" stroke="var(--blue-tint)" stroke-width="6"/>')
        if vals["text"] < 0:
            s.append(f'<line x1="{xa(vals["text"]):.1f}" y1="{yy}" x2="{xa(0):.1f}" y2="{yy}" stroke="var(--orange-light)" stroke-width="4"/>')
        # LoRA ceiling tick
        if "lora" in vals:
            lx = xa(vals["lora"])
            s.append(f'<line x1="{lx:.1f}" y1="{yy-7}" x2="{lx:.1f}" y2="{yy+7}" stroke="var(--ink)" stroke-width="1.8"/>')
            s.append(f'<text x="{lx:.1f}" y="{yy-10}" text-anchor="middle" class="val" fill="var(--ink)">{vals["lora"]:.2f}</text>')
        # Soft 16
        x16 = xa(vals["s16"])
        s.append(f'<circle cx="{x16:.1f}" cy="{yy}" r="3.8" fill="var(--blue)" stroke="#ffffff" stroke-width="1"/>')
        # Avoid collision when 8B s16 (0.66) and bias (0.67) are adjacent
        if name.startswith("T"):
            s.append(f'<text x="{x16-6:.1f}" y="{yy+14}" text-anchor="end" class="val" fill="var(--blue)">{vals["s16"]:.2f}</text>')
        else:
            s.append(f'<text x="{x16:.1f}" y="{yy-8}" text-anchor="middle" class="val" fill="var(--blue)">{vals["s16"]:.2f}</text>')
        # Bias
        xb = xa(vals["bias"])
        s.append(f'<path d="{diamond_path(xb, yy, 4.1)}" fill="var(--blue-dark)" stroke="#ffffff" stroke-width="0.8"/>')
        if name.startswith("T"):
            s.append(f'<text x="{xb+4:.1f}" y="{yy+14}" text-anchor="start" class="val" fill="var(--blue-dark)">{vals["bias"]:.2f}</text>')
        else:  # below the rail: the ceiling label sits above
            s.append(f'<text x="{xb:.1f}" y="{yy+14}" text-anchor="middle" class="val" fill="var(--blue-dark)">{vals["bias"]:.2f}</text>')
        # Best text
        xt = xa(vals["text"])
        s.append(f'<circle cx="{xt:.1f}" cy="{yy}" r="3.8" fill="var(--orange)" stroke="#ffffff" stroke-width="1"/>')
        t_lbl = f"{vals['text']:+.2f}" if vals["text"] > 0 else f"&#8722;{abs(vals['text']):.2f}"
        s.append(f'<text x="{xt:.1f}" y="{yy-8}" text-anchor="middle" class="val" fill="var(--orange-dark)">{t_lbl}</text>')

    # --- Panel (b): share of the P -> T gain on one linear scale, P at 0 and T at 1 ---
    bx0, bx1 = 352.0, 520.0
    umin, umax = -0.62, 1.40
    def xb(u): return bx0 + (u - umin) / (umax - umin) * (bx1 - bx0)

    # Vertical guides for P (0) and T (1)
    s.append(f'<line x1="{xb(0):.1f}" y1="{y_top}" x2="{xb(0):.1f}" y2="{y_bot}" class="zero"/>')
    s.append(f'<line x1="{xb(1):.1f}" y1="{y_top}" x2="{xb(1):.1f}" y2="{y_bot}" stroke="var(--ink)" stroke-width="1.1" stroke-dasharray="3 2.5"/>')
    s.append(f'<text x="{xb(0):.1f}" y="{y_top-4}" text-anchor="middle" class="tk">P (SFT)</text>')
    s.append(f'<text x="{xb(1):.1f}" y="{y_top-4}" text-anchor="middle" class="tk" fill="var(--ink)">T (DPO)</text>')
    s.append(f'<line x1="{bx0}" y1="{y_bot}" x2="{bx1}" y2="{y_bot}" class="ax"/>')
    for u, lbl in [(-0.5, "&#8722;0.5"), (0, "0"), (0.5, "0.5"), (1, "1")]:
        s.append(f'<text x="{xb(u):.1f}" y="{y_bot+13}" text-anchor="middle" class="tk">{lbl}</text>')
    s.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{y_bot+26}" text-anchor="middle" class="tk">Share of P &#8594; T gain</text>')

    # complete benchmarks, one sampled response per prompt (data/beh-8b.json from code/behfull.py); positions use unrounded means
    B = json.load(open(os.path.join(OUT, "..", "data", "beh-8b.json")))
    mean = lambda c, m: B[c][m]["mean"]
    rows_b = [(nm, yy, mean("P.none", m), mean("T.none", m), mean("P.u-search-1", m), mean("P+soft16", m), fmt)
              for nm, yy, m, fmt in [("Alpaca RM", 68, "RM", lambda v: f"{v:.1f}"), ("IFEval", 101, "IFEval", lambda v: f"{v:.2f}"),
                                     ("GSM8K", 134, "GSM8K", lambda v: f"{v:.2f}"), ("MATH-500", 167, "MATH", lambda v: f"{v:.2f}")]]
    for nm, yy, vp, vt, vw, vs16, fmt in rows_b:
        s.append(f'<text x="346" y="{yy+3}" text-anchor="end" class="lab">{nm}</text>')
        s.append(f'<line x1="{bx0}" y1="{yy}" x2="{bx1}" y2="{yy}" stroke="var(--grid)" stroke-width="1"/>')
        uw = (vw - vp) / (vt - vp)
        us = (vs16 - vp) / (vt - vp)
        # Shaded bar from P to soft16
        s.append(f'<line x1="{xb(0):.1f}" y1="{yy}" x2="{xb(us):.1f}" y2="{yy}" stroke="var(--blue-tint)" stroke-width="5.5"/>')
        if uw < 0:
            s.append(f'<line x1="{xb(uw):.1f}" y1="{yy}" x2="{xb(0):.1f}" y2="{yy}" stroke="var(--orange-light)" stroke-width="3.5"/>')
        # Orange dot (best text: the searched prompt in the user turn, as in panel a)
        s.append(f'<circle cx="{xb(uw):.1f}" cy="{yy}" r="3.6" fill="var(--orange)" stroke="#ffffff" stroke-width="0.9"/>')
        s.append(f'<text x="{xb(uw):.1f}" y="{yy-7}" text-anchor="middle" class="val" fill="var(--orange-dark)">{fmt(vw)}</text>')
        # Blue dot (16 soft vectors)
        s.append(f'<circle cx="{xb(us):.1f}" cy="{yy}" r="3.8" fill="var(--blue)" stroke="#ffffff" stroke-width="1"/>')
        if us > 0.8:  # next to the T line: label to its right
            s.append(f'<text x="{max(xb(us), xb(1)) + 7:.1f}" y="{yy+3.2}" class="val" fill="var(--blue-dark)">{fmt(vs16)}</text>')
        else:
            s.append(f'<text x="{xb(us):.1f}" y="{yy-7}" text-anchor="middle" class="val" fill="var(--blue-dark)">{fmt(vs16)}</text>')
        # P baseline value cleanly below left of P line (only where clear)
        if uw >= 0:
            s.append(f'<text x="{xb(0)-5:.1f}" y="{yy+3.2}" text-anchor="end" class="tk">{fmt(vp)}</text>')
        else:
            s.append(f'<text x="{xb(0)+4:.1f}" y="{yy+12}" text-anchor="start" class="tk">{fmt(vp)}</text>')

    return wrap_html("fig-headline", w, h, "\n".join(s))

# ==============================================================================
# Figure 2: fig-geometry.html (528 x 374) — 2x2 Orthogonality & Geometry Panel
# (a) CFG guidance strength sweep on OLMo-2 1B SFT->DPO
# (b) Per-layer residual-stream cosine similarity with DPO shift (layers 1..16)
# (c) Per-response log-ratio correlation r with DPO (test n=1,100; 1B & 8B)
# (d) DPO divergence share & recovery by response token position
# ==============================================================================
def make_geometry():
    w, h = 528, 374
    s = []
    # ---------------- TOP ROW (y = 0 .. 184) ----------------
    s.append('<text x="2" y="13" class="p"><tspan class="pl">(a)</tspan> Guidance sweep, OLMo-2 1B</text>')
    s.append('<text x="272" y="13" class="p"><tspan class="pl">(b)</tspan> Residual cosine with DPO across layers</text>')

    # --- Panel (a): Guidance sweep ---
    ax0, ax1, ay0, ay1 = 38.0, 200.0, 25.0, 149.0
    def xa(g): return ax0 + (g - (-1.0)) / (1.5 - (-1.0)) * (ax1 - ax0)
    def ya(r): return ay1 - (r - (-0.48)) / (0.10 - (-0.48)) * (ay1 - ay0)

    for rv in [-0.4, -0.2, 0.0, 0.1]:
        yy = ya(rv)
        s.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" class="{"zero" if rv==0 else "gr"}"/>')
        lbl = "0" if rv == 0 else (f"&#8722;{abs(rv):g}" if rv < 0 else f"{rv:g}")
        s.append(f'<text x="{ax0-5}" y="{yy+3.2:.1f}" text-anchor="end" class="tk">{lbl}</text>')
    for gv in [-1, -0.5, 0, 0.5, 1, 1.5]:
        xx = xa(gv)
        s.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" class="gr"/>')
        lbl = f"&#8722;{abs(gv):g}" if gv < 0 else f"{gv:g}"
        s.append(f'<text x="{xx:.1f}" y="{ay1+11}" text-anchor="middle" class="tk">{lbl}</text>')
    s.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="ax"/>')
    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="ax"/>')
    s.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+23}" text-anchor="middle" class="tk">Guidance strength &#947;</text>')
    s.append(f'<text x="10" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" transform="rotate(-90 10 {(ay0+ay1)/2:.1f})" class="tk">KL recovery R(&#947;)</text>')

    gs = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    curves_a = [
        ("generic",     [0.00, 0.01, 0.01, 0.00, -0.02, -0.04, -0.06, -0.10, -0.18], "var(--gray)",         "",      0),
        ("gen. (Alp.)", [0.02, 0.03, 0.02, 0.00, -0.03, -0.07, -0.12, -0.18, -0.34], "var(--gray)",         "3 2.5", -4),
        ("sentence",    [-0.17,-0.05,-0.01,0.00,  0.00, -0.03, -0.07, -0.14, -0.37], "var(--orange-light)", "",      1),
        ("paragraph",   [-0.21,-0.06,-0.02,0.00,  0.00, -0.03, -0.08, -0.16, -0.43], "var(--orange)",       "",      5),
    ]
    for lbl, ys, col, dash, dy in curves_a:
        pts = " ".join(f"{xa(g):.1f},{ya(r):.1f}" for g, r in zip(gs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.5"{da} stroke-linejoin="round" stroke-linecap="round"/>')
        for g, r in zip(gs, ys):
            s.append(f'<circle cx="{xa(g):.1f}" cy="{ya(r):.1f}" r="1.9" fill="{col}" stroke="#ffffff" stroke-width="0.6"/>')
        s.append(f'<text x="{ax1+4}" y="{ya(ys[-1])+3+dy:.1f}" class="val" fill="{col if col != "var(--orange-light)" else "var(--orange-dark)"}">{lbl}</text>')

    # --- Panel (b): Per-layer residual-shift cosine similarity (layers 1..16, OLMo-2 1B) ---
    bx0, bx1, by0, by1 = 304.0, 444.0, 25.0, 149.0
    def xb(l): return bx0 + (l - 1) / 15.0 * (bx1 - bx0)
    def yb(c): return by1 - (c - (-0.80)) / (0.32 - (-0.80)) * (by1 - by0)

    for cv in [-0.75, -0.5, -0.25, 0.0, 0.25]:
        yy = yb(cv)
        s.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" class="{"zero" if cv==0 else "gr"}"/>')
        lbl = "0" if cv == 0 else (f"&#8722;{abs(cv):g}" if cv < 0 else f"+{cv:g}")
        s.append(f'<text x="{bx0-5}" y="{yy+3.2:.1f}" text-anchor="end" class="tk">{lbl}</text>')
    for lv in [1, 4, 8, 12, 16]:
        xx = xb(lv)
        s.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" class="gr"/>')
        s.append(f'<text x="{xx:.1f}" y="{by1+11}" text-anchor="middle" class="tk">{lv}</text>')
    s.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="ax"/>')
    s.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" class="ax"/>')
    s.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+23}" text-anchor="middle" class="tk">Transformer layer &#8467;</text>')
    s.append(f'<text x="270" y="{(by0+by1)/2:.1f}" text-anchor="middle" transform="rotate(-90 270 {(by0+by1)/2:.1f})" class="tk">cos(&#916;h<tspan dy="2" font-size="7.0">text</tspan><tspan dy="-2">, &#916;h</tspan><tspan dy="2" font-size="7.0">DPO</tspan><tspan dy="-2">)</tspan></text>')

    # Verified exact per-layer cosines from runs/olmo/sft-dpo/dirs/*.pt
    cos_curves = [
        ("searched (&#8722;0.06)", [0.131,0.171,0.071,0.065,0.023,0.009,-0.068,-0.012,0.014,0.034,0.066,0.074,0.054,0.021,0.001,-0.061], "var(--gray)",        "",      -1),
        ("8 demos (&#8722;0.32)",  [0.092,0.159,0.026,0.012,-0.031,-0.001,-0.010,0.009,-0.018,-0.017,-0.024,-0.042,-0.046,-0.057,-0.132,-0.319], "var(--orange-light)","", -2),
        ("para. (&#8722;0.42)",    [0.211,0.211,0.079,0.055,0.034,-0.019,-0.045,-0.066,-0.014,-0.058,-0.064,-0.100,-0.110,-0.127,-0.302,-0.419], "var(--orange)",      "",  4),
        ("generic (&#8722;0.72)",  [0.240,0.167,0.013,0.023,-0.020,-0.036,-0.069,-0.043,-0.082,-0.172,-0.176,-0.304,-0.349,-0.379,-0.569,-0.715], "var(--orange-dark)", "",  1),
    ]
    for lbl, ys, col, dash, dy in cos_curves:
        pts = " ".join(f"{xb(i+1):.1f},{yb(v):.1f}" for i, v in enumerate(ys))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>')
        s.append(f'<circle cx="{xb(16):.1f}" cy="{yb(ys[-1]):.1f}" r="2.5" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        tcol = "var(--orange-dark)" if col == "var(--orange-light)" else col
        s.append(f'<text x="{bx1+4}" y="{yb(ys[-1])+3+dy:.1f}" class="val" fill="{tcol}">{lbl}</text>')

    # ---------------- BOTTOM ROW (y = 190 .. 374) ----------------
    s.append('<text x="2" y="198" class="p"><tspan class="pl">(c)</tspan> Log-ratio correlation r with DPO (test)</text>')
    s.append('<text x="272" y="198" class="p"><tspan class="pl">(d)</tspan> Divergence share and recovery by position</text>')

    # --- Panel (c): Per-response log-ratio Pearson r (OLMo-2 1B & Tulu-3 8B, test n=1,100) ---
    cx0, cx1, cy0, cy1 = 62.0, 224.0, 218.0, 344.0
    def xc(r): return cx0 + (r - (-0.75)) / (1.05 - (-0.75)) * (cx1 - cx0)

    for rv in [-0.5, 0.0, 0.5, 1.0]:
        xx = xc(rv)
        s.append(f'<line x1="{xx:.1f}" y1="{cy0}" x2="{xx:.1f}" y2="{cy1}" class="{"zero" if rv==0 else "gr"}"/>')
        lbl = "0" if rv == 0 else ("1" if rv == 1 else (f"&#8722;{abs(rv):g}" if rv < 0 else f"+{rv:g}"))
        s.append(f'<text x="{xx:.1f}" y="{cy1+11}" text-anchor="middle" class="tk">{lbl}</text>')
    s.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" class="ax"/>')
    s.append(f'<text x="{(cx0+cx1)/2:.1f}" y="{cy1+23}" text-anchor="middle" class="tk">Pearson r(log P<tspan dy="2" font-size="7.0">c</tspan><tspan dy="-2">/P, log T/P)</tspan></text>')

    # Mini inline legend for 1B (filled circle) vs 8B (hollow diamond)
    s.append('<circle cx="144" cy="210" r="2.6" fill="var(--ink2)"/>')
    s.append('<text x="150" y="213" class="val" fill="var(--ink2)">1B</text>')
    s.append(f'<path d="{diamond_path(176, 210, 3.1)}" fill="#ffffff" stroke="var(--ink)" stroke-width="1.2"/>')
    s.append('<text x="183" y="213" class="val" fill="var(--ink2)">8B</text>')

    # Verified exact test-set (n=1,100) per-response Pearson r
    corr_rows = [
        ("8 demos",     -0.64, None,  "text"),
        ("generic",     -0.55, -0.16, "text"),
        ("hand para.",  -0.47, -0.33, "text"),
        ("27B para.",   -0.31, -0.11, "text"),
        ("searched",    -0.11, -0.04, "text"),   # in the user turn, both models
        ("PEZ-64",      -0.03, None,  "text"),
        ("soft (k=16)", +0.96, +0.95, "vec"),
        ("bias",        +0.96, +0.92, "vec"),
    ]
    n_cr = len(corr_rows)
    for i, (nm, r1, r8, grp) in enumerate(corr_rows):
        yy = cy0 + 7 + i * ((cy1 - cy0 - 14) / (n_cr - 1))
        s.append(f'<text x="{cx0-5}" y="{yy+3:.1f}" text-anchor="end" class="tk" fill="var(--ink2)">{nm}</text>')
        s.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="var(--grid)" stroke-width="0.7"/>')
        col = "var(--orange)" if grp == "text" else "var(--blue)"
        bar_col = "var(--orange-light)" if grp == "text" else "var(--blue-tint)"
        ref_v = r1 if r1 is not None else r8
        x_a, x_b = min(xc(0), xc(ref_v)), max(xc(0), xc(ref_v))
        s.append(f'<line x1="{x_a:.1f}" y1="{yy:.1f}" x2="{x_b:.1f}" y2="{yy:.1f}" stroke="{bar_col}" stroke-width="4.5"/>')
        if r1 is not None:
            s.append(f'<circle cx="{xc(r1):.1f}" cy="{yy:.1f}" r="2.7" fill="{col}" stroke="#ffffff" stroke-width="0.7"/>')
        if r8 is not None:
            s.append(f'<path d="{diamond_path(xc(r8), yy, 3.1)}" fill="#ffffff" stroke="{"var(--orange-dark)" if grp=="text" else "var(--blue-dark)"}" stroke-width="1.2"/>')
        # Clean non-colliding callouts
        if nm == "8 demos":
            s.append(f'<text x="{xc(0)+5:.1f}" y="{yy+3:.1f}" text-anchor="start" class="val" fill="var(--orange-dark)">&#8722;0.64</text>')
        elif nm == "soft (k=16)":
            s.append(f'<text x="{cx1+3:.1f}" y="{yy+3:.1f}" text-anchor="start" class="val" fill="var(--blue-dark)">+0.95</text>')
        elif nm == "bias":
            s.append(f'<text x="{cx1+3:.1f}" y="{yy+3:.1f}" text-anchor="start" class="val" fill="var(--blue-dark)">+0.96</text>')

    # --- Panel (d): Divergence share and recovery by response token position ---
    dx0, dx1, dy0, dy1 = 296.0, 474.0, 212.0, 344.0
    bins = ["1", "2–5", "6–20", "21–100", "101–300", "301+"]
    share = [0.006, 0.007, 0.026, 0.142, 0.289, 0.529]
    def xd(i): return dx0 + (i + 0.5) / len(bins) * (dx1 - dx0)
    def yd(v): return dy1 - (v - (-0.28)) / (1.02 - (-0.28)) * (dy1 - dy0)

    for rv in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = yd(rv)
        s.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" class="{"zero" if rv==0 else "gr"}"/>')
        lbl = "0" if rv == 0 else ("1" if rv == 1 else (f"&#8722;{abs(rv):g}" if rv < 0 else f"{rv:g}"))
        s.append(f'<text x="{dx0-5}" y="{yy+3.2:.1f}" text-anchor="end" class="tk">{lbl}</text>')
    s.append(f'<line x1="{dx0}" y1="{dy1}" x2="{dx1}" y2="{dy1}" class="ax"/>')
    s.append(f'<line x1="{dx0}" y1="{dy0}" x2="{dx0}" y2="{dy1}" class="ax"/>')

    bw = 18
    for i, sh in enumerate(share):
        cx = xd(i)
        y_top_bar = yd(sh)
        y_zero = yd(0)
        s.append(f'<rect x="{cx-bw/2:.1f}" y="{y_top_bar:.1f}" width="{bw}" height="{y_zero-y_top_bar:.1f}" fill="var(--gray-light)"/>')
        s.append(f'<text x="{cx:.1f}" y="{dy1+11}" text-anchor="middle" style="font-size:7.6px;fill:var(--muted)">{bins[i]}</text>')
    s.append(f'<text x="{xd(5):.1f}" y="{yd(0.26):.1f}" text-anchor="middle" class="val" fill="var(--muted)">53%</text>')
    s.append(f'<text x="{xd(4):.1f}" y="{yd(0.14):.1f}" text-anchor="middle" class="val" fill="var(--muted)">29%</text>')
    s.append(f'<text x="{(dx0+dx1)/2:.1f}" y="{dy1+23}" text-anchor="middle" class="tk">Response token position</text>')
    s.append(f'<text x="270" y="{(dy0+dy1)/2:.1f}" text-anchor="middle" transform="rotate(-90 270 {(dy0+dy1)/2:.1f})" class="tk">Per-bin R / share of D</text>')

    lines_d = [
        ("LoRA-64",   [0.68, 0.67, 0.79, 0.91, 0.90, 0.90], "var(--ink)",       "3.5 2.5", -2),
        ("bias",      [0.42, 0.36, 0.62, 0.73, 0.74, 0.81], "var(--blue-dark)", "",        +2),
        ("16 vecs",   [0.43, 0.25, 0.43, 0.60, 0.63, 0.68], "var(--blue)",      "",         0),
        ("best text", [-0.06,-0.23,-0.13,-0.08,-0.04,-0.01],"var(--orange)",    "",         0),
    ]
    for lbl, ys, col, dash, dy in lines_d:
        pts = " ".join(f"{xd(i):.1f},{yd(v):.1f}" for i, v in enumerate(ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.5"{da} stroke-linejoin="round"/>')
        for i, v in enumerate(ys):
            s.append(f'<circle cx="{xd(i):.1f}" cy="{yd(v):.1f}" r="2.3" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        s.append(f'<text x="{dx1+4}" y="{yd(ys[-1])+3.2+dy:.1f}" class="val" fill="{col}">{lbl}</text>')
    s.append(f'<text x="{dx1+4}" y="{yd(0.45)+3.2:.1f}" class="val" fill="var(--muted)">share of D</text>')

    return wrap_html("fig-geometry", w, h, "\n".join(s))

# ==============================================================================
# Figure 3: fig-rlvr.html (528 x 205)
# (a) Recovery across RLVR1 checkpoints (steps 600, 1400, 2600, Final)
# (b) Input (16 vecs) vs per-layer bias at identical 32.8k params on RLVR tests
# ==============================================================================
def make_rlvr():
    w, h = 528, 205
    s = []
    s.append('<text x="2" y="13" class="p"><tspan class="pl">(a)</tspan> Recovery along RLVR1 training, OLMo-2 1B</text>')
    s.append('<text x="284" y="13" class="p"><tspan class="pl">(b)</tspan> Input vs. bias at 32.8k params</text>')

    # --- Panel (a): x = D (nats) from 8.5 to 15.2 ---
    ax0, ax1, ay0, ay1 = 36.0, 214.0, 26.0, 174.0
    def xa(d): return ax0 + (d - 8.8) / (15.0 - 8.8) * (ax1 - ax0)
    def ya(r): return ay1 - (r - 0.25) / (0.76 - 0.25) * (ay1 - ay0)

    for rv in [0.3, 0.4, 0.5, 0.6, 0.7]:
        yy = ya(rv)
        s.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" class="gr"/>')
        s.append(f'<text x="{ax0-5}" y="{yy+3.2:.1f}" text-anchor="end" class="tk">{rv:.1f}</text>')
    for dv in [9, 11, 13, 15]:
        xx = xa(dv)
        s.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" class="gr"/>')
        s.append(f'<text x="{xx:.1f}" y="{ay1+12}" text-anchor="middle" class="tk">{dv}</text>')
    s.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" class="ax"/>')
    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" class="ax"/>')
    s.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+25}" text-anchor="middle" class="tk">Distance from DPO, D (nats/resp.)</text>')
    s.append(f'<text x="10" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" transform="rotate(-90 10 {(ay0+ay1)/2:.1f})" class="tk">KL recovery R(c)</text>')

    ds = [9.54, 11.28, 13.89, 14.25]
    # (R, 95% bootstrap half-width), runs/olmo/dpo-rlvr1{-s600,-s1400,-s2600,}/T.hold.jsonl
    lora = [(0.666, 0.066), (0.674, 0.052), (0.661, 0.042), (0.649, 0.045)]
    s16  = [(0.617, 0.051), (0.457, 0.051), (0.379, 0.044), (0.379, 0.047)]
    bias = [(0.518, 0.057), (0.392, 0.048), (0.359, 0.038), (0.349, 0.037)]

    # Draw LoRA-64, bias, soft16
    for series, col, dash, lbl, dy in [
        (lora, "var(--ink)",        "3.5 2.5", "LoRA-64", 0),
        (s16,  "var(--blue)",       "",        "16 vecs", -2),
        (bias, "var(--blue-light)", "",        "bias",    6),
    ]:
        pts = " ".join(f"{xa(d):.1f},{ya(v):.1f}" for d, (v, _) in zip(ds, series))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.6"{da}/>')
        for d, (v, e) in zip(ds, series):
            cx, cy = xa(d), ya(v)
            s.append(f'<line x1="{cx:.1f}" y1="{ya(v-e):.1f}" x2="{cx:.1f}" y2="{ya(v+e):.1f}" stroke="{col}" stroke-width="0.9" opacity="0.65"/>')
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.8" fill="{col}" stroke="#ffffff" stroke-width="0.9"/>')
        s.append(f'<text x="{ax1+4}" y="{ya(series[-1][0])+3+dy:.1f}" class="val" fill="{col if col != "var(--blue-light)" else "var(--blue-dark)"}">{lbl}</text>')

    # Step & ceiling-share callouts directly on the figure
    s.append(f'<text x="{xa(9.54)+7:.1f}" y="{ya(0.62)-4:.1f}" class="val" fill="var(--blue-dark)">step 600</text>')
    s.append(f'<text x="{xa(11.28)+6:.1f}" y="{ya(0.46)-11:.1f}" class="val" fill="var(--blue-dark)">1400</text>')
    s.append(f'<text x="{xa(14.35):.1f}" y="{ya(0.38)-15:.1f}" text-anchor="end" class="val" fill="var(--blue-dark)">2600</text>')

    # --- Panel (b): horizontal comparison on RLVR1 OOD tests + RLVR1->Instruct ---
    bx0, bx1, by0, by1 = 368.0, 514.0, 32.0, 174.0
    def xb(v): return bx0 + (v - (-0.15)) / (0.68 - (-0.15)) * (bx1 - bx0)

    for tv in [0.0, 0.2, 0.4, 0.6]:
        xx = xb(tv)
        s.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" class="{"zero" if tv==0 else "gr"}"/>')
        s.append(f'<text x="{xx:.1f}" y="{by1+12}" text-anchor="middle" class="tk">{"0" if tv==0 else f"{tv:.1f}"}</text>')
    s.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" class="ax"/>')
    s.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+25}" text-anchor="middle" class="tk">Held-out test recovery R(c)</text>')

    # Mini inline legend at top of panel (b)
    s.append('<rect x="368" y="21" width="7" height="5" fill="var(--blue)"/>')
    s.append('<text x="378" y="26.5" class="val" fill="var(--ink2)">16 vecs</text>')
    s.append('<rect x="418" y="21" width="7" height="5" fill="var(--blue-dark)"/>')
    s.append('<text x="428" y="26.5" class="val" fill="var(--ink2)">bias</text>')
    s.append('<line x1="455" y1="20" x2="455" y2="27" stroke="var(--ink)" stroke-width="1.6"/>')
    s.append('<text x="460" y="26.5" class="val" fill="var(--ink2)">LoRA-64</text>')

    tests_b = [
        ("RLVR1 IFEval",   54,  0.31, 0.31, 0.54),
        ("RLVR1 GSM8K",    88,  0.03, 0.37, 0.58),
        ("RLVR1 MATH",    122,  0.04, 0.36, 0.39),
        ("Instruct MATH", 156, -1.40, 0.35, 0.38),
    ]
    for nm, yy, vs, vb, vl in tests_b:
        s.append(f'<text x="362" y="{yy+2}" text-anchor="end" class="lab">{nm}</text>')
        # Soft16 bar (top half, y-8 to y-1.5)
        if vs >= -0.15:
            x_start, x_end = min(xb(0), xb(vs)), max(xb(0), xb(vs))
            s.append(f'<rect x="{x_start:.1f}" y="{yy-8}" width="{max(1.5, x_end-x_start):.1f}" height="6.8" fill="var(--blue)"/>')
            s.append(f'<text x="{x_end+3:.1f}" y="{yy-2.0}" class="val" fill="var(--blue)">{vs:.2f}</text>')
        else:
            s.append(f'<rect x="{bx0+4:.1f}" y="{yy-8}" width="{xb(0)-(bx0+4):.1f}" height="6.8" fill="var(--orange)"/>')
            s.append(f'<polygon points="{bx0},{yy-4.6} {bx0+5},{yy-8.5} {bx0+5},{yy-0.7}" fill="var(--orange)"/>')
            s.append(f'<text x="{xb(0)+4:.1f}" y="{yy-2.0}" class="val" fill="var(--orange-dark)">&#8722;1.40</text>')
        # Bias bar (bottom half, y+0.5 to y+7.3)
        s.append(f'<rect x="{xb(0):.1f}" y="{yy+0.5}" width="{xb(vb)-xb(0):.1f}" height="6.8" fill="var(--blue-dark)"/>')
        if vl - vb < 0.08:
            # Place inside bar in white when LoRA ceiling tick sits immediately adjacent
            s.append(f'<text x="{xb(vb)-3:.1f}" y="{yy+6.4}" text-anchor="end" class="val" fill="#ffffff">{vb:.2f}</text>')
        else:
            s.append(f'<text x="{xb(vb)+3:.1f}" y="{yy+6.4}" class="val" fill="var(--blue-dark)">{vb:.2f}</text>')
        # LoRA-64 ceiling tick
        s.append(f'<line x1="{xb(vl):.1f}" y1="{yy-10}" x2="{xb(vl):.1f}" y2="{yy+9}" stroke="var(--ink)" stroke-width="1.6"/>')

    return wrap_html("fig-rlvr", w, h, "\n".join(s))

# ==============================================================================
# Figure 4: fig-synth.html (528 x 216)
# Stages built from one sentence: distillation vs SFT vs DPO, best-strength R(w) against distance from P.
# Points are (D, best-strength R, 95% half-width) from code/mechtable.py and code/cfgtable.py: the seed-0 runs at steps 25, 50, 100,
# 200, end; DPO seeds 1 and 2 and SFT with 4 samples per prompt at steps 100, 200, end.
# ==============================================================================
def make_synth():
    w, h = 528, 216
    s = []
    ly = 11
    def leg_line(x, col, dash=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<line x1="{x}" y1="{ly}" x2="{x+18}" y2="{ly}" stroke="{col}" stroke-width="1.7"{da}/>')
    leg_line(36, "var(--blue)")
    s.append(f'<circle cx="45" cy="{ly}" r="2.7" fill="var(--blue)" stroke="#ffffff" stroke-width="0.8"/>')
    s.append(f'<text x="59" y="{ly+3.3}" class="lab">Distillation</text>')
    leg_line(128, "var(--blue-dark)", "3.5 2.5")
    s.append(f'<rect x="134.5" y="{ly-2.5}" width="5" height="5" fill="#ffffff" stroke="var(--blue-dark)" stroke-width="1.2"/>')
    s.append(f'<text x="151" y="{ly+3.3}" class="lab">SFT</text>')
    leg_line(182, "var(--blue-dark)", "3.5 2.5")
    s.append(f'<rect x="188.5" y="{ly-2.5}" width="5" height="5" fill="var(--blue-dark)"/>')
    s.append(f'<text x="205" y="{ly+3.3}" class="lab">SFT, 4 samples per prompt</text>')
    leg_line(344, "var(--orange)")
    s.append(f'<circle cx="353" cy="{ly}" r="2.7" fill="var(--orange)" stroke="#ffffff" stroke-width="0.8"/>')
    s.append(f'<text x="367" y="{ly+3.3}" class="lab">DPO</text>')
    s.append(f'<path d="{star_path(408, ly, 4.8, 2.0)}" fill="var(--ink)"/>')
    s.append(f'<text x="417" y="{ly+3.3}" class="lab">P with the sentence</text>')

    panels = [
        dict(pl="(a)", title="&#8220;Answer as briefly as possible.&#8221;", x0=38.0, x1=248.0, xmax=10.0, xticks=[0, 2, 4, 6, 8, 10], star=SYNTH["concise"]["star"],
             dist=[(2.76,0.48,0.05), (4.05,0.74,0.04), (4.19,0.86,0.04), (4.29,0.89,0.03), (4.26,0.90,0.03)],
             sft=[(1.98,0.24,0.04), (3.64,0.40,0.05), (5.68,0.50,0.06), (7.52,0.45,0.06), (9.25,0.39,0.07)],
             dpo=[(0.98,0.14,0.08), (2.92,0.17,0.03), (4.09,0.15,0.04), (5.52,0.19,0.03), (6.46,0.24,0.03)],
             dpo_more=SYNTH["concise"]["dpo_more"], sft4=SYNTH["concise"]["sft4"]),
        dict(pl="(b)", title="&#8220;Your answers are too thin. &#8230;&#8221;", x0=294.0, x1=514.0, xmax=24.0, xticks=[0, 6, 12, 18, 24], star=SYNTH["paragraph"]["star"],
             dist=[(5.42,0.32,0.05), (8.72,0.57,0.04), (10.85,0.71,0.03), (10.93,0.78,0.02), (10.94,0.80,0.02)],
             sft=[(2.72,0.19,0.05), (9.65,0.35,0.04), (13.61,0.35,0.05), (19.70,0.34,0.06), (22.37,0.27,0.06)],
             dpo=[(1.45,0.05,0.09), (5.65,0.19,0.03), (10.70,0.21,0.03), (11.20,0.22,0.03), (12.27,0.22,0.03)],
             dpo_more=SYNTH["paragraph"]["dpo_more"], sft4=SYNTH["paragraph"]["sft4"]),
    ]
    py0, py1 = 44.0, 184.0
    def yv(r): return py1 - r / 1.06 * (py1 - py0)
    s.append(f'<text x="10" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 10 {(py0+py1)/2:.1f})" class="tk">Share recovered by the sentence, R(w)</text>')

    for ip, P in enumerate(panels):
        x0, x1 = P["x0"], P["x1"]
        def xv(d): return x0 + d / P["xmax"] * (x1 - x0)
        s.append(f'<text x="{x0}" y="35" class="p"><tspan class="pl">{P["pl"]}</tspan> {P["title"]}</text>')
        for rv in [0.0, 0.25, 0.5, 0.75, 1.0]:
            yy = yv(rv)
            s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" class="gr"/>')
            if ip == 0 and rv in (0.0, 0.5, 1.0):
                s.append(f'<text x="{x0-5}" y="{yy+3.2:.1f}" text-anchor="end" class="tk">{"0" if rv==0 else ("1" if rv==1 else "0.5")}</text>')
        for xt in P["xticks"]:
            xx = xv(xt)
            s.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" class="gr"/>')
            s.append(f'<text x="{xx:.1f}" y="{py1+12}" text-anchor="middle" class="tk">{xt}</text>')
        s.append(f'<line x1="{x0}" y1="{py1}" x2="{x1}" y2="{py1}" class="ax"/>')
        s.append(f'<line x1="{x0}" y1="{py0}" x2="{x0}" y2="{py1}" class="ax"/>')
        s.append(f'<text x="{(x0+x1)/2:.1f}" y="{py1+25}" text-anchor="middle" class="tk">Distance from P, D (nats per response)</text>')

        sx, sy = xv(P["star"]), yv(1.0)
        s.append(f'<line x1="{sx:.1f}" y1="{sy+5:.1f}" x2="{sx:.1f}" y2="{py1}" stroke="var(--rule)" stroke-width="0.9" stroke-dasharray="2.5 2.5"/>')
        s.append(f'<path d="{star_path(sx, sy, 5.0, 2.1)}" fill="var(--ink)"/>')

        def line(pts, col, width, dash=""):
            da = f' stroke-dasharray="{dash}"' if dash else ""
            s.append(f'<polyline points="{" ".join(f"{xv(d):.1f},{yv(r):.1f}" for d, r, _ in pts)}" fill="none" stroke="{col}" stroke-width="{width}"{da} stroke-linejoin="round"/>')
        def whisker(d, r, e, col):
            s.append(f'<line x1="{xv(d):.1f}" y1="{yv(r-e):.1f}" x2="{xv(d):.1f}" y2="{yv(r+e):.1f}" stroke="{col}" stroke-width="0.9" opacity="0.7"/>')

        # DPO: the two further seeds first (thin), then seed 0
        for run in P["dpo_more"]:
            line(run, "var(--orange-light)", 1.2)
            for d, r, e in run:
                s.append(f'<circle cx="{xv(d):.1f}" cy="{yv(r):.1f}" r="2.1" fill="var(--orange-light)" stroke="#ffffff" stroke-width="0.7"/>')
        line(P["dpo"], "var(--orange)", 1.6)
        whisker(*P["dpo"][-1], "var(--orange)")
        for d, r, e in P["dpo"]:
            s.append(f'<circle cx="{xv(d):.1f}" cy="{yv(r):.1f}" r="2.7" fill="var(--orange)" stroke="#ffffff" stroke-width="0.9"/>')

        # SFT with 4 samples per prompt (filled squares), SFT (hollow squares)
        if P["sft4"]:
            line(P["sft4"], "var(--blue-dark)", 1.3, "3.5 2.5")
            whisker(*P["sft4"][-1], "var(--blue-dark)")
            for d, r, e in P["sft4"]:
                s.append(f'<rect x="{xv(d)-2.4:.1f}" y="{yv(r)-2.4:.1f}" width="4.8" height="4.8" fill="var(--blue-dark)"/>')
        line(P["sft"], "var(--blue-dark)", 1.5, "3.5 2.5")
        whisker(*P["sft"][2], "var(--blue-dark)"); whisker(*P["sft"][-1], "var(--blue-dark)")
        for d, r, e in P["sft"]:
            s.append(f'<rect x="{xv(d)-2.6:.1f}" y="{yv(r)-2.6:.1f}" width="5.2" height="5.2" fill="#ffffff" stroke="var(--blue-dark)" stroke-width="1.2"/>')

        line(P["dist"], "var(--blue)", 1.8)
        whisker(*P["dist"][-1], "var(--blue)")
        for d, r, e in P["dist"]:
            s.append(f'<circle cx="{xv(d):.1f}" cy="{yv(r):.1f}" r="2.9" fill="var(--blue)" stroke="#ffffff" stroke-width="0.9"/>')

        # end-of-training values
        s.append(f'<text x="{xv(P["dist"][-1][0])+6:.1f}" y="{yv(P["dist"][-1][1])+3:.1f}" class="val" fill="var(--blue)">{P["dist"][-1][1]:.2f}</text>')
        s.append(f'<text x="{xv(P["sft"][-1][0]):.1f}" y="{yv(P["sft"][-1][1])-12:.1f}" text-anchor="middle" class="val" fill="var(--blue-dark)">{P["sft"][-1][1]:.2f}</text>')
        s.append(f'<text x="{xv(P["dpo"][-1][0])+6:.1f}" y="{yv(P["dpo"][-1][1])+3:.1f}" class="val" fill="var(--orange-dark)">{P["dpo"][-1][1]:.2f}</text>')
        if P["sft4"]:
            s.append(f'<text x="{xv(P["sft4"][-1][0])+6:.1f}" y="{yv(P["sft4"][-1][1])+3:.1f}" class="val" fill="var(--blue-dark)">{P["sft4"][-1][1]:.2f}</text>')

    return wrap_html("fig-synth", w, h, "\n".join(s))

# DPO seeds 1 and 2 and SFT with 4 samples per prompt (code/mechtable.py --json; D, best-strength R, 95% half-width).
SYNTH = {
    "concise": dict(star=5.13,
                    dpo_more=[
                        [(4.10, 0.21, 0.04), (4.80, 0.16, 0.04), (4.92, 0.20, 0.04)],
                        [(3.68, 0.13, 0.02), (5.58, 0.18, 0.03), (6.13, 0.21, 0.03)],
                    ],
                    sft4=[(5.46, 0.64, 0.06), (6.18, 0.61, 0.05), (6.67, 0.59, 0.06)]),
    "paragraph": dict(star=16.63,
                      dpo_more=[
                          [(10.04, 0.21, 0.03), (11.33, 0.24, 0.03), (12.62, 0.24, 0.03)],
                          [(11.82, 0.24, 0.04), (11.25, 0.22, 0.03), (11.60, 0.23, 0.03)],
                      ],
                      sft4=[(12.19, 0.56, 0.03), (14.14, 0.55, 0.05), (14.27, 0.52, 0.05)]),
}

figs = {
    "fig-headline.html": make_headline(),
    "fig-geometry.html": make_geometry(),
    "fig-rlvr.html": make_rlvr(),
    "fig-synth.html": make_synth(),
}
for fn, content in figs.items():
    with open(os.path.join(OUT, fn), "w") as f:
        f.write(content)
    print("wrote", fn)
