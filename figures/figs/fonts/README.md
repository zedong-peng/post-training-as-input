# Figure fonts

Labels, notation and numbers use Helvetica; code uses Computer Modern Typewriter (user, 2026-11-10). Helvetica is drawn with the vendored TeX Gyre Heros regular and bold, its free metric clone: Apple's Helvetica is licensed for Apple machines only and cannot live in this repository. `page.css` loads only the faces in this directory, never installed ones, so every machine exports the same PDFs; `paper/tools/export-figs.sh` fails if a figure embeds any other font or a Type 3 font.

The other vendored faces are `cmuntt.ttf` (CMU Typewriter Text) and `latinmodern-math.ttf` (Latin Modern Math, for symbols Helvetica lacks). CMU is under the SIL Open Font License (`OFL-CMU.txt`); Heros and Latin Modern Math use the GUST Font License (`GUST-FONT-LICENSE.txt`).

These four TTFs are converted from TeX Live 2024's OTF files with `paper/tools/ttf-outlines.py`: `cmuntt.otf` from `cm-unicode`, `texgyreheros-{regular,bold}.otf` from `tex-gyre`, and `latinmodern-math.otf` from `lm-math`. The conversion retains character maps, metrics and layout tables and approximates cubic outlines with quadratic curves within 0.5 font units. Chrome embeds the TrueType outlines as CID fonts; the original CFF outlines produce Type 3 fonts.

To regenerate one font, run `paper/tools/ttf-outlines.py INPUT.otf OUTPUT.ttf` (uv installs its pinned fontTools), then re-export the affected figures and rebuild the paper. `decode-context.py` measures its layout with the same Heros faces. Keep the fonts' licenses with any redistribution.
