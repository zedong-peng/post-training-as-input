#!/bin/sh
# Export self-contained HTML figures in paper/v2/figs/ to tightly cropped PDFs via Chromium + pdfcrop.
set -e
cd "$(dirname "$0")/figs"

if [ -z "$CHROME" ]; then
  for c in \
    $(ls -d "$HOME"/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell \
            "$HOME"/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux64/headless_shell \
            "$HOME"/.cache/puppeteer/chrome/linux-*/chrome-linux64/chrome \
            "$HOME"/.cache/ms-playwright/chromium-*/chrome-linux64/chrome 2>/dev/null | sort -V | tail -1) \
    "$(command -v chromium 2>/dev/null || true)"; do
    [ -x "$c" ] && CHROME="$c" && break
  done
fi
[ -x "$CHROME" ] || { echo "export_figs: no Chrome/headless_shell binary found" >&2; exit 1; }

[ $# -gt 0 ] || set -- fig-headline fig-geometry fig-rlvr fig-synth
for f; do
  rm -f "$f.pdf"
  case "$CHROME" in
    *headless_shell)
      "$CHROME" --no-sandbox --disable-gpu --no-pdf-header-footer \
        --print-to-pdf="$PWD/$f.pdf" "file://$PWD/$f.html" 2>/dev/null ;;
    *)
      "$CHROME" --headless=new --no-sandbox --disable-gpu --no-pdf-header-footer \
        --print-to-pdf="$PWD/$f.pdf" "file://$PWD/$f.html" 2>/dev/null ;;
  esac
  [ -s "$f.pdf" ] || { echo "export_figs: empty PDF for $f" >&2; exit 1; }
  pdfcrop --margins 2 "$f.pdf" "$f.pdf" >/dev/null
  bad=$(pdffonts "$f.pdf" | tail -n +3 | grep -v -E '^[A-Z]{6}\+(TeXGyreHeros|CMUTypewriter|LatinModernMath)-' | grep -v -E '^[[:space:]]*$' || true)
  t3=$(pdffonts "$f.pdf" | grep 'Type 3' || true)
  if [ -n "$bad" ] || [ -n "$t3" ]; then
    echo "export_figs: font check failed for $f:" >&2
    pdffonts "$f.pdf" >&2
    exit 1
  fi
  echo "$f: $(pdfinfo "$f.pdf" | sed -n 's/^Page size: *//p')"
done
