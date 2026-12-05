#!/usr/bin/env bash
# OLMo-2-1B SFT->DPO: mean residual shifts of texts and of the stage as per-layer biases; span of many texts' shifts and its nulls.
# Run from the repository root after `source env.sh`.
set -e

# Words as directions: the mean shift some words cause in P's residual stream, added as a per-layer bias instead of
# saying the words; as is (scale 1) and with a learned scale per layer.  Same for the shift the stage itself made (T - P).
R=runs/olmo/sft-dpo; D=$R/dirs; mkdir -p $D; E=$R/T.hold.jsonl,$R/T.test.jsonl
W="generic s1-paragraph u-search-1 sftdpo-demo8"
[ -f $D/P.none.pt ] || python code/dirs.py --model olmo1b-sft --words none,${W// /,} --train $R/T.train.jsonl --out "$D/P.{w}.pt"
[ -f $D/T.none.pt ] || python code/dirs.py --model olmo1b-dpo --words none --train $R/T.train.jsonl --out "$D/T.{w}.pt"
fit() { [ -f $R/T.test.jsonl.lp/olmo1b-sft+$1__none.json ] || python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind dir --tag $1 "${@:2}"; }
fit dirT0 --dir $D/T.none.pt,$D/P.none.pt --epochs 0
fit dirT --dir $D/T.none.pt,$D/P.none.pt
for w in $W; do
  fit dir-${w}0 --dir $D/P.$w.pt,$D/P.none.pt --epochs 0
  fit dir-$w --dir $D/P.$w.pt,$D/P.none.pt
done

# The span of the 99 word-search prompts' shifts: how much of DPO's mean shift it holds, and R of its best per-layer scaling.
R=runs/olmo/sft-dpo; D=$R/dirs; E=$R/T.hold.jsonl,$R/T.test.jsonl
[ -f $D/span-words.pt ] || python code/span.py
[ -f $R/T.test.jsonl.lp/olmo1b-sft+dir-span0__none.json ] || python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind dir --tag dir-span0 --dir $D/span-words.pt,$D/zero.pt --epochs 0
[ -f $R/T.test.jsonl.lp/olmo1b-sft+dir-span__none.json ] || python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind dir --tag dir-span --dir $D/span-words.pt,$D/zero.pt

# Nulls for the span result: shifts from 99 unrelated texts as system prompts, and P's top 99 principal directions.
R=runs/olmo/sft-dpo; D=$R/dirs; E=$R/T.hold.jsonl,$R/T.test.jsonl
[ -f $D/span-random.pt ] || python code/span.py --texts random --pca --out span-random
[ -f $R/T.test.jsonl.lp/olmo1b-sft+dir-spanrand__none.json ] || python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind dir --tag dir-spanrand --dir $D/span-random.pt,$D/zero.pt
