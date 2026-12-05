#!/usr/bin/env bash
# Tulu-3-8B SFT->DPO: learned rungs, and the text prompts on the same samples.
# Run from the repository root after `source env.sh`.
set -e

# Scale check: the ladder's continuous rungs on Tulu-3-8B SFT->DPO (words there were all at or below 0).
export LFF_MICRO=1536 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash code/stage.sh tulu-sft tulu-dpo p-dpo8b ../tulu/sft-dpo "" soft16 bias lora64

# Tulu-8B SFT->DPO on the same T samples as the fits: the earlier words (hand-written, 27B-written, searched on OLMo),
# then behaviour of P with the fitted soft prompt and bias next to the words.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=runs/tulu/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
S=""; for w in s1-sentence s1-paragraph s1-auto-sentence s1-auto-paragraph s1-search-1; do S="$S --spec $w=$E"; done
python code/score.py --model tulu-sft $S
B=$R/beh; mkdir -p $B
for t in soft16 bias; do
  [ -f $B/P+$t.jsonl ] || python code/genfit.py --P tulu-sft --tag $t --batch 16 --out $B/P+$t.jsonl
done
python code/evalb.py --rm $R/T.test.jsonl $B/*.jsonl
