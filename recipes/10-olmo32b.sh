#!/usr/bin/env bash
# OLMo-2-32B SFT->DPO in 4-bit NF4: text prompts, vLLM against Hugging Face scores, soft prompt and bias on one 24 GB card;
# the LoRA-64 ceiling with the layers split over two cards (a LoRA does not fit beside the weights on one).
# These fits use the first 1,000 pool prompts (results/ladder-olmo32b-1000.txt); the reported ones are in recipe 14.
# Run from the repository root after `source env.sh`.
set -e

# Scale: OLMo-2-32B SFT->DPO, both in NF4 (vLLM and HF).  Words first (the question at this scale), a check that vLLM and
# HF score alike, then soft prompt and bias on 1000 train samples, LoRA-16 as the ceiling.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LFF_MICRO=1024
P=olmo32b-sft; T=olmo32b-dpo; R=runs/olmo32b/sft-dpo; mkdir -p $R
[ -f $R/T.hold.jsonl ] || python code/gen.py --model $T --sets p-dpo --split hold --n 1 --out $R/T.hold.jsonl
[ -f $R/T.test.jsonl ] || python code/gen.py --model $T --split test --n 1 --out $R/T.test.jsonl
E=$R/T.hold.jsonl,$R/T.test.jsonl
W="generic s1-sentence s1-paragraph s1-auto-sentence s1-auto-paragraph s1-search-1 u-search-1"
python code/score.py --model $T --spec none=$E
S="--spec none=$E"; for w in $W; do S="$S --spec $w=$E"; done
python code/score.py --model $P $S
python code/rtable.py --P $P --T $T --eval $E --cond $(echo $W | tr " " ",")
python code/fit.py --P $P --train $R/T.hold.jsonl --eval $R/T.hold.jsonl --kind none --tag hf
python - <<PY
import numpy as np, lff
f = "$R/T.hold.jsonl"
v = np.array([sum(x) for x in lff.load_lp(f, "$P", "none")]); h = np.array([sum(x) for x in lff.load_lp(f, "$P+hf", "none")])
print("P on hold, vLLM vs HF NF4 (nats/response): means", v.mean(), h.mean(), "mean |diff|", np.abs(v - h).mean())
PY
[ -f $R/T.train.jsonl ] || python code/gen.py --model $T --sets p-dpo --split train --limit 1000 --n 1 --out $R/T.train.jsonl
for g in soft16 bias lora16; do
  [ -f $R/T.test.jsonl.lp/$P+${g}__none.json ] && continue
  case $g in
    soft*) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind soft --k 16 --tag $g ;;
    lora*) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind lora --rank 16 --tag $g ;;
    *) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind $g --tag $g ;;
  esac
done
python code/rtable.py --P $P --T $T --eval $E --cond $(echo $W | tr " " ","),+soft16,+bias,+lora16

# 32B ceiling: a LoRA does not fit beside the NF4 weights on one 24 GB card, so the layers are split over two
# (run with two cards visible). Rank 64 and the recipe of the 1B and 8B ceilings.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LFF_SPLIT=12GiB,12GiB LFF_MICRO=1024
P=olmo32b-sft; R=$LFF/runs/olmo32b/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
# the split model must score T's samples as the one-card model did (tag hf in d1)
python code/fit.py --P $P --train $R/T.hold.jsonl --eval $R/T.hold.jsonl --kind none --tag hf-split
python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind lora --rank 64 --tag lora64
python code/rtable.py --P $P --T olmo32b-dpo --eval $E --cond generic,s1-search-1,u-search-1,+soft16,+bias,+lora64
