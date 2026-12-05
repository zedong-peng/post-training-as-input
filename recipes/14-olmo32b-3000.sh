#!/usr/bin/env bash
# OLMo-2-32B SFT->DPO in 4-bit NF4, as reported: the learned rungs fitted on 3,000 pool prompts (2,999 once the one
# that exceeds the context is dropped; recipe 10 used the first 1,000),
# and behaviour on the complete benchmarks for P, T, and P with the 16 fitted vectors. Needs recipe 10 (and 03, 13 for the check at the end).
# VLLM_PY: interpreter with vLLM; OPD_PY: interpreter with transformers + peft. Both default to python.
# Run from the repository root after `source env.sh`.
set -e

V=${VLLM_PY:-python}; O=${OPD_PY:-python}; OUT=${LFF_OUT:-$LFF}
S=runs/olmo32b/sft-dpo; D=$OUT/runs/olmo32b/sft-dpo-3k; B=$OUT/runs/beh-full/olmo32b; mkdir -p $D $B
P=olmo32b-sft; T=olmo32b-dpo; E=$S/T.hold.jsonl,$S/T.test.jsonl
export LFF_MICRO=1024

# T's answers to pool prompts 1000-2999 of the training split
for k in 1000 2000; do
  $V code/gen.py --model $T --sets p-dpo --split train --skip $k --limit $((k + 1000)) --n 1 --out $D/T.train-$k.jsonl
done
TRAIN=$S/T.train.jsonl,$D/T.train-1000.jsonl,$D/T.train-2000.jsonl

# soft prompt and bias on one 24 GB card, the LoRA with the layers split over two
$O code/fit.py --P $P --train $TRAIN --eval $E --kind soft --k 16 --tag soft16-3k
$O code/fit.py --P $P --train $TRAIN --eval $E --kind bias --tag bias-3k
LFF_SPLIT=12GiB,12GiB $O code/fit.py --P $P --train $TRAIN --eval $E --kind lora --rank 64 --tag lora64-3k
$O code/rtable.py --P $P --T $T --eval $E \
  --cond generic,s1-sentence,s1-paragraph,s1-auto-sentence,s1-auto-paragraph,s1-search-1,u-search-1,+soft16-3k,+bias-3k,+lora64-3k

# behaviour on the complete benchmarks, one sampled response per prompt. All three conditions are sampled by vLLM;
# the soft prompt goes in as embeddings (genfit_vllm.py), since Hugging Face generation at 32B would take most of a day.
$V code/gen.py --model $P --words none --split all --n 1 --out $B/P.none.jsonl
$V code/gen.py --model $T --split all --n 1 --out $B/T.none.jsonl
$V code/genfit_vllm.py --P $P --tag soft16-3k --split all --out $B/P+soft16-3k.jsonl
$O code/evalb.py --rm $B/*.jsonl
$O code/behfull.py $B --json beh-32b.json   # figures/data/beh-32b.json

# check of the embedding path on OLMo-2-1B: greedy answers from token ids, from their embeddings, and from Hugging Face
# (genfit.py, recipe 13); then the 1B soft prompt sampled on the complete benchmarks, paired with Hugging Face's samples
$V code/genfit_vllm.py --P olmo1b-sft --tag soft16-lr3e-2 --split all --check 64 --ref $OUT/runs/beh-full/olmo/P+soft16-lr3e-2.greedy.jsonl
K=$OUT/runs/beh-check/cmp; mkdir -p $K
$V code/genfit_vllm.py --P olmo1b-sft --tag soft16-lr3e-2 --split all --out $K/vllm.jsonl
for e in jsonl jsonl.beh.json; do cp $OUT/runs/beh-full/olmo/P+soft16-lr3e-2.$e $K/hf.$e; cp $OUT/runs/beh-full/olmo/T.none.$e $K/T.none.$e; done
$O code/evalb.py --rm $K/vllm.jsonl
$O code/behfull.py $K --ref hf
