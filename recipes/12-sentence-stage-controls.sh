#!/usr/bin/env bash
# Stages built from one sentence, further runs on both instructions: DPO seeds 1 and 2, SFT with four samples per prompt, fresh P_w holdout samples
# for the reverse direction, and three seeds of the 16-vector soft prompt on OLMo-2-1B SFT->DPO. Needs recipes 03 and 11.
# VLLM_PY: interpreter with vLLM (sampling, scoring); OPD_PY: interpreter with transformers + peft (training). Both default to python.
# Run from the repository root after `source env.sh`.
set -e

V=${VLLM_PY:-python}; O=${OPD_PY:-python}; OUT=${LFF_OUT:-$LFF}
CON=data/pairs/w-short-sentence.jsonl

# P and P_w answers to the holdout prompts, and three more P_w answers (one more P answer) per training prompt
$V code/sample_extra.py --P olmo1b-sft --words short-sentence --k-pos 4 --k-neg 2 --hold-baselines

# the seed-0 end models scored on the fresh P_w answers (concise is scored inside eval_lora.py below)
PW=$OUT/runs/olmo/synth-hold/Pw-s1-paragraph.hold.jsonl
$V code/score.py --model olmo1b-sft --spec none=$PW --spec s1-paragraph=$PW
for M in OLMo-2-0425-1B-SFT-ctxd-s1-paragraph OLMo-2-0425-1B-SFT-sftw-s1-paragraph OLMo-2-0425-1B-SFT-dpo-w-s1-paragraph-path; do
  $V code/score.py --model $M --spec none=$PW
done

# training (rank-64 LoRA, lr 5e-5, batch 16, two epochs, as dpo.py and ctxd.py), then sampling and scoring of each checkpoint
$O code/synth_mech.py --P olmo1b-sft --pairs $CON --micro-tokens 2048 --tag dpo-concise-seed1 --mode dpo --beta 1.0 --lr 5e-5 --seed 1 --save-at 100,200
$O code/synth_mech.py --P olmo1b-sft --pairs $CON --micro-tokens 2048 --tag dpo-concise-seed2 --mode dpo --beta 1.0 --lr 5e-5 --seed 2 --save-at 100,200
$O code/synth_mech.py --P olmo1b-sft --pairs $OUT/pairs/w-short-sentence-k4.jsonl --micro-tokens 2048 --tag sft-k4-concise --mode sft_k4 --lr 5e-5 --seed 0 --save-at 100,200
TAGS=""; for t in dpo-concise-seed1 sft-k4-concise dpo-concise-seed2; do TAGS="$TAGS,$t-s100,$t-s200,$t-send"; done; TAGS=${TAGS#,}
$O code/eval_lora.py --P olmo1b-sft --words short-sentence --adapters $TAGS

# the same three runs on the paragraph instruction
PARA=data/pairs/w-s1-paragraph.jsonl
$V code/sample_extra.py --P olmo1b-sft --words s1-paragraph --k-pos 4 --k-neg 2
$O code/synth_mech.py --P olmo1b-sft --pairs $PARA --micro-tokens 2048 --tag dpo-para-seed1 --mode dpo --beta 1.0 --lr 5e-5 --seed 1 --save-at 100,200
$O code/synth_mech.py --P olmo1b-sft --pairs $PARA --micro-tokens 2048 --tag dpo-para-seed2 --mode dpo --beta 1.0 --lr 5e-5 --seed 2 --save-at 100,200
$O code/synth_mech.py --P olmo1b-sft --pairs $OUT/pairs/w-s1-paragraph-k4.jsonl --micro-tokens 2048 --tag sft-k4-para --mode sft_k4 --lr 5e-5 --seed 0 --save-at 100,200
PTAGS=""; for t in dpo-para-seed1 sft-k4-para dpo-para-seed2; do PTAGS="$PTAGS,$t-s100,$t-s200,$t-send"; done; PTAGS=${PTAGS#,}
$O code/eval_lora.py --P olmo1b-sft --words s1-paragraph --adapters $PTAGS

# the tables (figures/data/mech-*.json)
$O code/mechtable.py --words short-sentence --tags $TAGS --boot 10000 --json mech-short-sentence.json
$O code/mechtable.py --words s1-paragraph --tags $PTAGS --boot 10000 --json mech-s1-paragraph.json

# seeds of the 16-vector soft prompt (seed 0 is soft16-lr3e-2 from recipe 03)
SD=runs/olmo/sft-dpo
for s in 1 2; do
  $O code/fit.py --P olmo1b-sft --train $SD/T.train.jsonl --eval $SD/T.hold.jsonl,$SD/T.test.jsonl --kind soft --k 16 --lr 3e-2 --tag soft16-seed$s --seed $s
done
$O code/rtable.py --P olmo1b-sft --T olmo1b-dpo --eval $SD/T.hold.jsonl,$SD/T.test.jsonl --cond +soft16-lr3e-2,+soft16-seed1,+soft16-seed2
