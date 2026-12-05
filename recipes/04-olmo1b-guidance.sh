#!/usr/bin/env bash
# OLMo-2-1B SFT->DPO: guidance-strength sweep of the text prompts.
# Run from the repository root after `source env.sh`.
set -e

# Strength scan of words on OLMo SFT->DPO: is the best g small, and is R(best g) about the squared correlation?
R=runs/olmo/sft-dpo
python code/cfg.py --P olmo1b-sft --words generic,s1-sentence,s1-paragraph --eval $R/T.hold.jsonl,$R/T.test.jsonl --gammas=-1,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5
