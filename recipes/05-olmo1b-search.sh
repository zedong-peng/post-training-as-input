#!/usr/bin/env bash
# OLMo-2-1B SFT->DPO: score-guided prompt search (6 rounds, 96 candidates). wsearch.py propose needs the proposer server.
# Run from the repository root after `source env.sh`.
set -e

# Optimised words for OLMo SFT->DPO: 27B proposes, the 1B scores on 300 train samples; best 3 then scored on hold and test.
R=runs/olmo/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
A="--P olmo1b-sft --T olmo1b-dpo --train $R/T.train.jsonl --state $R/wsearch.json"
python code/wsearch.py score $A
for i in 1 2 3 4 5 6; do
  python code/wsearch.py propose $A
  python code/wsearch.py score $A
done
python code/wsearch.py export $A --prefix s1-search
python code/score.py --model olmo1b-sft --spec s1-search-1=$E --spec s1-search-2=$E --spec s1-search-3=$E
