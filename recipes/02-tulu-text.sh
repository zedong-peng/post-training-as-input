#!/usr/bin/env bash
# Tulu-3-8B: text prompts on SFT->DPO and DPO->Final (multi-sample forward R), prompts written by the proposer model, reverse KL.
# describe.py needs the proposer server (PROPOSER_URL, or a local server on --port).
# Run from the repository root after `source env.sh`.
set -e

R=runs/tulu/test; T=$R/tulu-dpo.none.jsonl; P=$R/tulu-sft.none.jsonl
python code/score.py --model tulu-sft --spec none=$T,$P --spec generic=$T --spec s1-sentence=$T --spec s1-paragraph=$T --spec s1-demos=$T
python code/score.py --model tulu-dpo --spec none=$T,$P

R=runs/tulu/test; T=$R/tulu-final.none.jsonl; P=$R/tulu-dpo.none.jsonl
python code/score.py --model tulu-dpo --spec none=$T,$P --spec generic=$T --spec s2-sentence=$T --spec s2-paragraph=$T --spec s2-demos=$T
python code/score.py --model tulu-final --spec none=$T,$P

mkdir -p runs/tulu/auto
python code/describe.py --P tulu-sft --T tulu-dpo --port 8771 --out runs/tulu/auto/s1.json
python code/describe.py --P tulu-dpo --T tulu-final --port 8771 --out runs/tulu/auto/s2.json
python code/mkwords.py --stage s1 --T tulu-dpo --auto runs/tulu/auto/s1.json
python code/mkwords.py --stage s2 --T tulu-final --auto runs/tulu/auto/s2.json
R=runs/tulu/test
python code/score.py --model tulu-sft --spec s1-auto-sentence=$R/tulu-dpo.none.jsonl --spec s1-auto-paragraph=$R/tulu-dpo.none.jsonl
python code/score.py --model tulu-dpo --spec s2-auto-sentence=$R/tulu-final.none.jsonl --spec s2-auto-paragraph=$R/tulu-final.none.jsonl

# Tulu SFT->DPO, reverse direction: sample from P+words, score under T and P+words; behaviour of the samples.
R=runs/tulu/test; W="generic s1-paragraph s1-auto-paragraph"
for w in $W; do [ -f $R/tulu-sft.$w.jsonl ] || python code/gen.py --model tulu-sft --words $w --out $R/tulu-sft.$w.jsonl; done
python code/score.py --model tulu-sft $(for w in $W; do echo --spec $w=$R/tulu-sft.$w.jsonl; done)
python code/score.py --model tulu-dpo --spec none=$(echo $W | sed "s|\([^ ]*\)|$R/tulu-sft.\1.jsonl|g; s| |,|g")
python code/evalb.py --rm $(for w in $W; do echo $R/tulu-sft.$w.jsonl; done)
