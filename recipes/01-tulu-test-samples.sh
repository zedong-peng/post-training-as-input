#!/usr/bin/env bash
# Tulu-3-8B: samples of SFT, DPO and Final on the benchmark prompts (4/2/2/2 per prompt), with behaviour metrics.
# Run from the repository root after `source env.sh`.
set -e

R=runs/tulu
python code/gen.py --model tulu-sft --split dev --sets alpaca --limit 40 --n 1 --out $R/dev/tulu-sft.none.alpaca.jsonl
python code/gen.py --model tulu-sft --split dev --sets ifeval --limit 20 --n 1 --out $R/dev/tulu-sft.none.ifeval.jsonl
python code/gen.py --model tulu-sft --split dev --sets gsm8k,math --limit 10 --n 1 --out $R/dev/tulu-sft.none.math.jsonl
python code/gen.py --model tulu-sft --split test --out $R/test/tulu-sft.none.jsonl
python code/evalb.py --rm $R/test/tulu-sft.none.jsonl $R/dev/tulu-sft.none.alpaca.jsonl $R/dev/tulu-sft.none.ifeval.jsonl $R/dev/tulu-sft.none.math.jsonl

R=runs/tulu
python code/gen.py --model tulu-dpo --split dev --sets alpaca --limit 40 --n 1 --out $R/dev/tulu-dpo.none.alpaca.jsonl
python code/gen.py --model tulu-dpo --split dev --sets ifeval --limit 20 --n 1 --out $R/dev/tulu-dpo.none.ifeval.jsonl
python code/gen.py --model tulu-dpo --split dev --sets gsm8k,math --limit 10 --n 1 --out $R/dev/tulu-dpo.none.math.jsonl
python code/gen.py --model tulu-dpo --split test --out $R/test/tulu-dpo.none.jsonl
python code/evalb.py --rm $R/test/tulu-dpo.none.jsonl $R/dev/tulu-dpo.none.alpaca.jsonl $R/dev/tulu-dpo.none.ifeval.jsonl $R/dev/tulu-dpo.none.math.jsonl

R=runs/tulu
python code/gen.py --model tulu-final --split dev --sets alpaca --limit 40 --n 1 --out $R/dev/tulu-final.none.alpaca.jsonl
python code/gen.py --model tulu-final --split dev --sets ifeval --limit 20 --n 1 --out $R/dev/tulu-final.none.ifeval.jsonl
python code/gen.py --model tulu-final --split dev --sets gsm8k,math --limit 10 --n 1 --out $R/dev/tulu-final.none.math.jsonl
python code/gen.py --model tulu-final --split test --out $R/test/tulu-final.none.jsonl
python code/evalb.py --rm $R/test/tulu-final.none.jsonl $R/dev/tulu-final.none.alpaca.jsonl $R/dev/tulu-final.none.ifeval.jsonl $R/dev/tulu-final.none.math.jsonl
