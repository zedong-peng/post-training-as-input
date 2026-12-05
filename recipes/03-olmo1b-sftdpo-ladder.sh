#!/usr/bin/env bash
# OLMo-2-1B SFT->DPO: T's samples, text prompts, and the learned rungs (soft prompts, PEZ tokens, bias, LoRA).
# Run from the repository root after `source env.sh`.
set -e

R=runs/olmo/sft-dpo; mkdir -p $R
[ -f $R/T.train.jsonl ] || python code/gen.py --model olmo1b-dpo --sets p-dpo --split train --n 1 --out $R/T.train.jsonl
[ -f $R/T.hold.jsonl ] || python code/gen.py --model olmo1b-dpo --sets p-dpo --split hold --n 1 --out $R/T.hold.jsonl
[ -f $R/T.test.jsonl ] || python code/gen.py --model olmo1b-dpo --split test --n 1 --out $R/T.test.jsonl
E=$R/T.hold.jsonl,$R/T.test.jsonl
python code/score.py --model olmo1b-dpo --spec none=$E
python code/score.py --model olmo1b-sft --spec none=$E --spec generic=$E --spec s1-sentence=$E --spec s1-paragraph=$E
python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind soft --k 16 --tag soft16

# OLMo SFT->DPO: ceiling first, then the HF check, the soft-prompt lr check, and the other rungs.
R=runs/olmo/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
bash code/stage.sh olmo1b-sft olmo1b-dpo p-dpo sft-dpo "" lora64 none
for lr in 1e-2 3e-2; do
  [ -f $R/T.test.jsonl.lp/olmo1b-sft+soft16-lr$lr"__none.json" ] || python code/fit.py --P olmo1b-sft --train $R/T.train.jsonl --eval $E --kind soft --k 16 --lr $lr --tag soft16-lr$lr
done
bash code/stage.sh olmo1b-sft olmo1b-dpo p-dpo sft-dpo "" bias lora1 soft1 soft64

# Same words appended to the user turn instead of a system message.
R=runs/olmo/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
python code/score.py --model olmo1b-sft --spec u-search-1=$E --spec u-s1-sentence=$E --spec u-s1-paragraph=$E

# OLMo SFT->DPO, discrete tokens: k vocabulary tokens found by projected gradient (PEZ).
bash code/stage.sh olmo1b-sft olmo1b-dpo p-dpo sft-dpo "" hard16 hard64
