#!/usr/bin/env bash
# OLMo-2-1B: DPO->RLVR1 (and its checkpoints), Base->SFT, RLVR1->Instruct.
# Run from the repository root after `source env.sh`.
set -e

# The other OLMo stages: ceiling, soft prompt, bias, rank 1.
bash code/stage.sh olmo1b-dpo olmo1b-rlvr1 p-rlvr1 dpo-rlvr1 rl. lora64 soft16 bias lora1
bash code/stage.sh olmo1b-base olmo1b-sft p-sft base-sft "" lora64 soft16 bias lora1
bash code/stage.sh olmo1b-rlvr1 olmo1b-final p-rlvrmath rlvr1-final "" lora64 soft16 bias lora1

# The rest of the stages (b6 stopped on a too-long SFT prompt), and rank 1 on DPO->RLVR again at a lower lr
# (5e-4 blew up a few responses there).
bash code/stage.sh olmo1b-base olmo1b-sft p-sft base-sft "" lora64 soft16 bias lora1
bash code/stage.sh olmo1b-rlvr1 olmo1b-final p-rlvrmath rlvr1-final "" lora64 soft16 bias lora1
R=runs/olmo/dpo-rlvr1
[ -f $R/T.test.jsonl.lp/olmo1b-dpo+rl.lora1-lr2e-4__none.json ] || python code/fit.py --P olmo1b-dpo --train $R/T.train.jsonl --eval $R/T.hold.jsonl,$R/T.test.jsonl --kind lora --rank 1 --lr 2e-4 --tag rl.lora1-lr2e-4

# base->SFT with words: SFT's own answers as demos (1/2/4), and a URIAL-style preamble plus 3 demos.
R=runs/olmo/base-sft; E=$R/T.hold.jsonl,$R/T.test.jsonl
python code/mkdemos.py --train $R/T.train.jsonl --name basesft-demo --k 1,2,3,4 --max 600
python - <<'P'
import json
pre = ("Below are conversations between a human and an AI assistant (you). You are a helpful, respectful and honest "
       "assistant. Always answer as helpfully as possible. Your answers should be well structured and give detailed "
       "information, in an engaging tone. Do not include harmful, biased or unethical content. If a question does not "
       "make sense or is not factually coherent, explain why instead of answering something incorrect. If you do not "
       "know the answer, say so instead of making something up.")
d = json.load(open("words/basesft-demo3.json"))["demos"]
json.dump({"system": pre, "demos": d}, open("words/basesft-urial.json", "w"), ensure_ascii=False, indent=1)
json.dump({"system": pre}, open("words/basesft-urial-pre.json", "w"), ensure_ascii=False, indent=1)
P
S=""
for w in basesft-demo1 basesft-demo2 basesft-demo4 basesft-urial basesft-urial-pre; do S="$S --spec $w=$E"; done
python code/score.py --model olmo1b-base $S

# RLVR1 checkpoints as T, P = DPO: does the input share fall as RL goes on?
for s in 200 600 1400 2600; do
  bash code/stage.sh olmo1b-dpo olmo1b-rlvr1-s$s p-rlvr1 dpo-rlvr1-s$s s$s. soft16 bias lora64
done
