#!/usr/bin/env bash
# OLMo-2-1B SFT->DPO: T's answers as in-context demonstrations, with P's answers on the same prompts as the control.
# The demonstration files come from: python code/mkdemos.py --train runs/olmo/sft-dpo/T.train.jsonl --name sftdpo-demo --k 1,2,4,8 --max 600
# Run from the repository root after `source env.sh`.
set -e

# T's own answers as in-context demos (1/2/4/8), and the same prompts with P's answers as the control for "any demo".
R=runs/olmo/sft-dpo; E=$R/T.hold.jsonl,$R/T.test.jsonl
python - <<'P'
import json
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
import lff
d = json.load(open("words/sftdpo-demo8.json"))["demos"]
llm = LLM(lff.model_path("olmo1b-sft"), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.5)
tok = lff.ensure_template(llm.get_tokenizer())
outs = llm.generate([TokensPrompt(prompt_token_ids=lff.context_ids(tok, u, {})) for u, _ in d],
                    SamplingParams(temperature=1.0, max_tokens=1024, seed=0))
pd = [[u, o.outputs[0].text] for (u, _), o in zip(d, outs)]
for k in (1, 2, 4, 8):
    json.dump({"demos": pd[:k]}, open(f"words/sftdpo-pdemo{k}.json", "w"), ensure_ascii=False, indent=1)
P
S=""
for k in 1 2 4 8; do S="$S --spec sftdpo-demo$k=$E --spec sftdpo-pdemo$k=$E"; done
python code/score.py --model olmo1b-sft $S
