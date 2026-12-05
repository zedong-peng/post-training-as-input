"""Sample responses from (model, words) on prompt sets."""
import argparse, os
from vllm import LLM, SamplingParams
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--words", default="none")
ap.add_argument("--sets", default="alpaca,ifeval,gsm8k,math")
ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=None, help="samples per prompt (default per set)")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--skip", type=int, default=0, help="leave out the first SKIP prompts (of the --limit taken): a pool sampled in parts")
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--temperature", type=float, default=1.0, help="0: greedy")
ap.add_argument("--top-p", type=float, default=1.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

llm = LLM(lff.model_path(a.model), dtype="bfloat16", max_model_len=4096, seed=a.seed, **lff.vllm_kw(a.model, 0.88))
tok = lff.ensure_template(llm.get_tokenizer())
words = lff.load_words(a.words)
rows = lff.prompts(a.sets.split(","), a.split, a.limit)[a.skip:]
reqs, meta = [], []
skip = 0
for r in rows:
    n = a.n or lff.SIZES[r["set"]][1]
    ids = lff.context_ids(tok, r["prompt"], words, lff.needs_bos(a.model))
    if len(ids) + a.max_tokens > 4096:  # a few pool prompts are too long for the context
        skip += 1
        continue
    reqs.append({"prompt_token_ids": ids})
    meta.append((r, n))
if skip:
    print("skipped", skip, "prompts too long", flush=True)
outs = []
params = [SamplingParams(n=n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed + a.skip + i)
          for i, (r, n) in enumerate(meta)]
res = llm.generate(reqs, params)
for (r, n), o in zip(meta, res):
    for k, c in enumerate(o.outputs):
        outs.append(dict(id=r["id"], set=r["set"], k=k, gen_model=a.model, gen_words=a.words,
                         text=c.text, ids=list(c.token_ids), finish=c.finish_reason))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
lff.write_jsonl(a.out, outs)
print("wrote", len(outs), a.out)
