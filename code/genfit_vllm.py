"""Samples from P with a fitted soft prompt, through vLLM: the context is passed as embeddings, with the k fitted
vectors in the system slot (the splice of fit.py and genfit.py).  For models where Hugging Face generation is too slow.
--check N: no sampling; greedy answers to N prompts from token ids and from the embeddings of the same ids must agree,
and with --ref (greedy genfit.py samples of the same fit) the soft-prompt answers are compared with Hugging Face's."""
import argparse, glob, json, os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")
import torch
from vllm import LLM, SamplingParams
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--sets", default="alpaca,ifeval,gsm8k,math")
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--temperature", type=float, default=1.0, help="0: greedy")
ap.add_argument("--top-p", type=float, default=1.0)
ap.add_argument("--check", type=int, default=0)
ap.add_argument("--ref", default="", help="--check: greedy samples of the same fit from genfit.py")
ap.add_argument("--out", default="")
a = ap.parse_args()


def fit_dir(name):
    for root in (os.environ.get("LFF_OUT", ""), lff.LFF):
        d = os.path.join(root, "runs/fits", name)
        if root and os.path.exists(os.path.join(d, "soft.pt")):
            return d
    raise SystemExit(f"no soft prompt {name}")


def embedding(path):
    """The input embedding matrix, read from the checkpoint without building the model."""
    key = "model.embed_tokens.weight"
    for idx in glob.glob(os.path.join(path, "*.index.json")):
        f = os.path.join(path, json.load(open(idx))["weight_map"][key])
        break
    else:
        f = (glob.glob(os.path.join(path, "model.safetensors")) + glob.glob(os.path.join(path, "pytorch_model.bin")))[0]
    if f.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(f, "pt") as h:
            return h.get_tensor(key)
    return torch.load(f, map_location="cpu", mmap=True, weights_only=True)[key].clone()


path = lff.model_path(a.P)
# vLLM 0.11's OLMo-2 class takes inputs_embeds in forward but lacks the lookup the embedding path calls for token ids.
from vllm.model_executor.models import olmo2
if not hasattr(olmo2.Olmo2ForCausalLM, "get_input_embeddings"):
    olmo2.Olmo2ForCausalLM.get_input_embeddings = lambda self, input_ids: self.model.embed_tokens(input_ids)
# The engine first: it is a forked process (so it inherits the line above), and a fork taken after torch has started
# its CPU threads hangs at start-up.
llm = LLM(path, dtype="bfloat16", max_model_len=4096, seed=a.seed, enable_prompt_embeds=True, **lff.vllm_kw(a.P, 0.88))
E = embedding(path).to(torch.bfloat16)
soft = torch.load(os.path.join(fit_dir(f"{a.P}+{a.tag}"), "soft.pt"), map_location="cpu").to(torch.bfloat16)
tok = lff.ensure_template(llm.get_tokenizer())
bos = lff.needs_bos(a.P)


def ctx(prompt):
    m1, m2 = "§" * 3, "¤" * 5
    i1, i2 = lff.context_ids(tok, prompt, {"system": m1}, bos), lff.context_ids(tok, prompt, {"system": m2}, bos)
    s = 0
    while i1[s] == i2[s]:
        s += 1
    e = 0
    while i1[-1 - e] == i2[-1 - e]:
        e += 1
    x = E[torch.tensor(i1[:s] + i1[len(i1) - e:])]
    return torch.cat([x[:s], soft, x[s:]])


rows = lff.prompts(a.sets.split(","), a.split, a.check or a.limit)
if a.check:
    greedy = SamplingParams(n=1, temperature=0, max_tokens=256)
    ids = [lff.context_ids(tok, r["prompt"], {}, bos) for r in rows]
    by_ids = llm.generate([{"prompt_token_ids": i} for i in ids], greedy)
    by_emb = llm.generate([{"prompt_embeds": E[torch.tensor(i)]} for i in ids], greedy)
    again = llm.generate([{"prompt_token_ids": i} for i in ids[::-1]], greedy)[::-1]  # the same requests, batched in another order

    def agree(xs, ys):
        pre = []
        for x, y in zip(xs, ys):
            x, y, n = list(x.outputs[0].token_ids), list(y.outputs[0].token_ids), 0
            while n < min(len(x), len(y)) and x[n] == y[n]:
                n += 1
            pre.append((n, max(len(x), len(y))))
        short = sorted(n for n, m in pre if n < m)
        return (f"{sum(n == m for n, m in pre)}/{len(pre)} answers identical; where they differ, the common prefix is "
                f"{short[0] if short else '-'} (min) / {short[len(short) // 2] if short else '-'} (median) tokens")

    print("check: token ids vs the same token ids in another order, greedy:", agree(by_ids, again), flush=True)
    print("check: token ids vs their embeddings, greedy:", agree(by_ids, by_emb), flush=True)
    if a.ref:
        ref = {r["id"]: r["ids"][:256] for r in lff.read_jsonl(a.ref)}
        got = llm.generate([{"prompt_embeds": ctx(r["prompt"])} for r in rows], greedy)
        pre = []
        for r, o in zip(rows, got):
            x, y = list(o.outputs[0].token_ids), ref[r["id"]]
            if x and x[-1] == tok.eos_token_id:
                x = x[:-1]
            n = 0
            while n < min(len(x), len(y)) and x[n] == y[n]:
                n += 1
            pre.append((n, max(len(x), len(y))))
        short = sorted(n for n, m in pre if n < m)
        print(f"check: soft prompt, vLLM vs Hugging Face greedy: {sum(n == m for n, m in pre)}/{len(pre)} identical over 256 tokens; "
              f"where they differ, the common prefix is {short[0] if short else '-'} (min) / {short[len(short) // 2] if short else '-'} (median) tokens", flush=True)
    raise SystemExit(0)

params = [SamplingParams(n=1, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed + i) for i in range(len(rows))]
res = []
for j in range(0, len(rows), 512):  # in parts: the embeddings of a whole benchmark at 32B are several GB
    res += llm.generate([{"prompt_embeds": ctx(r["prompt"])} for r in rows[j:j + 512]], params[j:j + 512])
outs = []
for r, o in zip(rows, res):
    c = o.outputs[0]
    ids = list(c.token_ids)
    if ids and ids[-1] == tok.eos_token_id:  # genfit.py drops the end-of-turn token
        ids = ids[:-1]
    outs.append(dict(id=r["id"], set=r["set"], k=0, gen_model=f"{a.P}+{a.tag}", gen_words="none",
                     text=tok.decode(ids), ids=ids, finish=c.finish_reason))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
lff.write_jsonl(a.out, outs)
print("wrote", len(outs), a.out)
