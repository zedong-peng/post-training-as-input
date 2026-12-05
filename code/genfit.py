"""Sample from P with a fitted input from fit.py (soft / hard / bias / lora), for behaviour metrics.
Writes rows like gen.py; one sample per prompt.  usage: python code/genfit.py --P olmo1b-sft --tag soft16 --out FILE"""
import argparse, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--sets", default="alpaca,ifeval,gsm8k,math")
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--temperature", type=float, default=1.0, help="0: greedy")
ap.add_argument("--top-p", type=float, default=1.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = os.environ.get("LFF_DEV", "cuda")
fd = os.path.join(lff.LFF, "runs/fits", f"{a.P}+{a.tag}")
kind = json.load(open(os.path.join(fd, "fit.json")))["kind"]

tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
model = lff.load_causal(a.P, dev)
emb = model.get_input_embeddings()
bos = lff.needs_bos(a.P)
soft = None
if kind == "soft":
    soft = torch.load(os.path.join(fd, "soft.pt")).to(dev)
elif kind == "hard":
    soft = emb.weight[torch.tensor(json.load(open(os.path.join(fd, "hard.json")))["ids"], device=dev)].detach()
elif kind in ("bias", "dir"):
    bias = torch.load(os.path.join(fd, "bias.pt")).to(dev)
    for i, l in enumerate(model.model.layers):
        l.register_forward_hook(lambda mod, inp, out, i=i: (out[0] + bias[i].to(out[0].dtype),) + tuple(out[1:])
                                if isinstance(out, tuple) else out + bias[i].to(out.dtype))
elif kind == "lora":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.path.join(fd, "lora"))
model.eval()


def ctx(prompt):
    """Context embeddings; for soft/hard the system text is replaced by the k fitted vectors (as in fit.py)."""
    if soft is None:
        return emb(torch.tensor(lff.context_ids(tok, prompt, {}, bos), device=dev))
    m1, m2 = "§" * 3, "¤" * 5
    i1, i2 = lff.context_ids(tok, prompt, {"system": m1}, bos), lff.context_ids(tok, prompt, {"system": m2}, bos)
    s = 0
    while i1[s] == i2[s]:
        s += 1
    e = 0
    while i1[-1 - e] == i2[-1 - e]:
        e += 1
    x = emb(torch.tensor(i1[:s] + i1[len(i1) - e:], device=dev))
    return torch.cat([x[:s], soft.to(x.dtype), x[s:]])


rows = lff.prompts(a.sets.split(","), a.split, a.limit)
order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
res = [None] * len(rows)
with torch.no_grad():
    for b in range(0, len(order), a.batch):
        idx = order[b:b + a.batch]
        xs = [ctx(rows[i]["prompt"]) for i in idx]
        L = max(len(x) for x in xs)
        pad = emb(torch.tensor([tok.eos_token_id], device=dev))[0]
        x = torch.stack([torch.cat([pad.expand(L - len(v), -1), v]) for v in xs])
        att = torch.tensor([[0] * (L - len(v)) + [1] * len(v) for v in xs], device=dev)
        samp = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=0) if a.temperature > 0 else dict(do_sample=False)
        out = model.generate(inputs_embeds=x, attention_mask=att, max_new_tokens=a.max_tokens, pad_token_id=tok.eos_token_id, **samp)
        for i, o in zip(idx, out.tolist()):
            ids = o
            fin = "length"
            if tok.eos_token_id in ids:
                ids = ids[:ids.index(tok.eos_token_id)]
                fin = "stop"
            res[i] = dict(id=rows[i]["id"], set=rows[i]["set"], k=0, gen_model=f"{a.P}+{a.tag}", gen_words="none",
                          text=tok.decode(ids), ids=ids, finish=fin)
        print(f"{b + len(idx)}/{len(rows)}", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
lff.write_jsonl(a.out, res)
print("wrote", len(res), a.out)
