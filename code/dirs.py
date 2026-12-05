"""Mean residual stream after each layer, over the positions that predict T's response tokens (teacher-forced T samples),
under (model, words).  The difference of two such means is a direction per layer (e.g. what some words do to P,
or what the stage did).  usage: python code/dirs.py --model olmo1b-sft --words generic --train FILE --out FILE.pt"""
import argparse, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lff
dev = __import__("os").environ.get("LFF_DEV", "cuda")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--words", default="none", help="comma-separated; one output per words")
ap.add_argument("--train", required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out", required=True, help="output pattern with {w}")
a = ap.parse_args()

tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.model)))
model = AutoModelForCausalLM.from_pretrained(lff.model_path(a.model), dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
layers = model.model.layers
cur = [None] * len(layers)
for i, l in enumerate(layers):
    l.register_forward_hook(lambda m, inp, out, i=i: cur.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0].float()))
byid = lff.by_id()
rows = lff.read_jsonl(a.train)
random.Random(0).shuffle(rows)
rows = [r for r in rows if len(r["ids"]) <= 1500][:a.n]
for w in a.words.split(","):
    words = lff.load_words(w)
    tot, cnt = torch.zeros(len(layers), model.config.hidden_size, device=dev, dtype=torch.float64), 0
    with torch.no_grad():
        for r in rows:
            ctx = lff.context_ids(tok, byid[r["id"]]["prompt"], words, lff.needs_bos(a.model))
            ids = torch.tensor([ctx + r["ids"]], device=dev)
            if ids.shape[1] > 4096:
                continue
            model.model(input_ids=ids)
            s, e = len(ctx) - 1, ids.shape[1] - 1
            tot += torch.stack([h[s:e].sum(0) for h in cur]).double()
            cnt += e - s
    torch.save((tot / cnt).float().cpu(), a.out.format(w=w))
    print(w, cnt, "tokens", flush=True)
