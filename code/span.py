"""How much of the stage's mean shift lies in the span of the shifts that many system prompts cause.
Per layer, least-squares projection of (T - P) onto span{P+text - P} for the word-search candidates; fraction of
squared norm explained, against random directions of the same count.  Saves the projection for fit.py --kind dir."""
import argparse, json, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", default="olmo1b-sft")
ap.add_argument("--state", default="runs/olmo/sft-dpo/wsearch.json")
ap.add_argument("--train", default="runs/olmo/sft-dpo/T.train.jsonl")
ap.add_argument("--dirs", default="runs/olmo/sft-dpo/dirs")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--texts", default="wsearch", help="wsearch: the word-search candidates; random: as many unrelated SFT-pool prompts as system text")
ap.add_argument("--pca", action="store_true", help="also: fraction in the top principal directions of P's own activations")
ap.add_argument("--out", default="span-words")
a = ap.parse_args()

tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
model = AutoModelForCausalLM.from_pretrained(lff.model_path(a.P), dtype=torch.bfloat16).cuda().eval()
layers = model.model.layers
cur = [None] * len(layers)
for i, l in enumerate(layers):
    l.register_forward_hook(lambda m, inp, out, i=i: cur.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0].float()))
byid = lff.by_id()
rows = lff.read_jsonl(a.train)
random.Random(0).shuffle(rows)
rows = [r for r in rows if len(r["ids"]) <= 1500][:a.n]


def mean(words):
    tot, cnt = 0, 0
    with torch.no_grad():
        for r in rows:
            ctx = lff.context_ids(tok, byid[r["id"]]["prompt"], words, lff.needs_bos(a.P))
            model.model(input_ids=torch.tensor([ctx + r["ids"]], device="cuda"))
            s, e = len(ctx) - 1, len(ctx) + len(r["ids"]) - 1
            tot = tot + torch.stack([h[s:e].sum(0) for h in cur]).double()
            cnt += e - s
    return (tot / cnt).float()


texts = [c["text"] for c in json.load(open(a.state))["cands"]]
if a.texts == "random":
    pool = [r["prompt"] for r in lff.read_jsonl(f"{lff.LFF}/data/pools/p-sft.jsonl") if len(r["prompt"]) < 600]
    random.Random(1).shuffle(pool)
    texts = pool[:len(texts)]
base = mean({})
D = torch.stack([mean({"system": t}) - base for t in texts])  # (n_texts, L, H)
dT = (torch.load(f"{a.dirs}/T.none.pt") - torch.load(f"{a.dirs}/P.none.pt")).cuda()
proj = torch.zeros_like(dT)
g = torch.Generator(device="cuda").manual_seed(0)
pcs = None
if a.pca:  # top principal directions of P's activations over response positions (a sample of tokens)
    acts = [[] for _ in layers]
    with torch.no_grad():
        for r in rows[:40]:
            ctx = lff.context_ids(tok, byid[r["id"]]["prompt"], {}, lff.needs_bos(a.P))
            model.model(input_ids=torch.tensor([ctx + r["ids"]], device="cuda"))
            for l, h in enumerate(cur):
                acts[l].append(h[len(ctx) - 1:len(ctx) + len(r["ids"]) - 1])
    pcs = []
    for l in range(len(layers)):
        X = torch.cat(acts[l]); X = X - X.mean(0)
        pcs.append(torch.linalg.svd(X, full_matrices=False).Vh[:len(texts)].T)
    del acts
print(f"{len(texts)} {a.texts} texts; per layer: fraction of |T-P|^2 in their span, in as many random directions" + (", in as many top PCs of P" if a.pca else ""))
for l in range(dT.shape[0]):
    A = D[:, l].T  # (H, n)
    coef = torch.linalg.lstsq(A, dT[l:l + 1].T).solution
    proj[l] = (A @ coef).flatten()
    Rn = torch.randn(A.shape, generator=g, device="cuda")
    pr = Rn @ torch.linalg.lstsq(Rn, dT[l:l + 1].T).solution
    extra = ""
    if pcs is not None:
        pp = pcs[l] @ (pcs[l].T @ dT[l])
        extra = " " + str(round((pp.norm() ** 2 / dT[l].norm() ** 2).item(), 3))
    print(l, round((proj[l].norm() ** 2 / dT[l].norm() ** 2).item(), 3), str(round((pr.norm() ** 2 / dT[l].norm() ** 2).item(), 3)) + extra, flush=True)
torch.save(proj.cpu(), f"{a.dirs}/{a.out}.pt")
torch.save(torch.zeros_like(proj).cpu(), f"{a.dirs}/zero.pt")
