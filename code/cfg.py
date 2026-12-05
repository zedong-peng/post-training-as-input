"""Do words point the right way but push too hard?  Score T's samples under the token-level mixture
log P_g = log_softmax((1-g) log P + g log P_w)  (g=0: P, g=1: P with the words, g>1: classifier-free guidance).
Writes <samples>.lp/<P>+cfg-<words>__none.json: per row, {g: summed response log-prob}."""
import argparse, json, os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--words", required=True, help="comma-separated")
ap.add_argument("--eval", required=True, help="T sample files, comma-separated")
ap.add_argument("--gammas", default="0,0.25,0.5,0.75,1,1.5")
ap.add_argument("--limit", type=int, default=None, help="rows per set")
a = ap.parse_args()
G = [float(g) for g in a.gammas.split(",")]
dev = "cuda"
tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
model = AutoModelForCausalLM.from_pretrained(lff.model_path(a.P), torch_dtype=torch.bfloat16).to(dev).eval()
bos = lff.needs_bos(a.P)
byid = lff.by_id()


@torch.no_grad()
def resp_logprobs(ctx, ids):
    x = torch.tensor([ctx + ids], device=dev)
    h = model.model(input_ids=x).last_hidden_state[0, len(ctx) - 1:-1]
    return torch.cat([F.log_softmax(model.lm_head(h[c:c + 512]).float(), -1) for c in range(0, h.shape[0], 512)])


for f in a.eval.split(","):
    rows = lff.read_jsonl(f)
    keep, seen = [], {}
    for i, r in enumerate(rows):
        seen[r["set"]] = seen.get(r["set"], 0) + 1
        if a.limit is None or seen[r["set"]] <= a.limit:
            keep.append(i)
    for w in a.words.split(","):
        out = lff.lp_path(f, f"{a.P}+cfg-{w}", "none")
        if os.path.exists(out):
            continue
        words = lff.load_words(w)
        res = [None] * len(rows)
        for i in keep:
            r = rows[i]
            p = byid[r["id"]]["prompt"]
            l0 = resp_logprobs(lff.context_ids(tok, p, {}, bos), r["ids"])
            lw = resp_logprobs(lff.context_ids(tok, p, words, bos), r["ids"])
            tgt = torch.tensor(r["ids"], device=dev)[:, None]
            res[i] = {str(g): F.log_softmax((1 - g) * l0 + g * lw, -1).gather(1, tgt).sum().item() for g in G}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"))
        print("scored", len(keep), out, flush=True)
