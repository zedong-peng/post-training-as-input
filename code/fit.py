"""Fit one rung of the ladder on P so that P_c matches T's samples: a soft prompt (k free vectors as the
system message), a per-layer activation bias, or a LoRA.  Then score held-out T samples under P_c.
Scores go where score.py would put them, under the model name '<P>+<tag>' and words 'none'."""
import argparse, json, math, os, random, time
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--train", required=True, help="T sample files, comma-separated")
ap.add_argument("--eval", required=True, help="held-out T sample files, comma-separated")
ap.add_argument("--kind", required=True, choices=["none", "soft", "hard", "bias", "dir", "lora"])
ap.add_argument("--k", type=int, default=16, help="soft prompt length")
ap.add_argument("--init", default="generic", help="words whose system text initialises the soft prompt")
ap.add_argument("--rank", type=int, default=1)
ap.add_argument("--dir", help="dir: A.pt,B.pt from dirs.py; the bias is a learned scale per layer times A-B (as increments per layer)")
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--tokens", type=int, default=16384, help="tokens per optimiser step")
ap.add_argument("--micro", type=int, default=int(os.environ.get("LFF_MICRO", 4096)), help="tokens per forward pass (8B: 1536)")
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-root", default=os.environ.get("LFF_OUT", ""), help="write fits & lp outputs here instead of $LFF")
ap.add_argument("--load", default="", help="a fitted input's directory (runs/fits/<P>+<tag>): load it and only score --eval")
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
dev = "cuda"
name = f"{a.P}+{a.tag}"
OUT_ROOT = a.out_root or lff.LFF
outdir = os.path.join(OUT_ROOT, "runs/fits", name)
os.makedirs(outdir, exist_ok=True)

tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
model = lff.load_causal(a.P, dev)
if getattr(model, "hf_device_map", None) and len(set(model.hf_device_map.values())) > 1:
    print("split over cards:", {d: sum(v == d for v in model.hf_device_map.values()) for d in sorted(set(model.hf_device_map.values()))}, flush=True)
model.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
emb = model.get_input_embeddings()
bos = lff.needs_bos(a.P)
byid = lff.by_id()


def ctx_soft(prompt):
    """Context ids with the system text replaced by k slots; returns ids and the slot start."""
    m1, m2 = "§" * 3, "¤" * 5
    i1 = lff.context_ids(tok, prompt, {"system": m1}, bos)
    i2 = lff.context_ids(tok, prompt, {"system": m2}, bos)
    s = 0
    while i1[s] == i2[s]:
        s += 1
    e = 0
    while i1[-1 - e] == i2[-1 - e]:
        e += 1
    return i1[:s] + [tok.eos_token_id] * a.k + i1[len(i1) - e:], s


def example(r):
    p = byid[r["id"]]["prompt"]
    if a.kind in ("soft", "hard"):
        ctx, s = ctx_soft(p)
    else:
        ctx, s = lff.context_ids(tok, p, {}, bos), None
    return dict(ids=ctx + r["ids"], n_ctx=len(ctx), slot=s)


params = []
if a.kind in ("soft", "hard"):
    if a.init == "random":
        t = torch.randint(0, emb.weight.shape[0], (a.k,), device=dev)
    else:
        text = lff.load_words(a.init).get("system", "You are a helpful assistant.")
        t = tok(text, add_special_tokens=False)["input_ids"]
        t = torch.tensor((t * (a.k // len(t) + 1))[:a.k], device=dev)
    soft = torch.nn.Parameter(emb.weight[t].detach().float().clone())
    params = [soft]
    lr = a.lr or 3e-2  # 3e-3 underfits (notes 10-19)
elif a.kind == "bias":
    layers = model.model.layers
    bias = torch.nn.Parameter(torch.zeros(len(layers), model.config.hidden_size, device=dev))
    params = [bias]

    def hook(i):
        def f(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] + bias[i].to(out[0].dtype),) + tuple(out[1:])
            return out + bias[i].to(out.dtype)
        return f
    for i, l in enumerate(layers):
        l.register_forward_hook(hook(i))
    lr = a.lr or 1e-3
elif a.kind == "dir":
    A, B = (torch.load(p).to(dev) for p in a.dir.split(","))
    d = A - B  # wanted shift of the residual stream after each layer
    u = torch.cat([d[:1], d[1:] - d[:-1]])  # added per layer, the shifts accumulate down the residual stream
    scale = torch.nn.Parameter(torch.ones(len(u), 1, device=dev))
    params = [scale]

    def hook(i):
        def f(mod, inp, out):
            v = (scale[i] * u[i])
            if isinstance(out, tuple):
                return (out[0] + v.to(out[0].dtype),) + tuple(out[1:])
            return out + v.to(out.dtype)
        return f
    for i, l in enumerate(model.model.layers):
        l.register_forward_hook(hook(i))
    lr = a.lr or 3e-2
elif a.kind == "lora":
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=a.rank, lora_alpha=32, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    lr = a.lr or (5e-4 if a.rank == 1 else 2e-4)
else:
    lr = 0.0  # no input: HF scores of P itself, to check against the vLLM scores
base = model.get_base_model() if a.kind == "lora" else model
if a.load:
    with torch.no_grad():
        if a.kind == "soft":
            soft.copy_(torch.load(os.path.join(a.load, "soft.pt")).to(dev))
        elif a.kind == "bias":
            bias.copy_(torch.load(os.path.join(a.load, "bias.pt")).to(dev))
        elif a.kind == "lora":
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            res = set_peft_model_state_dict(model, load_file(os.path.join(a.load, "lora", "adapter_model.safetensors")))
            assert not res.unexpected_keys, res.unexpected_keys
        else:
            raise SystemExit("--load supports soft, bias and lora")
    a.epochs = 0


E32 = None


def nearest():
    """Vocabulary ids closest (L2) to the free vectors."""
    global E32
    if E32 is None:
        E32 = emb.weight.detach().float()
    with torch.no_grad():
        return torch.cdist(soft.detach(), E32).argmin(1)


def chunk_lp(h, t):
    logits = base.lm_head(h).float()
    return -F.cross_entropy(logits, t.to(logits.device), reduction="none")  # a split model ends on another card


def batch_logps(exs):
    """Sum of response log-probs per example, for a list of examples packed as one padded batch."""
    L = max(len(e["ids"]) for e in exs)
    ids = torch.full((len(exs), L), tok.eos_token_id, device=dev)
    att = torch.zeros((len(exs), L), device=dev, dtype=torch.long)
    for j, e in enumerate(exs):
        ids[j, :len(e["ids"])] = torch.tensor(e["ids"], device=dev)
        att[j, :len(e["ids"])] = 1
    x = emb(ids)
    if a.kind in ("soft", "hard"):
        v = soft
        if a.kind == "hard":
            idx = nearest()
            v = soft + (E32[idx] - soft).detach()
        x = x.clone()
        for j, e in enumerate(exs):
            x[j, e["slot"]:e["slot"] + a.k] = v.to(x.dtype)
    h = base.model(inputs_embeds=x, attention_mask=att).last_hidden_state
    out = []
    for j, e in enumerate(exs):
        n = len(e["ids"])
        hs = h[j, e["n_ctx"] - 1:n - 1]
        tgt = ids[j, e["n_ctx"]:n]
        lp = []
        for c in range(0, hs.shape[0], 1024):
            # recomputed in backward: keeping fp32 logits of a long answer does not fit an 8B model on 24 GB
            lp.append(torch.utils.checkpoint.checkpoint(chunk_lp, hs[c:c + 1024], tgt[c:c + 1024], use_reentrant=False)
                      if torch.is_grad_enabled() else chunk_lp(hs[c:c + 1024], tgt[c:c + 1024]))
        out.append(torch.cat(lp))
    return out


def micro_batches(exs):
    exs = sorted(exs, key=lambda e: len(e["ids"]))
    mb, cur = [], []
    for e in exs:
        if cur and (len(cur) + 1) * len(e["ids"]) > a.micro:
            mb.append(cur); cur = []
        cur.append(e)
    if cur:
        mb.append(cur)
    return mb


train = [example(r) for f in a.train.split(",") for r in lff.read_jsonl(f)]
train = [e for e in train if len(e["ids"]) <= 4096]
ntok = sum(len(e["ids"]) - e["n_ctx"] for e in train)
steps = 0 if a.kind == "none" or a.epochs == 0 else max(1, int(a.epochs * sum(len(e["ids"]) for e in train) / a.tokens))
opt = torch.optim.AdamW(params or [torch.nn.Parameter(torch.zeros(1))], lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / max(1, steps))))
print(f"{name}: {len(train)} train examples, {ntok} response tokens, {steps} steps, lr {lr}", flush=True)
model.train()  # gradient checkpointing only runs in train mode; dropout is 0 in these models
log = []
order, pos, t0 = [], 0, time.time()
for step in range(steps):
    group, tot = [], 0
    while tot < a.tokens:
        if pos >= len(order):
            order = list(range(len(train))); random.shuffle(order); pos = 0
        e = train[order[pos]]; pos += 1
        group.append(e); tot += len(e["ids"])
    nresp = sum(len(e["ids"]) - e["n_ctx"] for e in group)
    opt.zero_grad(set_to_none=True)
    tot_lp = 0.0
    for mb in micro_batches(group):
        lps = batch_logps(mb)
        loss = -sum(lp.sum() for lp in lps) / nresp
        loss.backward()
        tot_lp += -loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    log.append(dict(step=step, nll_per_tok=-tot_lp, nll_per_resp=-tot_lp * nresp / len(group)))
    if step % 10 == 0 or step == steps - 1:
        print(f"step {step}/{steps} nll/tok {-tot_lp:.4f} nll/resp {-tot_lp * nresp / len(group):.2f} {time.time() - t0:.0f}s", flush=True)

if a.load:
    pass  # nothing fitted here
elif a.kind == "soft":
    torch.save(soft.detach().cpu(), os.path.join(outdir, "soft.pt"))
elif a.kind == "hard":
    ids = nearest().tolist()
    json.dump({"ids": ids, "text": tok.decode(ids)}, open(os.path.join(outdir, "hard.json"), "w"))
    print("hard prompt:", repr(tok.decode(ids)), flush=True)
elif a.kind == "bias":
    torch.save(bias.detach().cpu(), os.path.join(outdir, "bias.pt"))
elif a.kind == "dir":
    torch.save((scale * u).detach().cpu(), os.path.join(outdir, "bias.pt"))
    print("scales", [round(v, 2) for v in scale.detach().flatten().tolist()], flush=True)
elif a.kind == "lora":
    model.save_pretrained(os.path.join(outdir, "lora"))
json.dump(dict(vars(a), lr=lr, steps=steps, log=log), open(os.path.join(outdir, "fit.json"), "w"))

model.eval()
with torch.no_grad():
    for f in a.eval.split(","):
        rows = lff.read_jsonl(f)
        exs = [example(r) for r in rows]
        res = [None] * len(exs)
        idx = sorted(range(len(exs)), key=lambda i: len(exs[i]["ids"]))
        cur = []
        for i in idx + [None]:
            if i is not None and (not cur or (len(cur) + 1) * len(exs[i]["ids"]) <= a.micro * 2):
                cur.append(i); continue
            for j, lp in zip(cur, batch_logps([exs[c] for c in cur])):
                res[j] = [round(v, 4) for v in lp.tolist()]
            cur = [i] if i is not None else []
        if a.out_root and not os.path.abspath(f).startswith(os.path.abspath(a.out_root) + os.sep):
            out = os.path.join(outdir, os.path.basename(f) + f".{name}__none.json")  # samples on the read-only tree
        else:
            out = lff.lp_path(f, name, "none")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"))
        print("scored", len(rows), out, flush=True)
