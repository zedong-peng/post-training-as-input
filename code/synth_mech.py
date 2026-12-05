"""Further runs on the stages built from one sentence, matched to code/dpo.py and code/ctxd.py (same pairs, adapter, lr, steps).
The paper uses the modes dpo (seeds 1 and 2) and sft_k4; the other modes were not used in it.
Disk-safe: saves ONLY LoRA adapters (~135 MB each) under $LFF_OUT/runs/adapters/<tag>-s<step>.
Fast & exact:
  - Length-sorted token-budget micro-batching (--micro-tokens 3072, exact attention_mask, no gradient checkpointing needed on 1B/24GB).
  - Precomputes/caches exact frozen HF reference log-probs ONCE (--ref-cache) so DPO/IPO/pos_only/dpo_fresh skip redundant reference forwards.
Modes:
  dpo       : standard DPO (arbitrary --seed, --beta, --lr)
  ipo       : Azar et al. (2024) squared-margin IPO loss (margin - 1/(2*beta))^2
  pos_only  : DPO without the rejected term, -log sigma(beta * (log P_theta(y+) - log P(y+)))
  dpo_fresh : epoch 1 uses (chosen_0, rejected_0), epoch 2 uses fresh independent (chosen_1, rejected_1)
  sft       : SFT on the chosen response (as ctxd.py --loss sft, batched)
  sft_fresh : epoch 1 uses chosen_0, epoch 2 uses fresh independent chosen_1 (zero repetition)
  sft_k4    : multi-sample SFT averaging NLL over K=4 independent P_w samples per prompt at each step
"""
import argparse, hashlib, json, math, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", default="olmo1b-sft")
ap.add_argument("--pairs", required=True)
ap.add_argument("--mode", required=True, choices=["dpo", "ipo", "pos_only", "dpo_fresh", "sft", "sft_fresh", "sft_k4"])
ap.add_argument("--tag", required=True)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--batch", type=int, default=16, help="prompts per step")
ap.add_argument("--micro-tokens", type=int, default=3072, help="padded token budget per forward pass")
ap.add_argument("--grad-ckpt", action="store_true", help="checkpoint every micro-batch (default: only those over --micro-tokens)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save-at", default="100", help="comma-separated 1-indexed steps to also save LoRA adapter")
ap.add_argument("--ref-cache", default="", help="optional json cache of frozen HF reference log-probs")
ap.add_argument("--adapter-root", default="")
a = ap.parse_args()

torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)
random.seed(a.seed)
dev = "cuda"

out_root = os.environ.get("LFF_OUT", lff.LFF)
adapter_root = a.adapter_root or os.path.join(out_root, "runs/adapters")
os.makedirs(adapter_root, exist_ok=True)
save_steps = {int(s) for s in a.save_at.split(",") if s.strip()}

tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
model = AutoModelForCausalLM.from_pretrained(lff.model_path(a.P), torch_dtype=torch.bfloat16).to(dev)
# Checkpointing is switched per micro-batch (set_ckpt): on for all with --grad-ckpt, else only for micro-batches
# above the token budget (a single long pair can be ~3k padded tokens, which OOMs a 24 GB card without it).
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
for n, p in model.named_parameters():
    if "lora_" in n:
        p.data = p.data.float()
params = [p for p in model.parameters() if p.requires_grad]
base = model.get_base_model()
layers = base.model.layers


def set_ckpt(flag):
    for layer in layers:
        layer.gradient_checkpointing = flag

byid = lff.by_id()
pairs = lff.read_jsonl(a.pairs)
bos = lff.needs_bos(a.P)
ctx_cache = {p["id"]: lff.context_ids(tok, byid[p["id"]]["prompt"], {}, bos) for p in pairs}


def seq_key(pid, resp):
    h = hashlib.sha1((pid + ":" + ",".join(map(str, resp))).encode()).hexdigest()[:16]
    return h


def batch_logp(seqs):
    """Exact summed response log-prob for each (ctx, resp) in seqs via right-padded backbone + response-only lm_head."""
    full = [c + r for c, r in seqs]
    L = max(len(z) for z in full)
    x = torch.full((len(seqs), L), pad_id, device=dev, dtype=torch.long)
    att = torch.zeros((len(seqs), L), device=dev, dtype=torch.long)
    for i, z in enumerate(full):
        x[i, :len(z)] = torch.tensor(z, device=dev, dtype=torch.long)
        att[i, :len(z)] = 1
    set_ckpt(a.grad_ckpt or len(seqs) * L > a.micro_tokens)
    h = base.model(input_ids=x, attention_mask=att).last_hidden_state
    res = []
    for i, (c, r) in enumerate(seqs):
        st, en = len(c), len(c) + len(r)
        logits = base.lm_head(h[i, st - 1:en - 1]).float()
        tgt = x[i, st:en]
        res.append(-F.cross_entropy(logits, tgt, reduction="sum"))
    return res


def pack_by_len(items, len_fn, budget):
    """Sort items by length and pack into micro-batches whose padded token count <= budget."""
    items = sorted(items, key=len_fn)
    mbs, cur = [], []
    for it in items:
        L = len_fn(it)
        if cur and (len(cur) + 1) * L > budget:
            mbs.append(cur)
            cur = []
        cur.append(it)
    if cur:
        mbs.append(cur)
    return mbs


# Precompute / load exact frozen HF reference log-probs once when needed
ref_map = {}
if a.mode in ("dpo", "ipo", "pos_only", "dpo_fresh"):
    cache_path = a.ref_cache or os.path.join(out_root, "pairs", f"ref_lp_{a.P}_{os.path.basename(a.pairs)}.json")
    if os.path.exists(cache_path):
        ref_map = json.load(open(cache_path))
    needed = []
    seen = set()
    for p in pairs:
        pid = p["id"]
        c_list = p["chosen_list"][:2] if a.mode == "dpo_fresh" else [p["chosen"]]
        r_list = p["rejected_list"][:2] if a.mode == "dpo_fresh" else ([p["rejected"]] if a.mode != "pos_only" else [])
        for resp in c_list + r_list:
            k = seq_key(pid, resp)
            if k not in ref_map and k not in seen:
                seen.add(k)
                needed.append((k, ctx_cache[pid], resp))
    if needed:
        t_ref = time.time()
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for mb in pack_by_len(needed, lambda it: len(it[1]) + len(it[2]), a.micro_tokens * 2):
                lps = batch_logp([(c, r) for _, c, r in mb])
                for (k, _, _), lp in zip(mb, lps):
                    ref_map[k] = float(lp.item())
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + ".tmp"
        json.dump(ref_map, open(tmp, "w"))
        os.replace(tmp, cache_path)
        print(f"[ref_cache] computed {len(needed)} ref logps in {time.time() - t_ref:.1f}s -> {cache_path}", flush=True)


def save_adapter(suffix, meta):
    out = os.path.join(adapter_root, f"{a.tag}-{suffix}")
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    with open(os.path.join(out, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved adapter {out}", flush=True)


model.train()
steps = int(a.epochs * len(pairs) / a.batch)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * 0.5 * (1.0 + math.cos(math.pi * s / steps))
)

order, pos, epoch_idx, t0 = [], 0, -1, time.time()
history = []
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    batch_items = []
    for _ in range(a.batch):
        if pos >= len(order):
            order = list(range(len(pairs)))
            random.shuffle(order)
            pos = 0
            epoch_idx += 1
        batch_items.append((pairs[order[pos]], epoch_idx))
        pos += 1

    metric1, metric2 = 0.0, 0.0
    if a.mode in ("dpo", "ipo", "dpo_fresh"):
        pair_objs = []
        for p, ep in batch_items:
            pid = p["id"]
            ctx = ctx_cache[pid]
            if a.mode == "dpo_fresh":
                ch = p["chosen_list"][min(ep, len(p["chosen_list"]) - 1)]
                rj = p["rejected_list"][min(ep, len(p["rejected_list"]) - 1)]
            else:
                ch, rj = p["chosen"], p["rejected"]
            rc = ref_map[seq_key(pid, ch)]
            rr = ref_map[seq_key(pid, rj)]
            pair_objs.append((ctx, ch, rj, rc, rr))
        # Each pair packs 2 sequences -> use budget // 2 per pair on max(len_c, len_r)
        for sub in pack_by_len(pair_objs, lambda it: max(len(it[0]) + len(it[1]), len(it[0]) + len(it[2])), a.micro_tokens // 2):
            all_seqs = [(c, ch) for c, ch, _, _, _ in sub] + [(c, rj) for c, _, rj, _, _ in sub]
            pol_lps = batch_logp(all_seqs)
            m = len(sub)
            losses = []
            for j, (_, _, _, rc, rr) in enumerate(sub):
                pc, pr = pol_lps[j], pol_lps[m + j]
                delta = (pc - rc) - (pr - rr)
                if a.mode == "ipo":
                    target = 1.0 / (2.0 * a.beta)
                    loss_j = (delta - target) ** 2
                    metric1 += float(delta.item() > 0) / a.batch
                    metric2 += delta.item() / a.batch
                else:
                    z = a.beta * delta
                    loss_j = -F.logsigmoid(z)
                    metric1 += float(z.item() > 0) / a.batch
                    metric2 += z.item() / a.batch
                losses.append(loss_j)
            (sum(losses) / a.batch).backward()

    elif a.mode == "pos_only":
        objs = []
        for p, _ in batch_items:
            pid = p["id"]
            ctx = ctx_cache[pid]
            ch = p["chosen"]
            objs.append((ctx, ch, ref_map[seq_key(pid, ch)]))
        for sub in pack_by_len(objs, lambda it: len(it[0]) + len(it[1]), a.micro_tokens):
            pol_lps = batch_logp([(c, ch) for c, ch, _ in sub])
            losses = []
            for pc, (_, _, rc) in zip(pol_lps, sub):
                z = a.beta * (pc - rc)
                losses.append(-F.logsigmoid(z))
                metric1 += float(z.item() > 0) / a.batch
                metric2 += z.item() / a.batch
            (sum(losses) / a.batch).backward()

    elif a.mode in ("sft", "sft_fresh"):
        if a.mode == "sft":
            seqs = [(ctx_cache[p["id"]], p["chosen"]) for p, _ in batch_items]
        else:
            seqs = [(ctx_cache[p["id"]], p["chosen_list"][min(ep, len(p["chosen_list"]) - 1)]) for p, ep in batch_items]
        for sub in pack_by_len(seqs, lambda it: len(it[0]) + len(it[1]), a.micro_tokens):
            pol_lps = batch_logp(sub)
            loss = -sum(pol_lps) / a.batch
            loss.backward()
            metric2 += loss.item()

    elif a.mode == "sft_k4":
        all_seqs = []
        for p, _ in batch_items:
            ctx = ctx_cache[p["id"]]
            k_list = p["chosen_list"]
            w = 1.0 / (len(k_list) * a.batch)
            for r in k_list:
                all_seqs.append((ctx, r, w))
        for sub in pack_by_len(all_seqs, lambda it: len(it[0]) + len(it[1]), a.micro_tokens):
            pol_lps = batch_logp([(c, r) for c, r, _ in sub])
            loss = -sum(lp * w for lp, (_, _, w) in zip(pol_lps, sub))
            loss.backward()
            metric2 += loss.item()

    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    elapsed = time.time() - t0
    if step % 25 == 0 or step == steps - 1 or (step + 1) in save_steps:
        rec = dict(step=step + 1, steps=steps, m1=round(metric1, 4), m2=round(metric2, 4), sec=round(elapsed, 1))
        history.append(rec)
        print(f"[{a.tag}] step {step+1}/{steps} m1={metric1:.3f} m2={metric2:.3f} {elapsed:.1f}s", flush=True)
    if (step + 1) in save_steps:
        save_adapter(f"s{step + 1}", dict(vars(a), step=step + 1, steps=steps, elapsed_sec=round(elapsed, 1), history=history))

save_adapter("send", dict(vars(a), step=steps, steps=steps, elapsed_sec=round(time.time() - t0, 1), history=history))
print(f"[{a.tag}] DONE in {time.time() - t0:.1f}s", flush=True)
