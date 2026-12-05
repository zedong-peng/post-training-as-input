"""DPO on P with a LoRA (reference = P, the adapter switched off), then merge and save as a new model under models/.
usage: python code/dpo.py --P olmo1b-sft --pairs data/pairs/short.jsonl --out OLMo-2-0425-1B-SFT-dpo-short"""
import argparse, copy, math, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--batch", type=int, default=16, help="pairs per step")
ap.add_argument("--save-at", default="", help="comma-separated steps: also save merged models <out>-s<step>")
a = ap.parse_args()
torch.manual_seed(0); random.seed(0)
dev = "cuda"
tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
model = AutoModelForCausalLM.from_pretrained(lff.model_path(a.P), dtype=torch.bfloat16).to(dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for n, p in model.named_parameters():
    if "lora_" in n:
        p.data = p.data.float()
params = [p for p in model.parameters() if p.requires_grad]
model.train()  # gradient checkpointing only runs in train mode; dropout is 0
byid = lff.by_id()
pairs = lff.read_jsonl(a.pairs)


def logp(ctx, resp):
    x = torch.tensor([ctx + resp], device=dev)
    logits = model(input_ids=x, logits_to_keep=len(resp) + 1).logits[0, :-1].float()  # response positions only
    return -F.cross_entropy(logits, x[0, len(ctx):], reduction="sum")


steps = int(a.epochs * len(pairs) / a.batch)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
order, pos, t0 = [], 0, time.time()
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    acc, margin = 0.0, 0.0
    for _ in range(a.batch):
        if pos >= len(order):
            order = list(range(len(pairs))); random.shuffle(order); pos = 0
        p = pairs[order[pos]]; pos += 1
        ctx = lff.context_ids(tok, byid[p["id"]]["prompt"], {}, lff.needs_bos(a.P))
        with torch.no_grad(), model.disable_adapter():
            rc, rr = logp(ctx, p["chosen"]), logp(ctx, p["rejected"])
        pc, pr = logp(ctx, p["chosen"]), logp(ctx, p["rejected"])
        z = a.beta * ((pc - rc) - (pr - rr))
        (-F.logsigmoid(z) / a.batch).backward()
        acc += float(z > 0) / a.batch; margin += z.item() / a.batch
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    if step % 10 == 0 or step == steps - 1:
        print(f"step {step}/{steps} acc {acc:.2f} margin {margin:.2f} {time.time() - t0:.0f}s", flush=True)
    if str(step + 1) in a.save_at.split(","):
        m = copy.deepcopy(model).merge_and_unload()
        out = os.path.join(lff.LFF, "models", f"{a.out}-s{step + 1}")
        m.to(torch.bfloat16).save_pretrained(out); tok.save_pretrained(out)
        print(f"saved {out} (margin {margin:.2f})", flush=True)
        del m
model = model.merge_and_unload()
out = os.path.join(lff.LFF, "models", a.out)
model.to(torch.bfloat16).save_pretrained(out)
tok.save_pretrained(out)
print("saved", out)
