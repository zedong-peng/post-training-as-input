"""Context distillation of P_w into P with a LoRA, matched to dpo.py (same pairs file, adapter, lr, schedule, steps):
on the chosen side of the (P_w > P) pairs, i.e. P_w's own samples, the student P_theta without the words matches the
teacher P with the words token by token (full-vocabulary KL(P_w || P_theta)). The optimum is P_w itself, as for DPO at
beta 1; only the objective differs. --loss sft instead trains on the sampled tokens alone (NLL of the chosen response),
which is DPO's expected gradient at the start without the vocabulary-wide target. Saves merged models under models/ like dpo.py.
usage: python code/ctxd.py --P olmo1b-sft --words short-sentence --out OLMo-2-0425-1B-SFT-ctxd-short-sentence"""
import argparse, copy, math, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--words", required=True)
ap.add_argument("--pairs", default="", help="default data/pairs/w-<words>.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--batch", type=int, default=16, help="samples per step")
ap.add_argument("--save-at", default="", help="comma-separated steps: also save merged models <out>-s<step>")
ap.add_argument("--loss", default="kl", choices=["kl", "sft"])
ap.add_argument("--dev", default="cuda")
a = ap.parse_args()
torch.manual_seed(0); random.seed(0)
dev = a.dev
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
words = lff.load_words(a.words)
samples = lff.read_jsonl(a.pairs or os.path.join(lff.LFF, "data", "pairs", f"w-{a.words}.jsonl"))


def logprobs(ctx, resp):
    """Next-token log-distributions at the response positions, (len(resp), V) in float."""
    x = torch.tensor([ctx + resp], device=dev)
    return F.log_softmax(model(input_ids=x, logits_to_keep=len(resp) + 1).logits[0, :-1].float(), -1)


steps = int(a.epochs * len(samples) / a.batch)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
order, pos, t0 = [], 0, time.time()
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for _ in range(a.batch):
        if pos >= len(order):
            order = list(range(len(samples))); random.shuffle(order); pos = 0
        s = samples[order[pos]]; pos += 1
        prompt = byid[s["id"]]["prompt"]
        student = logprobs(lff.context_ids(tok, prompt, {}, lff.needs_bos(a.P)), s["chosen"])
        if a.loss == "kl":
            with torch.no_grad(), model.disable_adapter():
                teacher = logprobs(lff.context_ids(tok, prompt, words, lff.needs_bos(a.P)), s["chosen"])
            loss = (teacher.exp() * (teacher - student)).sum()  # summed over the response, as dpo.py sums log-probs
        else:
            loss = -student.gather(1, torch.tensor(s["chosen"], device=dev)[:, None]).sum()
        (loss / a.batch).backward()
        loss_sum += loss.item() / a.batch
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    if step % 10 == 0 or step == steps - 1:
        print(f"step {step}/{steps} {a.loss}/resp {loss_sum:.2f} {time.time() - t0:.0f}s", flush=True)
    if str(step + 1) in a.save_at.split(","):
        m = copy.deepcopy(model).merge_and_unload()
        out = os.path.join(lff.LFF, "models", f"{a.out}-s{step + 1}")
        m.to(torch.bfloat16).save_pretrained(out); tok.save_pretrained(out)
        print(f"saved {out} ({a.loss}/resp {loss_sum:.2f})", flush=True)
        del m
model = model.merge_and_unload()
out = os.path.join(lff.LFF, "models", a.out)
model.to(torch.bfloat16).save_pretrained(out)
tok.save_pretrained(out)
print("saved", out)
