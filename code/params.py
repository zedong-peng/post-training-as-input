"""Parameter counts of the fitted inputs, from the saved tensors (CPU).  usage: python code/params.py"""
import glob, os, torch
for d in ["olmo1b-sft+soft1", "olmo1b-sft+soft16-lr3e-2", "olmo1b-sft+soft64", "olmo1b-sft+bias", "olmo1b-sft+lora1", "olmo1b-sft+lora64",
          "olmo1b-sft+hard16", "olmo1b-sft+hard64", "tulu-sft+soft16", "tulu-sft+bias", "tulu-sft+lora64", "olmo32b-sft+soft16", "olmo32b-sft+bias", "olmo32b-sft+lora16", "olmo1b-dpo+rl.soft16", "olmo1b-dpo+rl.bias"]:
    p = f"runs/fits/{d}"
    fs = sorted(glob.glob(p + "/*"))
    tot, shapes = 0, []
    for f in fs:
        if f.endswith(".pt"):
            t = torch.load(f, map_location="cpu")
            if isinstance(t, dict):
                for k, v in t.items():
                    if hasattr(v, "numel"): tot += v.numel()
                shapes.append((os.path.basename(f), len(t), "tensors"))
            else:
                tot += t.numel(); shapes.append((os.path.basename(f), tuple(t.shape)))
        elif f.endswith(".safetensors"):
            from safetensors.torch import load_file
            t = load_file(f); tot += sum(v.numel() for v in t.values()); shapes.append((os.path.basename(f), len(t), "tensors"))
        else:
            shapes.append((os.path.basename(f),))
    print(f"{d:28s} params {tot:>12,d}  {shapes}")

# LoRA adapters, the decoded PEZ tokens, and the length of each demonstration turn
import json
from safetensors import safe_open
for d in ["olmo1b-sft+lora1", "olmo1b-sft+lora64", "tulu-sft+lora64", "olmo1b-dpo+rl.lora64"]:
    fs = glob.glob(f"runs/fits/{d}/lora/*.safetensors")
    tot = 0
    for f in fs:
        with safe_open(f, "pt") as g:
            for k in g.keys(): tot += g.get_slice(k).get_shape()[0] * g.get_slice(k).get_shape()[1]
    cfg = json.load(open(glob.glob(f"runs/fits/{d}/lora/adapter_config.json")[0]))
    print(f"{d:24s} LoRA params {tot:,d}  r={cfg.get('r')} alpha={cfg.get('lora_alpha')} targets={sorted(cfg.get('target_modules'))}")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/OLMo-2-0425-1B-SFT")
for k in (16, 64):
    h = json.load(open(f"runs/fits/olmo1b-sft+hard{k}/hard.json"))
    ids = h["ids"] if isinstance(h, dict) and "ids" in h else h
    print(f"hard{k}", type(h).__name__, (list(h.keys()) if isinstance(h, dict) else ""), repr(tok.decode(ids if isinstance(ids, list) else ids)))
# demos: prompt+response tokens per demo turn
import lff
for w in ["sftdpo-demo1", "sftdpo-demo2", "sftdpo-demo4", "sftdpo-demo8", "sftdpo-pdemo8"]:
    dm = lff.load_words(w)["demos"]
    print(w, "turns", len(dm), "prompt+response tokens", [len(tok(u + a, add_special_tokens=False).input_ids) for u, a in dm])
