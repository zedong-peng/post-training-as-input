"""Shared pieces: models, prompt sets, chat contexts, words."""
import hashlib, json, os, glob

LFF = os.environ["LFF"]
MODELS = {
    "tulu-sft": "Llama-3.1-Tulu-3-8B-SFT",
    "tulu-dpo": "Llama-3.1-Tulu-3-8B-DPO",
    "tulu-final": "Llama-3.1-Tulu-3-8B",
    "olmo1b-sft": "OLMo-2-0425-1B-SFT",
    "olmo1b-dpo": "OLMo-2-0425-1B-DPO",
    "olmo1b-final": "OLMo-2-0425-1B-Instruct",
    "olmo1b-base": "OLMo-2-0425-1B",
    "olmo1b-rlvr1": "OLMo-2-0425-1B-RLVR1-main",
    **{f"olmo1b-rlvr1-s{s}": f"OLMo-2-0425-1B-RLVR1-step_{s}" for s in (200, 600, 1400, 2600)},
    "olmo32b-sft": "OLMo-2-0325-32B-SFT",
    "olmo32b-dpo": "OLMo-2-0325-32B-DPO",
}
NF4 = {"olmo32b-sft", "olmo32b-dpo"}  # too big for one 24 GB card in bf16: 4-bit weights in vLLM and HF alike
RM = "Skywork-Reward-V2-Llama-3.1-8B"
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def model_path(name):
    if os.path.isabs(name):
        return name
    out_root = os.environ.get("LFF_OUT", "")
    for cand in ([os.path.join(out_root, "tmp_models", name), os.path.join(out_root, "models", MODELS.get(name, name))]
                 if out_root else []):
        if os.path.exists(cand):
            return cand
    return os.path.join(LFF, "models", MODELS.get(name, name))


def vllm_kw(name, util, tokens=None):
    """vLLM arguments.  NF4 models are quantised on load (bitsandbytes); their weights leave ~4 GB of a 24 GB card,
    so few sequences at a time and small prefill chunks.  Outside vLLM's budget stay the bf16 copy bitsandbytes makes of
    each weight as it runs (up to 0.6 GB) and, when scoring, the fp32 prompt logits; eager mode keeps no graph pools."""
    if name in NF4:
        nf4 = dict(quantization="bitsandbytes", enforce_eager=True, max_num_seqs=16)
        if tokens:  # scoring
            return dict(nf4, gpu_memory_utilization=0.86, max_num_batched_tokens=1024)
        return dict(nf4, gpu_memory_utilization=0.90, max_num_batched_tokens=2048)
    return dict(gpu_memory_utilization=util, **({"max_num_batched_tokens": tokens} if tokens else {}))


def load_causal(name, dev):
    """HF causal LM on dev: bf16, or for NF4 models 4-bit NF4 with double quantisation (what vLLM's
    bitsandbytes loader does) and bf16 compute."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if name not in NF4:
        return AutoModelForCausalLM.from_pretrained(model_path(name), torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)  # torch_dtype: accepted by transformers 4.52 and 4.57 alike
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    # LFF_SPLIT="11GiB,11GiB": spread the layers over the visible cards, at most that much of the weights on each
    # (a LoRA on the 32B model does not fit beside its weights on one 24 GB card)
    split = os.environ.get("LFF_SPLIT")
    where = dict(device_map="auto", max_memory=dict(enumerate(split.split(",")))) if split else dict(device_map={"": dev})
    return AutoModelForCausalLM.from_pretrained(model_path(name), quantization_config=q, torch_dtype=torch.bfloat16, **where)


def split_of(key):
    """Fixed dev/test split by hash: about 1 in 4 prompts is dev."""
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16)
    return "dev" if h % 4 == 0 else "test"


def _alpaca():
    path = glob.glob(os.path.join(LFF, "data/alpaca_eval/**/alpaca_eval.json"), recursive=True)[0]
    rows = json.load(open(path))
    return [dict(id=f"alpaca-{i}", set="alpaca", prompt=r["instruction"]) for i, r in enumerate(rows)]


def _py(v):
    """numpy scalars from parquet -> plain Python (IFEval checkers compare with ints and strs)."""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if hasattr(v, "tolist"):
        v = v.tolist()
    return v


def _ifeval():
    cached = os.path.join(LFF, "data/pools/_ifeval.jsonl")
    if os.path.exists(cached):
        return read_jsonl(cached)
    import pandas as pd
    path = glob.glob(os.path.join(LFF, "data/IFEval/**/*.parquet"), recursive=True)
    path = path[0] if path else glob.glob(os.path.join(LFF, "data/IFEval/**/*.jsonl"), recursive=True)[0]
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_json(path, lines=True)
    out = []
    for r in df.to_dict("records"):
        kw = r["kwargs"]
        kw = [{k: _py(v) for k, v in (d or {}).items() if v is not None and v == v and v != ""} for d in kw]
        out.append(dict(id=f"ifeval-{r['key']}", set="ifeval", prompt=r["prompt"],
                        instruction_id_list=list(r["instruction_id_list"]), kwargs=kw))
    return out


def _gsm8k():
    cached = os.path.join(LFF, "data/pools/_gsm8k.jsonl")
    if os.path.exists(cached):
        return read_jsonl(cached)
    import pandas as pd
    path = glob.glob(os.path.join(LFF, "data/gsm8k/**/test-*.parquet"), recursive=True)[0]
    df = pd.read_parquet(path)
    return [dict(id=f"gsm8k-{i}", set="gsm8k", prompt=r["question"] + MATH_SUFFIX,
                 answer=r["answer"].split("####")[-1].strip().replace(",", ""))
            for i, r in enumerate(df.to_dict("records"))]


def _math500():
    path = glob.glob(os.path.join(LFF, "data/MATH-500/**/test.jsonl"), recursive=True)[0]
    rows = [json.loads(l) for l in open(path)]
    return [dict(id=f"math-{r['unique_id']}", set="math", prompt=r["problem"] + MATH_SUFFIX,
                 answer=r["answer"]) for r in rows]


def _pool(name):
    """Training-prompt pools built by pools.py; each row carries its own split (train / hold)."""
    return lambda: read_jsonl(os.path.join(LFF, "data/pools", name + ".jsonl"))


LOADERS = {"alpaca": _alpaca, "ifeval": _ifeval, "gsm8k": _gsm8k, "math": _math500,
           **{p: _pool(p) for p in ("p-sft", "p-dpo", "p-dpo8b", "p-rlvr1", "p-rlvrmath")}}
# test prompts per set (taken in a fixed order after the split), samples per prompt
SIZES = {"alpaca": (300, 4), "ifeval": (300, 2), "gsm8k": (300, 2), "math": (200, 2)}


def prompts(sets, split, limit=None):
    out = []
    for s in sets:
        if s.startswith("p-"):
            out += [r for r in LOADERS[s]() if r["split"] == split][:limit]
            continue
        rows = [r for r in LOADERS[s]() if split == "all" or split_of(r["id"]) == split]  # all: the whole benchmark
        rows.sort(key=lambda r: hashlib.sha1(("order" + r["id"]).encode()).hexdigest())
        n = limit if limit is not None else (SIZES[s][0] if split == "test" else len(rows))
        out += rows[:n]
    return out


def by_id():
    """Every prompt row of every set, keyed by id."""
    out = {}
    for s, f in LOADERS.items():
        if s.startswith("p-") and not os.path.exists(os.path.join(LFF, "data/pools", s + ".jsonl")):
            continue
        out.update((r["id"], r) for r in f())
    return out


def load_words(name):
    """A words condition: none, or words/<name>.json with {"system": str}, {"user_suffix": str} and/or {"demos": [[user, assistant], ...]}."""
    if name in (None, "", "none"):
        return {}
    for root in (os.environ.get("LFF_OUT", ""), LFF):  # words written after the first runs live under the output root
        f = os.path.join(root, "words", name + ".json")
        if root and os.path.exists(f):
            return json.load(open(f))
    raise FileNotFoundError(f"words/{name}.json")


def needs_bos(model):
    """Tulu 3's chat template has no BOS; its training added one (checked by likelihood, see notes)."""
    if "LFF_BOS" in os.environ:
        return os.environ["LFF_BOS"] == "1"
    return model.startswith("tulu")


def ensure_template(tok):
    """Base models have no chat template; they get their SFT's (same tokenizer), so P and T see the same text."""
    if not tok.chat_template:
        from transformers import AutoTokenizer
        tok.chat_template = AutoTokenizer.from_pretrained(model_path("olmo1b-sft")).chat_template
    return tok


def context_ids(tok, prompt, words, bos=False):
    msgs = []
    if words.get("system"):
        msgs.append({"role": "system", "content": words["system"]})
    for u, a in words.get("demos", []):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    if words.get("user_suffix"):
        prompt = prompt + "\n\n" + words["user_suffix"]
    msgs.append({"role": "user", "content": prompt})
    ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))
    if bos and ids[0] != tok.bos_token_id:
        ids = [tok.bos_token_id] + ids
    return ids


def read_jsonl(path):
    return [json.loads(l) for l in open(path)]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def lp_path(samples, model, words):
    return os.path.join(samples + ".lp", f"{model}__{words}.json")


def load_lp(samples, model, words):
    return json.load(open(lp_path(samples, model, words)))
