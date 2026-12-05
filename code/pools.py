"""Prompt pools from each stage's own training data: 3000 train + 300 hold, single-turn, fixed sample."""
import glob, hashlib, json, os
import pandas as pd
import lff

N_TRAIN, N_HOLD, MAX_CHARS = 3000, 300, 6000


def parquet(d):
    fs = sorted(f for f in glob.glob(os.path.join(lff.LFF, "data", d, "**/*.parquet"), recursive=True) if ".cache" not in f)
    return pd.concat([pd.read_parquet(f) for f in fs])


def first_user(msgs, single_turn=True):
    msgs = list(msgs)
    if single_turn and sum(m["role"] == "user" for m in msgs) != 1:
        return None
    u = [m["content"] for m in msgs if m["role"] == "user"]
    return u[0] if u and 0 < len(u[0]) <= MAX_CHARS else None


def build(name, rows):
    """rows: (source id, prompt). Dedup by prompt, order by hash, cut train/hold."""
    seen, out = set(), []
    for sid, p in rows:
        if p is None or p in seen:
            continue
        seen.add(p)
        out.append(dict(id=f"{name}-{hashlib.sha1(p.encode()).hexdigest()[:12]}", set=name, src=str(sid), prompt=p))
    out.sort(key=lambda r: r["id"])
    out = out[:N_TRAIN + N_HOLD]
    for i, r in enumerate(out):
        r["split"] = "train" if i < N_TRAIN else "hold"
    os.makedirs(os.path.join(lff.LFF, "data/pools"), exist_ok=True)
    lff.write_jsonl(os.path.join(lff.LFF, "data/pools", name + ".jsonl"), out)
    print(name, len(seen), "->", len(out))


df = parquet("tulu-3-sft-olmo-2-mixture-0225")
build("p-sft", ((r["source"], first_user(r["messages"])) for r in df.to_dict("records")
                if len(r["messages"]) == 2))
for name, d in [("p-dpo", "olmo-2-0425-1b-preference-mix"), ("p-dpo8b", "llama-3.1-tulu-3-8b-preference-mixture")]:
    df = parquet(d)
    build(name, ((r.get("source", ""), first_user(r["chosen"])) for r in df.to_dict("records")))
for name, d in [("p-rlvr1", "RLVR-GSM-MATH-IF-Mixed-Constraints"), ("p-rlvrmath", "RLVR-MATH")]:
    df = parquet(d)
    build(name, ((r["dataset"], first_user(r["messages"], single_turn=False)) for r in df.to_dict("records")))
