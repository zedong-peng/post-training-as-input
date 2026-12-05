"""(1) Share of T's samples that reach the 1,024-token cap, per stage and prompt set. (2) With --emb: norms of the fitted 16-vector
soft prompt on OLMo-2-1B and its distance to the nearest vocabulary embedding, against the spacing of the vocabulary itself. CPU.
usage: python code/embstats.py [--emb]"""
import json, os, sys, numpy as np, torch
L = os.environ["LFF"]
rd = lambda f: [json.loads(l) for l in open(f)]
for name, d in [("1B SFT->DPO", "runs/olmo/sft-dpo"), ("8B SFT->DPO", "runs/tulu/sft-dpo"), ("32B SFT->DPO", "runs/olmo32b/sft-dpo"),
                ("1B DPO->RLVR1", "runs/olmo/dpo-rlvr1")]:
    out = []
    for f in ["T.train.jsonl", "T.hold.jsonl", "T.test.jsonl"]:
        p = os.path.join(L, d, f)
        if not os.path.exists(p): continue
        r = rd(p)
        by = {}
        for x in r: by.setdefault(x["set"], []).append(x["finish"] != "stop")
        out.append(f + " " + " ".join("%s %d/%d=%.1f%%" % (s, sum(v), len(v), 100 * np.mean(v)) for s, v in sorted(by.items())))
    print(name, "|", " | ".join(out))
if "--emb" in sys.argv:
    sd = torch.load(os.path.join(L, "models/OLMo-2-0425-1B-SFT/pytorch_model.bin"), map_location="cpu")
    E = next(v for k, v in sd.items() if "embed_tokens" in k).float()
    print("embedding", tuple(E.shape), "vocab norm median %.2f" % E.norm(dim=1).median())
    S = torch.load(os.path.join(L, "runs/fits/olmo1b-sft+soft16-lr3e-2/soft.pt"), map_location="cpu").float()
    print("soft16-lr3e-2 norms min %.2f max %.2f" % (S.norm(dim=1).min(), S.norm(dim=1).max()))
    d = torch.cdist(S, E).min(1).values
    print("soft16 distance to nearest token: min %.2f max %.2f" % (d.min(), d.max()))
    g = torch.Generator().manual_seed(0); idx = torch.randperm(E.shape[0], generator=g)[:5000]
    D = torch.cdist(E[idx], E); D[torch.arange(len(idx)), idx] = float("inf")
    print("median nearest-neighbour distance of 5,000 random vocabulary tokens: %.2f" % D.min(1).values.median())
