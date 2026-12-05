"""Preference pairs with a describable rule, from P's own samples: 4 answers per prompt, chosen/rejected by the rule.
  short: chosen is the shortest finished answer, rejected the longest, if the longest is at least 1.5x as long
  plain: chosen has no markdown (no headings, list markers or bold), rejected has some
  --words w: chosen is a sample of P with the words w, rejected a sample of P without (data/pairs/w-<w>.jsonl).
    The DPO optimum on such pairs is pi = P (P_w / P)^(1/beta): P_w itself at beta 1.
usage: python code/pairs.py --P olmo1b-sft --pool p-dpo --rule short --out data/pairs/short.jsonl"""
import argparse, json, os, re
from vllm import LLM, SamplingParams
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--rules", default="short,plain")
ap.add_argument("--words", default="", help="comma-separated words for (P_w > P) pairs")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--outdir", default="data/pairs")
a = ap.parse_args()
MD = re.compile(r"(^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s))|\*\*", re.M)

llm = LLM(lff.model_path(a.P), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
tok = lff.ensure_template(llm.get_tokenizer())
rows = [r for r in lff.prompts([a.pool], "train")]
reqs, keep = [], []
for r in rows:
    ids = lff.context_ids(tok, r["prompt"], {}, lff.needs_bos(a.P))
    if len(ids) + 1024 <= 4096:
        reqs.append({"prompt_token_ids": ids}); keep.append(r)
res = llm.generate(reqs, SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=1024, seed=0))
os.makedirs(a.outdir, exist_ok=True)
for w in [x for x in a.words.split(",") if x]:
    words = lff.load_words(w)
    wreqs = [{"prompt_token_ids": lff.context_ids(tok, r["prompt"], words, lff.needs_bos(a.P))} for r in keep]
    wres = llm.generate(wreqs, SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=1024, seed=1))
    out = []
    for r, o, ow in zip(keep, res, wres):
        c = [x for x in o.outputs if x.finish_reason == "stop"]
        if not c or ow.outputs[0].finish_reason != "stop":
            continue
        out.append(dict(id=r["id"], chosen=list(ow.outputs[0].token_ids), rejected=list(c[0].token_ids)))
    lff.write_jsonl(os.path.join(a.outdir, f"w-{w}.jsonl"), out)
    print("w-" + w, len(out), "pairs of", len(keep), flush=True)
for rule in [x for x in a.rules.split(",") if x]:
    out = []
    for r, o in zip(keep, res):
        c = [x for x in o.outputs if x.finish_reason == "stop"]
        if len(c) < 2:
            continue
        if rule == "short":
            c.sort(key=lambda x: len(x.token_ids))
            ch, rj = c[0], c[-1]
            if len(rj.token_ids) < 1.5 * len(ch.token_ids):
                continue
        else:
            yes = [x for x in c if not MD.search(x.text)]
            no = [x for x in c if MD.search(x.text)]
            if not yes or not no:
                continue
            ch, rj = yes[0], no[0]
        out.append(dict(id=r["id"], chosen=list(ch.token_ids), rejected=list(rj.token_ids)))
    lff.write_jsonl(os.path.join(a.outdir, f"{rule}.jsonl"), out)
    print(rule, len(out), "pairs of", len(keep), flush=True)
