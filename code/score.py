"""Per-token log-probabilities of sampled responses under (model, words).
Writes <samples>.lp/<model>__<words>.json: one list of floats per sample row, in file order."""
import argparse, json, os
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--spec", required=True, action="append",
                help="WORDS=FILE[,FILE...]; repeatable: score these sample files under (model, WORDS)")
a = ap.parse_args()

llm = LLM(lff.model_path(a.model), dtype="bfloat16", max_model_len=4096, enable_prefix_caching=False,
          **lff.vllm_kw(a.model, 0.80, tokens=4096))  # prompt logprobs need room for fp32 logits
tok = lff.ensure_template(llm.get_tokenizer())
byid = lff.by_id()
sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
for spec in a.spec:
    wname, files = spec.split("=", 1)
    words = lff.load_words(wname)
    for path in files.split(","):
        out = lff.lp_path(path, a.model, wname)
        if os.path.exists(out):
            continue
        rows = lff.read_jsonl(path)
        reqs, starts, keep = [], [], []
        for j, r in enumerate(rows):
            ctx = lff.context_ids(tok, byid[r["id"]]["prompt"], words, lff.needs_bos(a.model))
            if len(ctx) + len(r["ids"]) >= 4096:  # long demos: rows that do not fit are left out (null)
                continue
            reqs.append(TokensPrompt(prompt_token_ids=ctx + r["ids"]))
            starts.append(len(ctx)); keep.append(j)
        res = llm.generate(reqs, sp)
        lps = [None] * len(rows)
        for j, st, o in zip(keep, starts, res):
            pl, ids = o.prompt_logprobs, o.prompt_token_ids
            lps[j] = [round(pl[i][ids[i]].logprob, 4) for i in range(st, len(ids))]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(lps, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        print("scored", len(keep), "of", len(rows), out, flush=True)
