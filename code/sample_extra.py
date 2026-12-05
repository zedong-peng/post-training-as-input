"""Sample additional independent (P_w, P) completions on existing synthetic pair prompts (for fresh-epoch & K=4 SFT),
and sample holdout baselines (P and P_w on p-dpo hold, n=300) for exact apples-to-apples length comparisons.
usage: python code/sample_extra.py --P olmo1b-sft --words short-sentence --k-pos 4 --k-neg 2"""
import argparse, os
from vllm import LLM, SamplingParams
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", default="olmo1b-sft")
ap.add_argument("--words", default="short-sentence", help="comma-separated")
ap.add_argument("--k-pos", type=int, default=4, help="total independent P_w samples per prompt (including existing chosen)")
ap.add_argument("--k-neg", type=int, default=2, help="total independent P samples per prompt (including existing rejected)")
ap.add_argument("--out-root", default=os.environ.get("LFF_OUT", ""), help="output root (default $LFF_OUT or $LFF)")
ap.add_argument("--hold-baselines", action="store_true", help="also generate P and P_w holdout responses on p-dpo hold")
a = ap.parse_args()
OUT_ROOT = a.out_root or lff.LFF

llm = LLM(lff.model_path(a.P), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=10)
tok = lff.ensure_template(llm.get_tokenizer())
byid = lff.by_id()
bos = lff.needs_bos(a.P)

if a.hold_baselines:
    hdir = os.path.join(OUT_ROOT, "runs/olmo/synth-hold")
    os.makedirs(hdir, exist_ok=True)
    hrows = lff.prompts(["p-dpo"], "hold")
    for wname, fname in [("none", "P.hold.jsonl"), ("short-sentence", "Pw-short-sentence.hold.jsonl"),
                         ("s1-paragraph", "Pw-s1-paragraph.hold.jsonl")]:
        outp = os.path.join(hdir, fname)
        if os.path.exists(outp):
            print("exists:", outp, flush=True)
            continue
        words = lff.load_words(wname)
        reqs, meta = [], []
        for r in hrows:
            ids = lff.context_ids(tok, r["prompt"], words, bos)
            if len(ids) + 1024 <= 4096:
                reqs.append({"prompt_token_ids": ids}); meta.append(r)
        params = [SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=1024, seed=i) for i in range(len(meta))]
        res = llm.generate(reqs, params)
        outs = [dict(id=r["id"], set=r["set"], k=0, gen_model=a.P, gen_words=wname,
                     text=o.outputs[0].text, ids=list(o.outputs[0].token_ids), finish=o.outputs[0].finish_reason)
                for r, o in zip(meta, res)]
        lff.write_jsonl(outp, outs)
        print("wrote", len(outs), outp, flush=True)

for w in [x for x in a.words.split(",") if x]:
    src = os.path.join(lff.LFF, "data/pairs", f"w-{w}.jsonl")
    os.makedirs(os.path.join(OUT_ROOT, "pairs"), exist_ok=True)
    dst = os.path.join(OUT_ROOT, "pairs", f"w-{w}-k{a.k_pos}.jsonl")
    if os.path.exists(dst):
        print("exists:", dst, flush=True)
        continue
    rows = lff.read_jsonl(src)
    words = lff.load_words(w)
    need_pos = max(0, a.k_pos - 1)
    need_neg = max(0, a.k_neg - 1)
    # Oversample slightly (need + 2) so nearly every prompt gets stopped completions
    pos_reqs = [{"prompt_token_ids": lff.context_ids(tok, byid[r["id"]]["prompt"], words, bos)} for r in rows]
    neg_reqs = [{"prompt_token_ids": lff.context_ids(tok, byid[r["id"]]["prompt"], {}, bos)} for r in rows]
    pos_res = llm.generate(pos_reqs, SamplingParams(n=need_pos + 3, temperature=1.0, top_p=1.0, max_tokens=1024, seed=101))
    neg_res = llm.generate(neg_reqs, SamplingParams(n=need_neg + 3, temperature=1.0, top_p=1.0, max_tokens=1024, seed=202))
    out, full_ok = [], 0
    for r, po, no in zip(rows, pos_res, neg_res):
        p_stopped = [list(x.token_ids) for x in po.outputs if x.finish_reason == "stop"]
        p_fallback = [list(x.token_ids) for x in po.outputs if x.finish_reason != "stop"]
        extra_p = (p_stopped + p_fallback)[:need_pos]
        n_stopped = [list(x.token_ids) for x in no.outputs if x.finish_reason == "stop"]
        n_fallback = [list(x.token_ids) for x in no.outputs if x.finish_reason != "stop"]
        extra_n = (n_stopped + n_fallback)[:need_neg]
        if len(p_stopped) >= need_pos and len(n_stopped) >= need_neg:
            full_ok += 1
        out.append(dict(
            id=r["id"],
            chosen=r["chosen"],
            rejected=r["rejected"],
            chosen_list=[r["chosen"]] + extra_p,
            rejected_list=[r["rejected"]] + extra_n,
        ))
    lff.write_jsonl(dst, out)
    print(f"wrote {len(out)} rows to {dst} ({full_ok}/{len(out)} all-stopped)", flush=True)
