"""Search for the words that best stand in for a stage: a strong model proposes system prompts for P, each is scored by
how much more likely it makes T's own answers (the R objective on a fixed train subset), and the proposer sees the scores.
  score:   (GPU, P) score unscored candidates; on first call also score the subset under T and P and sample P's answers
  propose: (27B server) read the leaderboard and pairs, add new candidates
  export:  write the best candidates as words/<prefix>-<i>.json"""
import argparse, json, os, random, re, urllib.request
import numpy as np
import lff

# the model that writes the prompts: an OpenAI-compatible server (the paper used a 4-bit build of Qwen3.8-27B; see README)
PROPOSER_URL = os.environ.get("PROPOSER_URL", "")
PROPOSER_MODEL = os.environ.get("PROPOSER_MODEL", "qwen3.8-27b")

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["score", "propose", "export"])
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--train", required=True, help="T samples on train prompts")
ap.add_argument("--state", required=True)
ap.add_argument("--n", type=int, default=300, help="train subset size")
ap.add_argument("--k", type=int, default=16, help="candidates per round")
ap.add_argument("--port", type=int, default=8771)
ap.add_argument("--prefix", default="search")
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--seeds", default="generic,s1-sentence,s1-paragraph")
a = ap.parse_args()

st = json.load(open(a.state)) if os.path.exists(a.state) else {"cands": []}
byid = lff.by_id()
rows = lff.read_jsonl(a.train)
random.Random(0).shuffle(rows)
rows = [r for r in rows if len(r["ids"]) <= 1500][:a.n]


def save():
    json.dump(st, open(a.state + ".tmp", "w"), indent=1)
    os.replace(a.state + ".tmp", a.state)


def score_mode():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    def scores(llm, tok, words, model):
        reqs, starts = [], []
        for r in rows:
            ctx = lff.context_ids(tok, byid[r["id"]]["prompt"], words, lff.needs_bos(model))
            reqs.append(TokensPrompt(prompt_token_ids=ctx + r["ids"])); starts.append(len(ctx))
        res = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        return [sum(o.prompt_logprobs[i][o.prompt_token_ids[i]].logprob for i in range(s, len(o.prompt_token_ids)))
                for s, o in zip(starts, res)]

    kw = dict(dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.80, enable_prefix_caching=False,
              max_num_batched_tokens=4096)
    if "lT" not in st:
        llm = LLM(lff.model_path(a.T), **kw)
        st["lT"] = scores(llm, lff.ensure_template(llm.get_tokenizer()), {}, a.T)
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    llm = LLM(lff.model_path(a.P), **kw)
    tok = lff.ensure_template(llm.get_tokenizer())
    if "lP" not in st:
        st["lP"] = scores(llm, tok, {}, a.P)
        pr = [lff.context_ids(tok, byid[r["id"]]["prompt"], {}, lff.needs_bos(a.P)) for r in rows[:40]]
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in pr],
                            SamplingParams(temperature=1.0, max_tokens=1024, seed=0), use_tqdm=False)
        st["Ptext"] = [o.outputs[0].text for o in outs]
        save()
    if not st["cands"]:
        st["cands"] = [{"text": lff.load_words(w)["system"], "round": -1, "seed": w} for w in a.seeds.split(",")]
    D = np.mean(np.array(st["lT"]) - np.array(st["lP"]))
    for c in st["cands"]:
        if "R" in c:
            continue
        l = np.array(scores(llm, tok, {"system": c["text"]}, a.P))
        c["R"] = float(1 - np.mean(np.array(st["lT"]) - l) / D)
        print(f"R {c['R']:+.3f}  {c['text'][:150]!r}", flush=True)
        save()


def propose_mode():
    rng = random.Random(len(st["cands"]))
    idx = rng.sample(range(min(40, len(st["Ptext"]))), 6)
    pairs = "\n\n".join(f"### Request\n{byid[rows[i]['id']]['prompt'][:1000]}\n\n### Assistant A\n{st['Ptext'][i][:1200]}"
                        f"\n\n### Assistant B\n{rows[i]['text'][:1200]}" for i in idx)
    done = sorted([c for c in st["cands"] if "R" in c], key=lambda c: -c["R"])
    board = "\n".join(f"{c['R']:+.3f}  {c['text']}" for c in done[:10])
    if len(done) > 10:
        board += "\n...\n" + "\n".join(f"{c['R']:+.3f}  {c['text']}" for c in done[-3:])
    task = ("We want a system prompt that makes assistant A answer the way assistant B does. A prompt is scored on "
            f"{len(rows)} requests by how much more likely A becomes to produce B's actual answers, as a fraction of the gap "
            "between A and B (score 1 means A with the prompt matches B exactly; 0 means no better than no prompt; negative means worse). "
            "Note B's answers vary; a prompt that pushes A hard toward one particular style can make B's other answers less likely.\n\n"
            "Pairs of answers to the same requests:\n\n" + pairs +
            ("\n\nPrompts tried so far, best first, with scores:\n" + board if board else "") +
            f"\n\nWrite {a.k} new, diverse system prompts that you expect to score higher than the best so far. "
            "They may be any length up to 200 words. Return them as lines of the form\nPROMPT: <text>")
    body = {"model": PROPOSER_MODEL, "messages": [{"role": "user", "content": task}], "max_tokens": 16000,
            "temperature": 0.8, "chat_template_kwargs": {"reasoning_effort": "medium"}}
    req = urllib.request.Request(f"{PROPOSER_URL or 'http://127.0.0.1:' + str(a.port)}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]["message"]["content"]
    new = [m.strip() for m in re.findall(r"PROMPT:\s*(.+)", text)][:a.k]
    have = {c["text"] for c in st["cands"]}
    st["cands"] += [{"text": t, "round": st.get("round", 0)} for t in new if t not in have]
    st["round"] = st.get("round", 0) + 1
    save()
    print("proposed", len(new))


def export_mode():
    done = sorted([c for c in st["cands"] if "R" in c], key=lambda c: -c["R"])
    for i, c in enumerate(done[:a.top]):
        json.dump({"system": c["text"], "train_R": c["R"]}, open(os.path.join(os.environ.get("LFF_OUT") or lff.LFF, "words", f"{a.prefix}-{i + 1}.json"), "w"), indent=1)
        print(f"{a.prefix}-{i + 1}: R {c['R']:+.3f} {c['text']}")


{"score": score_mode, "propose": propose_mode, "export": export_mode}[a.mode]()
