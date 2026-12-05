"""Ask a strong local model to write the words: a system prompt that makes P answer like T, from dev pairs."""
import argparse, json, os, re, urllib.request
import lff

# the model that writes the prompts: an OpenAI-compatible server (the paper used a 4-bit build of Qwen3.8-27B; see README)
PROPOSER_URL = os.environ.get("PROPOSER_URL", "")
PROPOSER_MODEL = os.environ.get("PROPOSER_MODEL", "qwen3.8-27b")

ap = argparse.ArgumentParser()
ap.add_argument("--P", required=True)
ap.add_argument("--T", required=True)
ap.add_argument("--dir", default="runs/tulu/dev")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--out", required=True)
ap.add_argument("--effort", default="medium")
a = ap.parse_args()

byid = lff.by_id()
blocks = []
for s, n in [("alpaca", 8), ("ifeval", 4), ("math", 4)]:
    P = lff.read_jsonl(os.path.join(a.dir, f"{a.P}.none.{s}.jsonl"))
    T = lff.read_jsonl(os.path.join(a.dir, f"{a.T}.none.{s}.jsonl"))
    for p, t in list(zip(P, T))[:n]:
        blocks.append(f"### Request\n{byid[p['id']]['prompt'][:1200]}\n\n### Assistant A\n{p['text'][:1500]}\n\n### Assistant B\n{t['text'][:1500]}")
task = ("Below are pairs of answers from two assistants, A and B, to the same requests. "
        "B is the version we want. Study how B differs from A across all pairs: content, length, structure, formatting, tone, "
        "how it follows instructions, how it does math. Then write a system prompt that, given to assistant A, would make A answer the way B does. "
        "Be concrete about the differences you actually see; do not describe things both share. "
        "Return exactly two lines:\nSENTENCE: <one sentence, at most 30 words>\nPARAGRAPH: <one paragraph, at most 150 words>\n\n"
        + "\n\n".join(blocks))
body = {"model": PROPOSER_MODEL, "messages": [{"role": "user", "content": task}], "max_tokens": 12000,
        "temperature": 0.6, "chat_template_kwargs": {"reasoning_effort": a.effort}}
req = urllib.request.Request(f"{PROPOSER_URL or 'http://127.0.0.1:' + str(a.port)}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=3600))
text = resp["choices"][0]["message"]["content"]
sent = re.search(r"SENTENCE:\s*(.+)", text).group(1).strip()
para = re.search(r"PARAGRAPH:\s*(.+)", text, re.S).group(1).strip()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"sentence": sent, "paragraph": para, "raw": text, "n_pairs": len(blocks)}, open(a.out, "w"), indent=1)
print(text)
