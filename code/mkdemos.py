"""Words made of T's own answers: k random train-pool samples shown as prior turns (in-context demos).
usage: python code/mkdemos.py --train runs/olmo/sft-dpo/T.train.jsonl --name sftdpo-demo --k 1,2,4 [--max 700]
writes words/<name><k>.json; the k-demo set contains the (k/2)-demo set."""
import argparse, json, os, random
import lff
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--k", default="1,2,4")
ap.add_argument("--max", type=int, default=700, help="most tokens per demo (prompt + answer)")
ap.add_argument("--model", default="olmo1b-sft", help="tokenizer for the length limit")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(lff.model_path(a.model))
byid = lff.by_id()
rows = [r for r in lff.read_jsonl(a.train) if r.get("finish") == "stop"]
random.Random(0).shuffle(rows)
pick = []
for r in rows:
    p = byid[r["id"]]["prompt"]
    if len(tok(p)["input_ids"]) + len(r["ids"]) <= a.max:
        pick.append([p, r["text"]])
    if len(pick) == max(int(k) for k in a.k.split(",")):
        break
for k in a.k.split(","):
    json.dump({"demos": pick[:int(k)]}, open(os.path.join(lff.LFF, "words", f"{a.name}{k}.json"), "w"), ensure_ascii=False, indent=1)
    print(a.name + k, sum(len(tok(u)["input_ids"]) + len(tok(v)["input_ids"]) for u, v in pick[:int(k)]), "tokens")
