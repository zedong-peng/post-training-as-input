"""Behaviour metrics per sample: IFEval strict, math correctness, length; RM score with --rm (GPU).
Writes <samples>.beh.json: one dict per sample row."""
import argparse, json, os, random, re
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--rm", action="store_true")
ap.add_argument("samples", nargs="+")
a = ap.parse_args()

byid = lff.by_id()


def ifeval_strict(row, resp):
    import langdetect
    from ifeval import instructions_registry as reg
    # Two parts of the official checker are random: language detection, and letter_frequency when the required "letter"
    # is a symbol (it then draws a random letter). Seed both per prompt so that a response always gets the same verdict.
    langdetect.DetectorFactory.seed = 0
    random.seed("ifeval:" + row["id"])
    ok = []
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
        ins = reg.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**kw)
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=row["prompt"])
        ok.append(bool(resp.strip()) and ins.check_following(resp))
    return all(ok), ok


def boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d, k = 0, j
    while k < len(s):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
        k += 1
    return None


def gsm_ok(resp, gold):
    b = boxed(resp)
    cand = b if b is not None else resp
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cand)
    if not nums:
        return False
    try:
        return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
    except ValueError:
        return False


def math_ok(resp, gold):
    from math_verify import parse, verify
    b = boxed(resp)
    if b is None:
        return False
    try:
        return bool(verify(parse("$" + gold + "$"), parse("$" + b + "$")))
    except Exception:
        return False


rm = None
if a.rm:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    rtok = AutoTokenizer.from_pretrained(lff.model_path(lff.RM))
    rm = AutoModelForSequenceClassification.from_pretrained(lff.model_path(lff.RM), torch_dtype=torch.bfloat16,
                                                            device_map="cuda:0", attn_implementation="sdpa").eval()

for path in a.samples:
    rows = lff.read_jsonl(path)
    out = path + ".beh.json"
    old = json.load(open(out)) if os.path.exists(out) else [{} for _ in rows]
    for r, b in zip(rows, old):
        q = byid[r["id"]]
        b["ntok"] = len(r["ids"])
        b["trunc"] = r["finish"] == "length"
        if r["set"] == "ifeval":
            b["if_strict"], b["if_each"] = ifeval_strict(q, r["text"])
        elif r["set"] == "gsm8k":
            b["correct"] = gsm_ok(r["text"], q["answer"])
        elif r["set"] == "math":
            b["correct"] = math_ok(r["text"], q["answer"])
    if rm is not None:
        import torch
        idx = [i for i, r in enumerate(rows) if r["set"] == "alpaca" and "rm" not in old[i]]
        for s in range(0, len(idx), 1):
            batch = idx[s:s + 1]
            convs = [[{"role": "user", "content": byid[rows[i]["id"]]["prompt"]},
                      {"role": "assistant", "content": rows[i]["text"]}] for i in batch]
            enc = rtok.apply_chat_template(convs, tokenize=True, return_tensors="pt", return_dict=True).to("cuda:0")
            with torch.no_grad():
                sc = rm(**enc).logits[:, 0].float().tolist()
            for i, v in zip(batch, sc):
                old[i]["rm"] = v
    json.dump(old, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    print("beh", path, flush=True)
