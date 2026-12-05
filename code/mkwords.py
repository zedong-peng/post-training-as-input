"""Words built from dev outputs: demos (three T answers as prior turns) and the auto describer's text."""
import argparse, json, os
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, help="s1 or s2")
ap.add_argument("--T", required=True)
ap.add_argument("--dir", default="runs/tulu/dev")
ap.add_argument("--auto", help="describe.py output to turn into <stage>-auto-{sentence,paragraph}")
a = ap.parse_args()

byid = lff.by_id()
demos = []
for s in ["alpaca", "ifeval", "math"]:
    rows = [r for r in lff.read_jsonl(os.path.join(a.dir, f"{a.T}.none.{s}.jsonl"))
            if r["finish"] == "stop" and len(r["ids"]) <= 600]
    rows.sort(key=lambda r: len(r["ids"]))
    r = rows[len(rows) // 2]
    demos.append([byid[r["id"]]["prompt"], r["text"]])
json.dump({"demos": demos}, open(f"words/{a.stage}-demos.json", "w"), ensure_ascii=False, indent=1)
if a.auto:
    d = json.load(open(a.auto))
    for k in ["sentence", "paragraph"]:
        json.dump({"system": d[k]}, open(f"words/{a.stage}-auto-{k}.json", "w"), ensure_ascii=False, indent=1)
