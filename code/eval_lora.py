"""Disk-safe evaluation pipeline for saved LoRA adapters on the synthetic stage (p-dpo hold, n=300):
For each adapter dir -> merge into a temporary dir tmp_models/_tmp_eval_<tag> -> run vLLM gen.py & score.py ->
rename .lp files to permanent model tag -> delete the temporary dir.
Scores BOTH T's own holdout samples (D = KL(T||P), R(w), best-strength R(w), medL) AND held-out P_w samples
(KL(P_w||T) and mean log-likelihood shift E_{P_w}[log T - log P] to diagnose likelihood displacement).
"""
import argparse, json, os, shutil, subprocess, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import lff

ap = argparse.ArgumentParser()
ap.add_argument("--P", default="olmo1b-sft")
ap.add_argument("--words", required=True, help="e.g. short-sentence or s1-paragraph")
ap.add_argument("--adapters", required=True, help="comma-separated adapter dir names under runs/adapters/")
ap.add_argument("--gammas", default="0,0.1,0.25,0.5,0.75,1,1.5,2")
ap.add_argument("--vllm-python", default=os.environ.get("VLLM_PY", "python"), help="interpreter with vLLM (sampling, scoring)")
ap.add_argument("--opdlm-python", default=os.environ.get("OPD_PY", "python"), help="interpreter with transformers + peft (guidance sweep)")
ap.add_argument("--cleanup-adapter", action="store_true", help="remove adapter weights after eval outputs are saved (keeps train_meta.json)")
ap.add_argument("--out-root", default=os.environ.get("LFF_OUT", ""), help="output root (default $LFF_OUT or $LFF)")
a = ap.parse_args()

OUT_ROOT = a.out_root or lff.LFF
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
# one merge dir per adapter, so evaluations running in parallel do not overwrite each other
tmp_dir_of = lambda tag: os.path.join(OUT_ROOT, "tmp_models", f"_tmp_eval_{tag}")
adapter_root = os.path.join(OUT_ROOT, "runs/adapters")
pw_hold = os.path.join(OUT_ROOT, "runs/olmo/synth-hold", f"Pw-{a.words}.hold.jsonl")
has_pw = os.path.exists(pw_hold)
adapters = [x.strip() for x in a.adapters.split(",") if x.strip()]

eval_files = []
for tag in adapters:
    adir = os.path.join(adapter_root, tag)
    rdir = os.path.join(OUT_ROOT, "runs/olmo", f"m1-{tag}")
    os.makedirs(rdir, exist_ok=True)
    hold_path = os.path.join(rdir, "T.hold.jsonl")
    lp_final = lff.lp_path(hold_path, tag, "none")
    pw_lp_final = lff.lp_path(pw_hold, tag, "none") if has_pw else None
    eval_files.append((tag, hold_path))
    need_gen = not os.path.exists(hold_path)
    need_self = not os.path.exists(lp_final)
    need_pw = has_pw and (not os.path.exists(pw_lp_final))
    if not (need_gen or need_self or need_pw):
        print(f"[eval_lora] already complete: {tag}", flush=True)
        continue

    t0 = time.time()
    tmp_name = f"_tmp_eval_{tag}"
    tmp_dir = tmp_dir_of(tag)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        print(f"[eval_lora] merging {tag} -> {tmp_dir}", flush=True)
        tok = lff.ensure_template(AutoTokenizer.from_pretrained(lff.model_path(a.P)))
        base = AutoModelForCausalLM.from_pretrained(lff.model_path(a.P), torch_dtype=torch.bfloat16)
        m = PeftModel.from_pretrained(base, adir).merge_and_unload()
        m.to(torch.bfloat16).save_pretrained(tmp_dir)
        tok.save_pretrained(tmp_dir)
        del m, base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if need_gen:
            subprocess.check_call([
                a.vllm_python, os.path.join(CODE_DIR, "gen.py"),
                "--model", tmp_name, "--sets", "p-dpo", "--split", "hold", "--n", "1", "--out", hold_path
            ])
            rows = lff.read_jsonl(hold_path)
            for r in rows:
                r["gen_model"] = tag
            lff.write_jsonl(hold_path, rows)

        score_targets = []
        if need_self:
            score_targets.append((hold_path, lp_final))
        if need_pw:
            score_targets.append((pw_hold, pw_lp_final))
        if score_targets:
            spec_files = ",".join(p for p, _ in score_targets)
            subprocess.check_call([
                a.vllm_python, os.path.join(CODE_DIR, "score.py"),
                "--model", tmp_name, "--spec", f"none={spec_files}"
            ])
            for p, dst in score_targets:
                os.replace(lff.lp_path(p, tmp_name, "none"), dst)
        print(f"[eval_lora] done {tag} in {time.time() - t0:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if a.cleanup_adapter and os.path.exists(hold_path) and os.path.exists(lp_final) and ((not has_pw) or os.path.exists(pw_lp_final)):
        for fn in ("adapter_model.safetensors", "adapter_model.bin"):
            fp = os.path.join(adir, fn)
            if os.path.exists(fp):
                os.remove(fp)
                print(f"[eval_lora] cleaned {fp}", flush=True)

# Batch score under olmo1b-sft (none, generic, words) in ONE vLLM launch
all_holds_list = [hp for _, hp in eval_files]
score_list = list(all_holds_list)
# P's own scores on the shared P_w holdout file are written once (step 0); rewriting them from parallel jobs could race
if has_pw and not all(os.path.exists(lff.lp_path(pw_hold, a.P, w)) for w in ("none", a.words)):
    score_list.append(pw_hold)
all_score_str = ",".join(score_list)
subprocess.check_call([
    a.vllm_python, os.path.join(CODE_DIR, "score.py"),
    "--model", a.P,
    "--spec", f"none={all_score_str}",
    "--spec", f"generic={all_score_str}",
    "--spec", f"{a.words}={all_score_str}",
])

# Batch run cfg.py on T.hold.jsonl files in ONE HF launch
all_holds_str = ",".join(all_holds_list)
subprocess.check_call([
    a.opdlm_python, os.path.join(CODE_DIR, "cfg.py"),
    "--P", a.P, "--words", a.words, "--eval", all_holds_str, "--gammas", a.gammas,
])

# Reference P_w holdout scores (if present)
pw_P = [sum(x) for x in lff.load_lp(pw_hold, a.P, "none")] if has_pw else None
pw_W = [sum(x) for x in lff.load_lp(pw_hold, a.P, a.words)] if has_pw else None
kl_pw_p = float(np.mean([w - p for w, p in zip(pw_W, pw_P)])) if has_pw else float("nan")

print(f"\n=== SUMMARY (words={a.words}, holdout KL(P_w||P)={kl_pw_p:.2f}) ===")
print(f"{'tag':32s} {'n':>4s} {'D':>6s} {'R1':>7s} {'bestR':>7s} {'g*':>5s} {'KLwT':>6s} {'dLPw':>7s} {'medL':>5s}")
for tag, hp in eval_files:
    rows = lff.read_jsonl(hp)
    lens = [len(r["ids"]) for r in rows]
    lT = [sum(x) for x in lff.load_lp(hp, tag, "none")]
    lP = [sum(x) for x in lff.load_lp(hp, a.P, "none")]
    lw = [sum(x) for x in lff.load_lp(hp, a.P, a.words)]
    D_vllm = float(np.mean([x - y for x, y in zip(lT, lP)]))
    Rw_vllm = float(1.0 - np.mean([x - y for x, y in zip(lT, lw)]) / D_vllm)
    cfg = lff.load_lp(hp, f"{a.P}+cfg-{a.words}", "none")
    G = list(next(r for r in cfg if r).keys())
    idx = [i for i, r in enumerate(cfg) if r]
    D0 = float(np.mean([lT[i] - cfg[i]["0.0"] for i in idx]))
    Rs = {g: float(1.0 - np.mean([lT[i] - cfg[i][g] for i in idx]) / D0) for g in G}
    bg = max(Rs, key=lambda g: Rs[g])
    if has_pw:
        pw_T = [sum(x) for x in lff.load_lp(pw_hold, tag, "none")]
        kl_wt = float(np.mean([w - t for w, t in zip(pw_W, pw_T)]))
        dl_pw = float(np.mean([t - p for t, p in zip(pw_T, pw_P)]))
    else:
        kl_wt, dl_pw = float("nan"), float("nan")
    print(f"{tag:32s} {len(idx):4d} {D0:6.2f} {Rs.get('1.0', Rw_vllm):+7.3f} {Rs[bg]:+7.3f} {bg:>5s} {kl_wt:6.2f} {dl_pw:+7.2f} {np.median(lens):5.1f}")
