#!/usr/bin/env bash
# Stages built from one sentence on OLMo-2-1B SFT: pairs, DPO (with checkpoints), the ladder on the finished DPO stages,
# context distillation and SFT on the same pairs.
# Run from the repository root after `source env.sh`.
set -e

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Calibration (c1 collapsed: beta 0.1 on rule pairs multiplies the preference tenfold, "short" went to empty answers).
# DPO on pairs (P with words w) > (P without): the optimum is pi = P (P_w/P)^(1/beta), so at beta 1 the stage is the
# words themselves and w should give back about as much as LoRA-64; at beta 0.5 the stage is the words squared (cfg 2).
[ -f data/pairs/w-s1-paragraph.jsonl ] || python code/pairs.py --P olmo1b-sft --pool p-dpo --rules "" --words plain-sentence,short-sentence,s1-paragraph
for spec in plain-sentence:1 s1-paragraph:1 short-sentence:1 plain-sentence:0.5; do
  w=${spec%:*}; b=${spec#*:}
  M=OLMo-2-0425-1B-SFT-dpo-w-$w-b$b; D=ctl2-$w-b$b
  [ -f models/$M/config.json ] || python code/dpo.py --P olmo1b-sft --pairs data/pairs/w-$w.jsonl --beta $b --out $M
  bash code/stage.sh olmo1b-sft $M p-dpo $D c2.$w.$b. lora64
  E=runs/olmo/$D/T.hold.jsonl,runs/olmo/$D/T.test.jsonl
  python code/score.py --model olmo1b-sft --spec $w=$E
  python code/cfg.py --P olmo1b-sft --words $w --eval runs/olmo/$D/T.hold.jsonl --gammas 0,0.5,1,1.5,2,3
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Calibration, continued (c2: the words give back about 0.1 of a beta-1 DPO stage built from their own pairs).
# (1) How far the words move P: KL(P_w||P) on P_w's own answers (300 train prompts).
# (2) Soft prompt and bias on the beta-1 stages.  (3) A gentler DPO (lr 1e-5, one epoch): does the words' share rise
# when DPO fits less of the noise in the pairs?
S=runs/olmo/ctl2-sig; mkdir -p $S
for w in plain-sentence short-sentence s1-paragraph; do
  [ -f $S/$w.jsonl ] || python - <<PY
import lff
rows = lff.read_jsonl("data/pairs/w-$w.jsonl")[:300]
lff.write_jsonl("$S/$w.jsonl", [dict(id=r["id"], set="p-dpo", ids=r["chosen"]) for r in rows])
PY
  python code/score.py --model olmo1b-sft --spec none=$S/$w.jsonl --spec $w=$S/$w.jsonl
done
python - <<PY
import numpy as np, lff
for w in ["plain-sentence", "short-sentence", "s1-paragraph"]:
    f = "$S/" + w + ".jsonl"
    a = np.array([sum(x) for x in lff.load_lp(f, "olmo1b-sft", w)]); b = np.array([sum(x) for x in lff.load_lp(f, "olmo1b-sft", "none")])
    print(f"KL(P_w||P) {w}: {np.mean(a - b):.1f} nats/response")
PY
for spec in plain-sentence:1 s1-paragraph:1 short-sentence:1; do
  w=${spec%:*}; b=${spec#*:}
  bash code/stage.sh olmo1b-sft OLMo-2-0425-1B-SFT-dpo-w-$w-b$b p-dpo ctl2-$w-b$b c2.$w.$b. soft16 bias
done
for w in short-sentence s1-paragraph; do
  M=OLMo-2-0425-1B-SFT-dpo-w-$w-gentle; D=ctl3-$w
  [ -f models/$M/config.json ] || python code/dpo.py --P olmo1b-sft --pairs data/pairs/w-$w.jsonl --beta 1 --lr 1e-5 --epochs 1 --out $M
  bash code/stage.sh olmo1b-sft $M p-dpo $D c3.$w. lora64
  python code/score.py --model olmo1b-sft --spec $w=runs/olmo/$D/T.hold.jsonl,runs/olmo/$D/T.test.jsonl
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# DPO on a sentence's own pairs (P with w > P without, beta 1), checkpoints along the way: does T first move along
# what the words do (R(w) and cfg rising) and then leave that direction (as the RLVR input share falls with steps)?
for w in short-sentence s1-paragraph; do
  M=OLMo-2-0425-1B-SFT-dpo-w-$w-path
  [ -f models/$M/config.json ] || python code/dpo.py --P olmo1b-sft --pairs data/pairs/w-$w.jsonl --beta 1 --out $M --save-at 10,25,50,100,200
  for s in 10 25 50 100 200 end; do
    T=$M-s$s; [ $s = end ] && T=$M
    D=runs/olmo/c4-$w-s$s; mkdir -p $D
    [ -f $D/T.hold.jsonl ] || python code/gen.py --model $T --sets p-dpo --split hold --n 1 --out $D/T.hold.jsonl
    python code/score.py --model $T --spec none=$D/T.hold.jsonl
    python code/score.py --model olmo1b-sft --spec none=$D/T.hold.jsonl --spec generic=$D/T.hold.jsonl --spec $w=$D/T.hold.jsonl
    python code/cfg.py --P olmo1b-sft --words $w --eval $D/T.hold.jsonl --gammas 0,0.1,0.25,0.5,0.75,1,1.5
  done
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Context distillation of P_w, matched to the c4 DPO path (same pairs, adapter, lr, steps, checkpoints).
# Is DPO's small share along the sentence (best R ~0.2 at every step) a property of DPO, or of any gradient training
# toward P_w? Distillation should reach R(w) near 1 if the former.
for w in short-sentence s1-paragraph; do
  M=OLMo-2-0425-1B-SFT-ctxd-$w
  [ -f models/$M/config.json ] || python code/ctxd.py --P olmo1b-sft --words $w --out $M --save-at 10,25,50,100,200
  for s in 25 50 100 200 end; do
    T=$M-s$s; [ $s = end ] && T=$M
    D=runs/olmo/c5-$w-s$s; mkdir -p $D
    [ -f $D/T.hold.jsonl ] || python code/gen.py --model $T --sets p-dpo --split hold --n 1 --out $D/T.hold.jsonl
    python code/score.py --model $T --spec none=$D/T.hold.jsonl
    python code/score.py --model olmo1b-sft --spec none=$D/T.hold.jsonl --spec generic=$D/T.hold.jsonl --spec $w=$D/T.hold.jsonl
    python code/cfg.py --P olmo1b-sft --words $w --eval $D/T.hold.jsonl --gammas 0,0.25,0.5,0.75,1,1.5
    python code/cfgtable.py --P olmo1b-sft --T $T --eval $D/T.hold.jsonl --words $w
  done
done

# Control for c5: SFT on the chosen samples alone (DPO's expected gradient at the start), same data, adapter and steps.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for w in short-sentence s1-paragraph; do
  M=OLMo-2-0425-1B-SFT-sftw-$w
  [ -f models/$M/config.json ] || python code/ctxd.py --P olmo1b-sft --words $w --out $M --save-at 25,50,100,200 --loss sft
  for s in 25 50 100 200 end; do
    T=$M-s$s; [ $s = end ] && T=$M
    D=runs/olmo/c6-$w-s$s; mkdir -p $D
    [ -f $D/T.hold.jsonl ] || python code/gen.py --model $T --sets p-dpo --split hold --n 1 --out $D/T.hold.jsonl
    python code/score.py --model $T --spec none=$D/T.hold.jsonl
    python code/score.py --model olmo1b-sft --spec none=$D/T.hold.jsonl --spec generic=$D/T.hold.jsonl --spec $w=$D/T.hold.jsonl
    python code/cfg.py --P olmo1b-sft --words $w --eval $D/T.hold.jsonl --gammas 0,0.25,0.5,0.75,1,1.5
    python code/cfgtable.py --P olmo1b-sft --T $T --eval $D/T.hold.jsonl --words $w
  done
done
