#!/usr/bin/env bash
# The text pipeline run blind on the two context-distilled stages of recipe 11 (it never sees the sentence the stage was
# distilled from): descriptions written from 16 development pairs, then a score-guided search seeded with them; and the
# holdout recovery of five paraphrases of each sentence (words/para-*.json). describe.py and wsearch.py propose need the
# proposer server. Output: results/blind-recovery.txt.
# Run from the repository root after `source env.sh`.
set -e

V=${VLLM_PY:-python}; OUT=${LFF_OUT:-$LFF}; ROUNDS=${ROUNDS:-6}
for w in short-sentence s1-paragraph; do
  T=OLMo-2-0425-1B-SFT-ctxd-$w; d=$OUT/runs/blind/$w; E=$d/T.hold.jsonl; mkdir -p $d/dev
  cp -r runs/olmo/c5-$w-send/T.hold.jsonl runs/olmo/c5-$w-send/T.hold.jsonl.lp $d/   # the stage's holdout samples and scores

  # T's answers to 400 training prompts (the search scores 300 of them) and 8 development prompts per benchmark for P and T
  $V code/gen.py --model $T --sets p-dpo --split train --limit 400 --n 1 --out $d/T.train.jsonl
  for m in olmo1b-sft $T; do
    $V code/gen.py --model $m --sets alpaca,ifeval,math --split dev --limit 8 --n 1 --out $d/dev/$m.all.jsonl
    for s in alpaca ifeval math; do grep "\"set\": \"$s\"" $d/dev/$m.all.jsonl > $d/dev/$m.none.$s.jsonl; done
  done

  # descriptions from 16 pairs, as words/blind-<w>-auto-{sentence,paragraph}.json
  $V code/describe.py --P olmo1b-sft --T $T --dir $d/dev --out $d/auto.json
  for k in sentence paragraph; do
    $V -c "import json,sys; json.dump({'system': json.load(open(sys.argv[1]))[sys.argv[2]]}, open(sys.argv[3], 'w'), ensure_ascii=False, indent=1)" $d/auto.json $k words/blind-$w-auto-$k.json
  done

  # search: the generic prompt and the two descriptions, then ROUNDS x 16 proposals; the best three as words/blind-<w>-search-<i>.json
  A="--P olmo1b-sft --T $T --train $d/T.train.jsonl --state $d/wsearch.json --seeds generic,blind-$w-auto-sentence,blind-$w-auto-paragraph"
  $V code/wsearch.py score $A
  for i in $(seq $ROUNDS); do
    $V code/wsearch.py propose $A
    $V code/wsearch.py score $A
  done
  $V code/wsearch.py export $A --prefix blind-$w-search

  # holdout recovery of what the pipeline found, and of the paraphrases
  S=""; K=$w,generic
  for x in blind-$w-auto-sentence blind-$w-auto-paragraph blind-$w-search-1 blind-$w-search-2 blind-$w-search-3 para-$w-1 para-$w-2 para-$w-3 para-$w-4 para-$w-5; do
    S="$S --spec $x=$E"; K="$K,$x"
  done
  $V code/score.py --model olmo1b-sft $S
  $V code/rtable.py --P olmo1b-sft --T $T --eval $E --cond $K
done
