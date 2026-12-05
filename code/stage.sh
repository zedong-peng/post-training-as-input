#!/bin/bash
# One OLMo stage P->T: T samples on the stage pool (train/hold) and our test sets, scores of T and P on them,
# then the requested rungs.  usage: bash code/stage.sh P T POOL DIR TAGPREFIX RUNG...  (RUNG: soft<k>, bias, lora<r>, none)
set -e
P=$1; T=$2; POOL=$3; R=runs/olmo/$4; PRE=$5; shift 5
mkdir -p $R
[ -f $R/T.train.jsonl ] || python code/gen.py --model $T --sets $POOL --split train --n 1 --out $R/T.train.jsonl
[ -f $R/T.hold.jsonl ] || python code/gen.py --model $T --sets $POOL --split hold --n 1 --out $R/T.hold.jsonl
[ -f $R/T.test.jsonl ] || python code/gen.py --model $T --split test --n 1 --out $R/T.test.jsonl
E=$R/T.hold.jsonl,$R/T.test.jsonl
python code/score.py --model $T --spec none=$E
python code/score.py --model $P --spec none=$E --spec generic=$E
for g in "$@"; do
  tag=$PRE$g
  [ -f $R/T.test.jsonl.lp/$P+${tag}__none.json ] && continue
  case $g in
    soft*) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind soft --k ${g#soft} --tag $tag ;;
    hard*) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind hard --k ${g#hard} --tag $tag ;;
    lora*) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind lora --rank ${g#lora} --tag $tag ;;
    *) python code/fit.py --P $P --train $R/T.train.jsonl --eval $E --kind $g --tag $tag ;;
  esac
done
