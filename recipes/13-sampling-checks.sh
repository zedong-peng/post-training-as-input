#!/usr/bin/env bash
# Does the result depend on how we sampled? (1) T's answers at temperature 0.7, top-p 0.9, scored under the same inputs.
# (2) Behaviour on the complete benchmarks, one response per prompt, sampled and greedy. (3) Text prompts scored after the main
# runs, so that every model has the same text rows. Needs recipes 02, 03, 05 and 09.
# VLLM_PY: interpreter with vLLM; OPD_PY: interpreter with transformers + peft. Both default to python.
# Run from the repository root after `source env.sh`.
set -e

V=${VLLM_PY:-python}; O=${OPD_PY:-python}; OUT=${LFF_OUT:-$LFF}

# (1) temperature 0.7, top-p 0.9 (figures/data/rtable-1b-t07.txt); --load scores the inputs fitted in recipe 03 without refitting
D=$OUT/runs/olmo/sft-dpo-t07; mkdir -p $D; E=$D/T.hold.jsonl,$D/T.test.jsonl
$V code/gen.py --model olmo1b-dpo --sets p-dpo --split hold --n 1 --temperature 0.7 --top-p 0.9 --out $D/T.hold.jsonl
$V code/gen.py --model olmo1b-dpo --n 1 --temperature 0.7 --top-p 0.9 --out $D/T.test.jsonl
$V code/score.py --model olmo1b-dpo --spec none=$E
$V code/score.py --model olmo1b-sft --spec none=$E --spec generic=$E --spec u-search-1=$E --spec s1-paragraph=$E --spec s1-auto-paragraph=$E --spec s1-search-1=$E
for t in soft:soft1 soft:soft16-lr3e-2 bias:bias lora:lora64; do
  tag=${t#*:}; k=16; [ $tag = soft1 ] && k=1
  $O code/fit.py --P olmo1b-sft --train $D/T.hold.jsonl --eval $E --kind ${t%:*} --k $k --rank 64 --tag $tag --load runs/fits/olmo1b-sft+$tag
done
$O code/rtable.py --P olmo1b-sft --T olmo1b-dpo --eval $E --cond generic,s1-auto-paragraph,s1-search-1,u-search-1,+soft16-lr3e-2,+bias,+lora64

# (2) complete benchmarks
beh() {  # beh <olmo|tulu> <P> <T> <cond>
  local fam=$1 P=$2 T=$3 cond=$4 dec="" suf="" B=$OUT/runs/beh-full/$1; mkdir -p "$B"
  case $cond in *@greedy) dec="--temperature 0"; suf=".greedy"; cond=${cond%@greedy} ;; esac
  case $cond in
    P:*)   f=$B/P.${cond#P:}$suf.jsonl;  [ -f "$f" ] || $V code/gen.py --model $P --words ${cond#P:} --split all --n 1 $dec --out $f ;;
    T)     f=$B/T.none$suf.jsonl;        [ -f "$f" ] || $V code/gen.py --model $T --split all --n 1 $dec --out $f ;;
    fit:*) f=$B/P+${cond#fit:}$suf.jsonl; [ -f "$f" ] || $O code/genfit.py --P $P --tag ${cond#fit:} --split all --batch $BATCH $dec --out $f ;;
  esac
}


BATCH=64
for c in P:none P:generic P:s1-auto-paragraph P:u-search-1 P:sftdpo-demo8 T fit:hard16 fit:soft1 fit:soft16-lr3e-2 fit:bias \
         P:none@greedy P:s1-auto-paragraph@greedy P:u-search-1@greedy T@greedy fit:soft16-lr3e-2@greedy; do beh olmo olmo1b-sft olmo1b-dpo $c; done
BATCH=16
for c in P:none P:generic P:s1-paragraph P:s1-auto-paragraph P:u-search-1 T fit:soft16 fit:bias \
         P:none@greedy P:s1-auto-paragraph@greedy P:u-search-1@greedy T@greedy fit:soft16@greedy; do beh tulu tulu-sft tulu-dpo $c; done
$O code/evalb.py --rm $OUT/runs/beh-full/olmo/*.jsonl
$O code/evalb.py --rm $OUT/runs/beh-full/tulu/*.jsonl
$O code/behfull.py $OUT/runs/beh-full/olmo --json beh-1b.json   # figures/data/beh-1b.json
$O code/behfull.py $OUT/runs/beh-full/tulu --json beh-8b.json   # figures/data/beh-8b.json

# (3) the 27B-written descriptions on OLMo-2-1B and the searched prompt in the user turn on Tulu-3-8B
E=runs/olmo/sft-dpo/T.hold.jsonl,runs/olmo/sft-dpo/T.test.jsonl
$V code/score.py --model olmo1b-sft --spec s1-auto-sentence=$E --spec s1-auto-paragraph=$E
$O code/rtable.py --P olmo1b-sft --T olmo1b-dpo --eval $E --cond s1-auto-sentence,s1-auto-paragraph
E=runs/tulu/sft-dpo/T.hold.jsonl,runs/tulu/sft-dpo/T.test.jsonl
$V code/score.py --model tulu-sft --spec u-search-1=$E
$O code/rtable.py --P tulu-sft --T tulu-dpo --eval $E --cond u-search-1
