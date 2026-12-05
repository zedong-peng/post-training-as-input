# source me from the repository root: paths the code reads, and caches kept inside the repository.
export LFF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HF_HOME=${HF_HOME:-$LFF/.cache/hf}
export NLTK_DATA=${NLTK_DATA:-$LFF/ext/nltk_data}
export PYTHONPATH=$LFF/code:$LFF/ext${PYTHONPATH:+:$PYTHONPATH}
# Optional: LFF_OUT (a second, writable root for the outputs of recipes 12 and 13; default $LFF),
#           VLLM_PY and OPD_PY (interpreters of the two environments in requirements.txt; default python),
#           PROPOSER_URL and PROPOSER_MODEL (the model that writes prompts in describe.py and wsearch.py).
