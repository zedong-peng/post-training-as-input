# How Much of Post-Training Is an Input?

Code and summary data for the paper *How Much of Post-Training Is an Input?* (Zedong Peng).

A post-training stage takes a model P to a model T. For an input c to P (a text prompt, learned vectors, a bias, a
LoRA) we measure the share of the stage that c closes on T's own responses,

    R(c) = 1 - KL(T || P_c) / KL(T || P),

on the public stage-by-stage checkpoints of OLMo 2 (1B, 32B) and Tülu 3 (8B). `code/rtable.py` computes R from
per-token log-probabilities written by `code/score.py` (text prompts) and `code/fit.py` (learned inputs).

## Layout

- `code/`: every script says what it does in its first lines. The pipeline is `pools.py` (prompt pools) → `gen.py`
  (samples of T) → `score.py` / `fit.py` (log-probabilities under P with an input) → `rtable.py` (R with bootstrap
  intervals). `stage.sh` runs it for one stage.
- `words/`: every text prompt and demonstration set that was scored.
- `recipes/`: the commands as we ran them, grouped by what they produce. They were edited only to remove
  machine-specific paths and have not been re-run in this layout.
- `results/`: the output behind each table (R with 95% intervals per prompt set).
- `figures/`: `figs/make_figs.py` writes the four figures as HTML, `export_figs.sh` turns them into PDF, `tables.py`
  prints the LaTeX rows of the tables that are filled from `data/`.

## What produces what

| In the paper | Recipe | Output |
|---|---|---|
| Table 1, Table 2, Fig. 1a: the ladder on SFT→DPO at 1B, 8B, 32B, and the 1B ablation | 03, 05, 09, 10, 14 (27B-written texts: 02) | `results/ladder-*.txt` (`ladder-olmo32b-1000.txt`: the 32B rungs fitted on the first 1,000 prompts, recipe 10) |
| Table 3, Fig. 1b, Table B.1: behavior on the complete benchmarks | 13, 14 | `figures/data/beh-1b.json`, `beh-8b.json`, `beh-32b.json` |
| Table 4: search, placement, demonstrations, PEZ, residual directions | 03, 05, 06, 07 | `results/ladder-olmo1b.txt`, `demos-and-text.txt`, `directions.txt` |
| Fig. 2: guidance sweep, residual cosines, log-ratio correlations, position | 04, 07, then `code/geom.py`, `code/where.py` | `results/guidance-sweep.txt`, `geometry.txt`, `response-position.txt` |
| Table 5, Fig. 3, Appendix C: stages built from one sentence | 11, 12 | `figures/data/mech-*.json` |
| Table C.4: the text pipeline run without the sentence on the two distilled stages, and paraphrases of the sentence | 15 | `results/blind-recovery.txt`; texts in `words/blind-*.json`, `words/para-*.json` |
| Table 6, Fig. 4: DPO→RLVR1 and its checkpoints | 08, then `code/conc.py` | `results/rlvr-*.txt` |
| Table B.2: T sampled at temperature 0.7, top-p 0.9 | 13 | `figures/data/rtable-1b-t07.txt` |
| Table B.3: Base→SFT and RLVR1→Instruct | 08 | `results/base-sft.txt`, `rlvr1-instruct.txt` |
| Table B.4: Tülu 3 multi-sample R, DPO→Final, reverse KL | 01, 02 | `results/tulu-*.txt` |
| Parameter counts, truncation shares, embedding distances | `code/params.py`, `code/embstats.py` | `results/params.txt`, `embstats.txt` |

To redraw the figures and table rows from the summary data alone (no GPU):

    cd figures/figs && python3 make_figs.py && cd .. && sh export_figs.sh   # needs Chrome or Chromium, pdfcrop, pdffonts
    python3 tables.py synth    # also: synth-app, beh, beh-app, t07

## Running the experiments

`source env.sh` from the repository root, then run a recipe. Everything ran on single 24 GB GPUs, except the 32B LoRA ceiling, whose layers are split over two. Packages and the
versions we used are in `requirements.txt`.

Download from Hugging Face into `models/<name>` (the names are listed in `code/lff.py`):

- `allenai/OLMo-2-0425-1B`, `-SFT`, `-DPO`, `-Instruct`, and `-RLVR1` at revisions `main`, `step_200`, `step_600`,
  `step_1400`, `step_2600` (as `models/OLMo-2-0425-1B-RLVR1-main`, `-step_200`, …)
- `allenai/Llama-3.1-Tulu-3-8B`, `-SFT`, `-DPO`
- `allenai/OLMo-2-0325-32B-SFT`, `-DPO` (run in 4-bit NF4)
- `Skywork/Skywork-Reward-V2-Llama-3.1-8B` (AlpacaEval reward score)

and into `data/<name>`:

- stage training mixtures, from which `code/pools.py` builds the prompt pools: `allenai/tulu-3-sft-olmo-2-mixture-0225`,
  `allenai/olmo-2-0425-1b-preference-mix`, `allenai/llama-3.1-tulu-3-8b-preference-mixture`,
  `allenai/RLVR-GSM-MATH-IF-Mixed-Constraints`, `allenai/RLVR-MATH`
- benchmarks: `tatsu-lab/alpaca_eval`, `google/IFEval`, `openai/gsm8k`, `HuggingFaceH4/MATH-500`

The IFEval checker is not included: put `instruction_following_eval` from
[google-research](https://github.com/google-research/google-research/tree/master/instruction_following_eval) in
`ext/ifeval`, and its NLTK data in `ext/nltk_data`.

`describe.py` and `wsearch.py` ask a second model to write prompts through an OpenAI-compatible endpoint
(`PROPOSER_URL`, `PROPOSER_MODEL`). The paper used `Qwen/Qwen3.8-27B` in a 4-bit build, not the BF16 original: the
checkpoint `Qwen3.8-27B-W4A16-AutoRound-fast` (AutoRound int4 weights with group size 128, BF16 activations), served
by vLLM 0.27.1 with DFlash speculative decoding (draft model `Qwen3.8-27B-DFlash2-W4A16`, 7 draft tokens) and a
32,768-token context. Requests left thinking on at reasoning effort `medium`, with top-p 0.95 and top-k 20 from the
model's generation config; temperature 0.6 and at most 12,000 new tokens for the descriptions, temperature 0.8 and at
most 16,000 for the search. The texts it wrote are in `words/`, so the rest runs without it.

The models of the stages built from one sentence are not distributed; recipes 11 and 12 rebuild them from the 1B SFT
checkpoint.

## License

Code: MIT (see `LICENSE`). The fonts under `figures/figs/fonts` carry their own licenses, included there. The demonstration files in
`words/` quote a few prompts from the public datasets listed above, with model answers. Models and
datasets are under the licenses of their publishers.
