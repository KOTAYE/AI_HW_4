#!/usr/bin/env bash
# Stage 1: MamayLM prompting strategies on the validation split, then a first test submission with PoT.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HOME=D:/hf_cache HF_HUB_DISABLE_SYMLINKS_WARNING=1
python scripts/run_prompting.py --model mamay --strategies pot direct cot fewshot --bs 16
python scripts/run_prompting.py --model mamay --strategies pot --split test --bs 16
kaggle competitions submit -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -f results/submissions/mamay_pot.csv \
  -m "MamayLM-4B nf4, zero-shot PoT (model writes Python, executed)"
touch logs/stage1.done
