#!/usr/bin/env bash
# Final models (after scripts/pipeline.sh): the configuration is chosen on the validation split, then
#  (a) the validated adapter with synthetic data is submitted (if it beat the plain adapter on val), and
#  (b) the same recipe is retrained on the whole train.csv (train part + validation rows) and submitted.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HOME=D:/hf_cache HF_HUB_DISABLE_SYMLINKS_WARNING=1
C=ukrainian-school-math-slm-hw4-ucu-ai-2026
step() { echo "=== $(date +%T) $*"; }
until [ -f logs/pipeline.done ]; do sleep 60; done

python scripts/analyze.py
SYN=$(python - <<'EOF'
import pandas as pd
d = pd.read_csv("results/val_scores.csv").drop_duplicates(["model", "strategy"], keep="last").set_index(["model", "strategy"]).acc
print("yes" if d.get(("mamay_lorasyn", "pot"), 0) >= d.get(("mamay_lora", "pot"), 0) else "")
EOF
)
echo "use synthetic data: '${SYN}'"

if [ -n "$SYN" ] && [ ! -f results/submissions/mamay_lorasyn_pot.csv ]; then
  step "a. test with the validated train+synthetic adapter"
  python scripts/run_prompting.py --model mamay --adapter models/lora_mamay_syn --tag lorasyn --strategies pot --split test --bs 16 && \
    kaggle competitions submit -c $C -f results/submissions/mamay_lorasyn_pot.csv -m "MamayLM + LoRA (teacher train + synthetic), PoT"
fi

step "b. final adapter on the whole train.csv"
[ -f data/teacher_val.jsonl ] || python scripts/teacher_generate.py --source val
DATA="data/teacher_train.jsonl data/teacher_val.jsonl"; [ -n "$SYN" ] && DATA="$DATA data/teacher_synth.jsonl"
[ -f models/lora_mamay_full/adapter_config.json ] || python scripts/train_lora.py --data $DATA --out models/lora_mamay_full
[ -f results/submissions/mamay_full_pot.csv ] || { python scripts/run_prompting.py --model mamay --adapter models/lora_mamay_full --tag full --strategies pot --split test --bs 16 && \
  kaggle competitions submit -c $C -f results/submissions/mamay_full_pot.csv -m "MamayLM + LoRA on all train.csv teacher solutions${SYN:+ + synthetic}, PoT"; }
step "final done"; touch logs/final.done
step "extra: self-consistency (5 sampled programs, majority vote) with the validated adapter"
[ -f results/gens/mamay_lora_pot_sc5_val.jsonl ] || python scripts/run_prompting.py --model mamay --adapter models/lora_mamay --tag lora --strategies pot --sc 5 --bs 20
python scripts/analyze.py; touch logs/extra.done
