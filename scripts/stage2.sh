#!/usr/bin/env bash
# Stage 2: teacher distillation (Qwen3-4B -> MamayLM), synthetic data, LoRA SFT, model selection on the
# validation split, test prediction + submission, then extra experiments (Gemma, self-consistency).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HOME=D:/hf_cache HF_HUB_DISABLE_SYMLINKS_WARNING=1
until [ -f logs/stage1.done ]; do sleep 30; done
C=ukrainian-school-math-slm-hw4-ucu-ai-2026

[ -f data/teacher_train.jsonl ] || python scripts/teacher_generate.py --source train
python scripts/run_prompting.py --model qwen --strategies pot --bs 32          # teacher reference on val
[ -f data/synthetic.csv ] || python scripts/make_synthetic.py
[ -f data/teacher_synth.jsonl ] || python scripts/teacher_generate.py --source synth

[ -f models/lora_mamay/adapter_config.json ] || python scripts/train_lora.py --data data/teacher_train.jsonl --out models/lora_mamay
python scripts/run_prompting.py --model mamay --adapter models/lora_mamay --tag lora --strategies pot --bs 32
[ -f models/lora_mamay_syn/adapter_config.json ] || python scripts/train_lora.py --data data/teacher_train.jsonl data/teacher_synth.jsonl --out models/lora_mamay_syn
python scripts/run_prompting.py --model mamay --adapter models/lora_mamay_syn --tag lorasyn --strategies pot --bs 32

BEST=$(python - <<'EOF'
import pandas as pd
d = pd.read_csv("results/val_scores.csv")
d = d[d.model.isin(["mamay_lora", "mamay_lorasyn"]) & (d.strategy == "pot")]
print(d.sort_values("acc").iloc[-1].model if len(d) else "")
EOF
)
echo "best adapter: $BEST"
if [ -n "$BEST" ]; then
  AD=models/lora_mamay; [ "$BEST" = "mamay_lorasyn" ] && AD=models/lora_mamay_syn
  python scripts/run_prompting.py --model mamay --adapter $AD --tag ${BEST#mamay_} --strategies pot --split test --bs 32 && \
  kaggle competitions submit -c $C -f results/submissions/${BEST}_pot.csv -m "MamayLM-4B + QLoRA SFT on verified Qwen3 PoT solutions ($BEST)"
fi
touch logs/stage2.done

# extra experiments
python -c "from huggingface_hub import hf_hub_download as h; h('google/gemma-3-4b-it','config.json')" && \
  python scripts/run_prompting.py --model gemma --strategies pot direct cot fewshot --bs 32
python scripts/run_prompting.py --model mamay --strategies pot --sc 5 --bs 40
touch logs/stage2_extra.done
