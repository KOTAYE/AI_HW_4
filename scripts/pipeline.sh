#!/usr/bin/env bash
# Full overnight pipeline (sequential on one 8 GB GPU). Every step is skipped if its output already exists,
# so the script can be restarted after an interruption.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HOME=D:/hf_cache HF_HUB_DISABLE_SYMLINKS_WARNING=1
C=ukrainian-school-math-slm-hw4-ucu-ai-2026
G=results/gens
val() {  # val <model> <strategy> [extra args...]: run unless the generations already exist
  local m=$1 s=$2; shift 2
  local tag=""; [[ "$*" == *"--tag "* ]] && tag="_$(sed -E 's/.*--tag ([^ ]+).*/\1/' <<<"$*")"
  [ -f $G/${m}${tag}_${s}_val.jsonl ] || python scripts/run_prompting.py --model $m --strategies $s --bs 16 "$@"
}
step() { echo "=== $(date +%T) $*"; }

step "1. MamayLM PoT baseline on val";        val mamay pot
step "2. teacher PoT solutions on train part"; [ -f data/teacher_train.jsonl ] || python scripts/teacher_generate.py --source train
step "3. LoRA SFT on teacher solutions";      [ -f models/lora_mamay/adapter_config.json ] || python scripts/train_lora.py --data data/teacher_train.jsonl --out models/lora_mamay
step "4. LoRA on val";                        val mamay pot --adapter models/lora_mamay --tag lora

step "5. test predictions with the better of base/LoRA + submit"
BEST=$(python - <<'EOF'
import pandas as pd
d = pd.read_csv("results/val_scores.csv")
d = d[d.model.isin(["mamay", "mamay_lora"]) & (d.strategy == "pot")].drop_duplicates("model", keep="last")
print(d.sort_values("acc").iloc[-1].model)
EOF
)
echo "best: $BEST"
if [ ! -f results/submissions/${BEST}_pot.csv ]; then
  if [ "$BEST" = "mamay_lora" ]; then A="--adapter models/lora_mamay --tag lora"; else A=""; fi
  python scripts/run_prompting.py --model mamay --strategies pot --split test --bs 16 $A && \
    kaggle competitions submit -c $C -f results/submissions/${BEST}_pot.csv -m "$BEST zero-shot PoT (val split, see report)"
fi
touch logs/main.done

step "6. other prompting strategies, MamayLM"; for s in direct cot fewshot; do val mamay $s; done
step "7. Gemma-3-4B, same strategies";        for s in pot direct cot fewshot; do val gemma $s; done
step "8. teacher reference on val";           val qwen pot
step "9. synthetic data + LoRA";
[ -f data/teacher_synth.jsonl ] || python scripts/teacher_generate.py --source synth
[ -f models/lora_mamay_syn/adapter_config.json ] || python scripts/train_lora.py --data data/teacher_train.jsonl data/teacher_synth.jsonl --out models/lora_mamay_syn
val mamay pot --adapter models/lora_mamay_syn --tag lorasyn
step "10. self-consistency (5 samples) with the LoRA model"
[ -f $G/mamay_lora_pot_sc5_val.jsonl ] || python scripts/run_prompting.py --model mamay --adapter models/lora_mamay --tag lora --strategies pot --sc 5 --bs 20
step "done"; touch logs/pipeline.done
