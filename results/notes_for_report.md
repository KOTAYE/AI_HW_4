# Facts for the report (raw notes, not the report)

The report itself (`report.md`) must be written by you: the course rules forbid AI-written reports.
These are only the facts, numbers and file names to use. Numbers marked TBD will be filled in once the runs finish.

## Setup
- Hardware: local RTX 5060 8 GB (Windows). Kaggle kernels had no GPU and no internet on this account.
- All models loaded in 4-bit NF4 (bitsandbytes, bf16 compute): bf16 weights (8.6 GB) do not fit in 8 GB.
- Validation: fixed, skill-stratified 300 rows of train.csv (seed 42), `data/val_ids.txt`; the remaining
  1,226 rows are the "train part". All comparisons use this split. Test rows were never used for any choice.
- Greedy decoding, max 768 new tokens, batched HF `generate`.
- Answer formatting (`src/common.py:canonical`): integer / decimal with dot / reduced a/b. Notation rule
  found in train.csv: a non-integer answer is a decimal if the statement contains a decimal number,
  otherwise a fraction (926 : 1000 → 463/500, 1,012 : 1000 → 0.001012). The rule reproduces all 1,526 train
  answers (0 mismatches). It only chooses notation, never the value.

## Prompting strategies (`src/prompts.py`), validation accuracy, 300 problems

| Strategy | MamayLM | Gemma-3 |
|---|---|---|
| direct (answer only) | 71.0 | 66.3 |
| zero-shot CoT (Ukrainian, step by step, "Відповідь: <число>") | 75.3 | 76.3 |
| few-shot (3 same-skill train examples, answer + intermediate steps) | 73.3 | 78.7 |
| PoT / tool use (model writes Python, we execute it) | 85.3 | 85.0 |
| Qwen3-4B teacher, PoT (reference only, not allowed for submission) | 93.0 | |

- CoT is below the organisers' reference (84.3 / 81.1) — likely the 4-bit quantisation; typical CoT errors are
  arithmetic slips: 200×87+4×87 → 17 728 instead of 17 748; 773 − 205 → 768; GCD(112, 42) → 112.
- Few-shot with only answer+steps makes the model answer briefly (MamayLM few-shot took 1.4 min vs 9.6 for CoT),
  so it behaves almost like direct answering.
- Per-skill (results/per_skill.csv, images/per_skill_heatmap.png): PoT fixes multi-digit arithmetic
  (N-MUL-MULTI 25 % CoT → 100 % PoT, N-ADD-MULTI 33 → 100, N-GCD 50 → 100), but is worse on decimals
  (D-SUB 8 %, D-ADD 46 %) and rounding (N-ROUND 58 %), where direct answering is better (D-ADD 100 %, N-ROUND 83 %).
  Even Qwen PoT has N-ROUND 33 %: Python's round() is banker's rounding, not the school rule.
- Error categories (results/summary.csv): wrong answers that equal one of the dataset's typical_errors values
  (known misconceptions): e.g. 19 of Gemma-direct's 101 errors, 6 of MamayLM-PoT's 44.

## Failed attempts / problems and fixes (all measured on the same split)
1. Code runner bug: the model writes `Fraction(5.7)` (binary float → 5.7000000000000001776…) and `int(...)`.
   Fix in the executor: `Fraction(float)` and `Fraction("5,7")` are read as exact decimals. MamayLM PoT
   83.7 → 85.3 % by re-scoring the same generations (`scripts/rescore.py`). Prompt also told not to use int().
2. Windows silently spills GPU memory into system RAM instead of raising OOM → generation 4–10× slower
   (221 s per batch). Fix: cap PyTorch's allocator, real OOM → split the batch; resume cache on disk.
3. LoRA training first ran at 38 s/step with 8.6 GB spilled to RAM: the 262k-token vocabulary makes logits
   for batch 4 × 768 ≈ 3 GB (+ grads), and `prepare_model_for_kbit_training` upcasts the embedding to fp32.
   Fix: batch 1 × grad-accum 16, no fp32 upcast → 10 s/step, 25 min for 2 epochs.
4. Windows Update rebooted the PC at 04:30; the pipeline resumed from the on-disk caches.

## Fine-tuning (distillation from Qwen3-4B), `scripts/teacher_generate.py`, `scripts/train_lora.py`
- Teacher: Qwen3-4B (no thinking), same PoT prompt. Kept only solutions whose executed answer equals gold:
  greedy 1,152 / 1,226, after ≤2 sampled retries 1,199 / 1,226 (97.8 %).
- QLoRA on MamayLM: r 16, alpha 32, dropout 0.05, all attn+MLP projections of the LM (29.8 M params, 0.69 %),
  2 epochs, lr 2e-4 cosine, eff. batch 16, max len 768, loss on answer tokens only, train loss 0.196.
- **MamayLM + LoRA, PoT: 98.0 % on validation** (base PoT 85.3 %, teacher 93.0 %). The student beats the teacher
  because it is trained only on verified solutions. Remaining 6 errors: 4 × N-ROUND (ceil instead of
  round / hand-written numbers), 1 × U-MASS (3 kg + 442 g added without ×1000), 1 × U-LEN (dm→m ÷100).
- Kaggle public LB: **0.98689** (`results/submissions/mamay_lora_pot.csv`, submitted 2026-12-12 00:55).
- Published: https://huggingface.co/KOTAYE/MamayLM-4B-uk-math5-pot-lora

## Bonus: synthetic data (`scripts/make_synthetic.py`)
- New problems made by my code: each train-part statement re-written with random numbers of the same shape;
  3 variants for the skills weakest on validation, 1 for the rest → 2,212 problems. No answers computed by code.
- Answers by the teacher; a problem is kept only if (a) the PoT answer is "school-like" (integer, ≤4 decimals,
  fractions only in fraction skills): 1,684 / 2,212, and (b) an independent teacher CoT answer agrees: 1,395 / 2,212 kept.
- LoRA on train part + synthetic: 98.33 % on validation (vs 98.0 %), 0 unparsed.

## Final model
- Same recipe retrained on all of train.csv (train part + 279 verified teacher solutions for validation rows)
  together with the 1,395 synthetic problems (360 steps, ~61 min). Can't be validated (no held-out rows left).
  Test: 3 unparsed answers; public LB 0.98314.
- Self-consistency (5 sampled programs, majority vote): not run — out of time (PC rebooted by Windows Update twice, power cut at 18:00).

## Kaggle public LB
- mamay_lora_pot (LoRA, train part): 0.98689
- mamay_lorasyn_pot (LoRA, train part + synthetic): 0.98127 (val 98.33 %; difference within noise)
- mamay_full_pot (LoRA, all train.csv + synthetic): 0.98314

## Final Kaggle submissions to select
- mamay_lora_pot.csv (best public score, validated 98.0 %)
- mamay_full_pot.csv (most training data) — or mamay_lorasyn_pot.csv (best validation 98.33 %)

## Reproduce
```
python scripts/make_split.py
bash scripts/pipeline.sh        # prompting comparison, teacher data, LoRA, first submission, synthetic LoRA
bash scripts/pipeline_final.sh  # final adapters and submissions, self-consistency
python scripts/analyze.py       # tables + figures
```
Models are cached in D:/hf_cache (HF_HOME); Gemma requires accepting its licence on Hugging Face.
