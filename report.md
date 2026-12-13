---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Viktor Syrotiuk
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Task and setup

The task is to solve Ukrainian grade-5 math word problems with a small open LLM. The answer is one number, and the metric is exact match.

- Models: MamayLM-Gemma-3-4B-IT (a Ukrainian fine-tune of Gemma 3) and `google/gemma-3-4b-it`. Qwen3-4B was used only as a teacher for fine-tuning.
- GPU: one RTX 5060 with 8 GB. The bf16 weights are 8.6 GB and do not fit, so all models are loaded in 4-bit NF4. Decoding is greedy.
- Validation: 300 rows of `train.csv`, stratified by skill (`data/val_ids.txt`). The other 1,226 rows are the "train part". All numbers below are on these 300 problems.
- Answer format (`src/common.py:canonical`): an integer, a decimal with a dot, or a reduced fraction a/b. I found a rule in `train.csv`: a non-integer answer is a decimal if the problem has a decimal number in it, otherwise a fraction. It matches all 1,526 train answers and only chooses the notation, never the value.

## 2. Prompting

Code: `src/prompts.py`. Validation accuracy, %:

| Strategy | MamayLM | Gemma-3 |
|---|---|---|
| Direct (answer only) | 71.0 | 66.3 |
| Zero-shot CoT (step by step, in Ukrainian) | 75.3 | 76.3 |
| Few-shot (3 train examples of the same skill) | 73.3 | 78.7 |
| PoT (the model writes Python, I run it) | 85.3 | 85.0 |

- PoT is the best for both models, 6-19 points above the other strategies. In CoT most errors are arithmetic slips, like 200*87 + 4*87 = 17,728 instead of 17,748. In PoT the model only writes the expression and Python does the arithmetic. For MamayLM, multi-digit multiplication goes from 25% (CoT) to 100% (PoT).
- Few-shot is close to direct. My examples had only short steps, so the model also answered briefly.
- PoT is weak on decimals and rounding: D-SUB 8%, D-ADD 45%, N-ROUND 58% for MamayLM PoT, while direct answering gets D-ADD 100% and N-ROUND 83%. On decimals the model computes the right value and then breaks it: it drops the fractional part with `int(...)` (15.2 -> 15) or takes only `.numerator` (17.83 -> 1783). On N-ROUND all 5 errors of MamayLM PoT use `math.ceil` (5000 -> 6000). Qwen has only 33% on N-ROUND. In 5 of its 8 errors there is no answer: once it calls `math.round(...)`, which does not exist in Python, three times it calls `Decimal` methods (`.quantize`, `.to_integral_value`) on a `Fraction`, and once the generation loops and never reaches the code. The other 3 are wrong answers: one divides by 1000 with `//` and does not multiply back (38000 -> 38), one uses `ceil`, and one is just a wrong number. Another risk is that Python's `round()` is banker's rounding (`round(2.5) = 2`), not the school rule.

## 3. Failed attempts and fixes

1. The model often wrote `Fraction(5.7)`, which makes a fraction from the binary float (5.7000000000000001776). I changed the code runner so that `Fraction(float)` and `Fraction("5,7")` are read as exact decimals. Re-scoring the same generations gave 83.7% -> 85.3% for MamayLM PoT.
2. On Windows, GPU memory silently went into system RAM instead of an out-of-memory error, and generation became 4-10 times slower. I capped the PyTorch allocator, so a real OOM happens and the batch is split. Results are cached on disk, which also helped when Windows Update rebooted the PC at night.
3. LoRA training first took 38 s per step. Because of the 262k-token vocabulary, the logits for batch 4 x 768 take about 3 GB, and `prepare_model_for_kbit_training` also converts the embedding to fp32. With batch 1, 16 gradient accumulation steps and no fp32 conversion it became 10 s per step.

## 4. Fine-tuning (distillation)

Code: `scripts/teacher_generate.py`, `scripts/train_lora.py`.

- Teacher data. Qwen3-4B gets 93.0% with the same PoT prompt. I ran it on the train part and kept a solution only if its executed answer equals the gold answer. With greedy decoding and up to 2 sampled retries, 1,199 of 1,226 solutions were verified.
- QLoRA on MamayLM: LoRA r = 16, alpha = 32, dropout 0.05, on all attention and MLP projections (29.8M parameters). 2 epochs, lr 2e-4 cosine, effective batch 16, loss only on the answer tokens, 25 min.
- Result: 98.0% on validation (base PoT 85.3%). The student is better than the teacher (93.0%), because it saw only the teacher's correct programs and did not learn its mistakes.
- 6 errors are left: 4 in N-ROUND (two with `round()`, one with `ceil`, one with a number written by hand), 1 in U-MASS (3 kg + 442 g added without *1000), 1 in U-LEN (dm to m divided by 100).
- The adapter is on Hugging Face: [KOTAYE/MamayLM-4B-uk-math5-pot-lora](https://huggingface.co/KOTAYE/MamayLM-4B-uk-math5-pot-lora).

## 5. Bonus: synthetic data

Code: `scripts/make_synthetic.py`. My code takes a train-part problem and replaces its numbers with random numbers of the same shape (3 variants for the weakest skills, 1 for the rest). This gave 2,212 problems. The teacher solves them with PoT. A problem is kept only if the answer looks like a school answer (1,684 left) and a separate teacher CoT answer agrees (1,395 left).

LoRA on train part + synthetic gives 98.33% on validation (98.0% without). N-ROUND went from 67% to 92%, but P-PCT dropped from 100% to 73%, so in total it is 1 problem out of 300, within noise.

## 6. Final model and Kaggle

| Submission | val | Kaggle public |
|---|---|---|
| LoRA, train part | 98.0 | 0.98689 |
| LoRA, train part + synthetic | 98.33 | 0.98127 |
| LoRA, all `train.csv` + synthetic | – | 0.98314 |

The last model is trained on all of `train.csv` (with 279 verified teacher solutions for the validation rows) and the synthetic problems, so I could check it only on Kaggle. The differences on public are about 0.005, which is close to noise. For the final submissions I chose `mamay_lora_pot.csv` (best public, validated at 98.0%) and `mamay_full_pot.csv` (most training data). I did not have time for self-consistency (majority vote over 5 sampled programs), because the PC was rebooted twice by Windows Update and there was a power cut.

## 7. Conclusions

1. Letting Python do the arithmetic (PoT) gives about +10 points over CoT, but the model can still break the answer in code (`int`, `ceil`).
2. The code runner matters too: one `Fraction(float)` fix gave +1.6 points.
3. Distillation with only verified solutions makes the 4B student better than its teacher: 98.0% vs 93.0%.
4. Synthetic data helps on rounding, but the total gain is small.

Code: `src/` (prompts, code runner, answer format), `scripts/` (prompting runs, teacher data, LoRA, synthetic data, analysis). All runs in order are in `scripts/pipeline.sh` and `scripts/pipeline_final.sh`.

## Appendix

### A. Accuracy of all runs

![Validation accuracy by run](images/accuracy_by_run.png)

| Run | Accuracy, % | No answer | Wrong (typical error) | Wrong (other) |
|---|---|---|---|---|
| MamayLM direct | 71.0 | 0 | 7 | 80 |
| MamayLM CoT | 75.3 | 0 | 5 | 69 |
| MamayLM few-shot | 73.3 | 0 | 3 | 77 |
| MamayLM PoT | 85.3 | 3 | 6 | 35 |
| Gemma direct | 66.3 | 0 | 19 | 82 |
| Gemma CoT | 76.3 | 0 | 9 | 62 |
| Gemma few-shot | 78.7 | 0 | 9 | 55 |
| Gemma PoT | 85.0 | 14 | 4 | 27 |
| Qwen3-4B PoT (teacher) | 93.0 | 8 | 4 | 9 |
| MamayLM + LoRA, PoT | 98.0 | 0 | 3 | 3 |
| MamayLM + LoRA + synthetic, PoT | 98.33 | 0 | 3 | 2 |

"Typical error" means the wrong answer is equal to one of the known mistakes listed in the dataset (`typical_errors`).

### B. Accuracy per skill

![Accuracy per skill](images/per_skill_heatmap.png)

Accuracy in %. M = MamayLM, G = Gemma-3, few = few-shot, syn = synthetic data.

| Skill | M direct | M CoT | M few | M PoT | G direct | G CoT | G few | G PoT | Qwen PoT | M+LoRA | M+LoRA+syn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AVG | 8 | 92 | 67 | 100 | 0 | 83 | 58 | 100 | 100 | 100 | 100 |
| D-ADD | 100 | 36 | 100 | 45 | 100 | 55 | 64 | 91 | 100 | 100 | 100 |
| D-MUL10 | 100 | 92 | 100 | 50 | 100 | 83 | 92 | 92 | 100 | 100 | 100 |
| D-SUB | 92 | 50 | 0 | 8 | 100 | 42 | 67 | 75 | 100 | 100 | 100 |
| EQ-ADD-SUB | 100 | 100 | 100 | 100 | 100 | 100 | 92 | 83 | 100 | 100 | 100 |
| EQ-MUL | 100 | 100 | 91 | 73 | 100 | 73 | 100 | 91 | 100 | 100 | 100 |
| F-MIXED | 71 | 100 | 86 | 86 | 71 | 86 | 100 | 71 | 100 | 100 | 100 |
| F-REDUCE | 45 | 73 | 82 | 82 | 27 | 64 | 91 | 82 | 100 | 100 | 100 |
| G-AREA | 100 | 100 | 100 | 100 | 100 | 100 | 67 | 67 | 100 | 100 | 100 |
| G-PERIM | 100 | 100 | 100 | 100 | 67 | 100 | 100 | 100 | 100 | 100 | 100 |
| G-VOL | 100 | 100 | 100 | 88 | 88 | 100 | 100 | 100 | 100 | 100 | 100 |
| MOTION | 75 | 100 | 83 | 100 | 83 | 100 | 100 | 75 | 83 | 100 | 100 |
| N-ADD-MULTI | 92 | 33 | 100 | 100 | 100 | 50 | 92 | 100 | 92 | 100 | 100 |
| N-DIV-MULTI | 100 | 45 | 100 | 91 | 100 | 82 | 91 | 100 | 100 | 100 | 100 |
| N-DIVREM | 91 | 64 | 82 | 91 | 100 | 55 | 82 | 91 | 64 | 100 | 100 |
| N-DIVTEST | 8 | 75 | 17 | 100 | 0 | 50 | 17 | 100 | 100 | 100 | 100 |
| N-GCD | 70 | 50 | 90 | 100 | 60 | 80 | 90 | 50 | 100 | 100 | 100 |
| N-LCM | 63 | 63 | 63 | 100 | 88 | 75 | 88 | 50 | 88 | 100 | 100 |
| N-MUL-MULTI | 50 | 25 | 0 | 100 | 50 | 100 | 42 | 100 | 100 | 100 | 100 |
| N-ORDER | 8 | 100 | 33 | 100 | 0 | 83 | 50 | 83 | 100 | 100 | 100 |
| N-POWER | 25 | 88 | 100 | 75 | 25 | 100 | 88 | 100 | 100 | 100 | 100 |
| N-ROUND | 83 | 33 | 83 | 58 | 17 | 50 | 50 | 33 | 33 | 67 | 92 |
| N-SUB-MULTI | 100 | 58 | 100 | 100 | 100 | 58 | 92 | 100 | 100 | 100 | 100 |
| P-PCT | 82 | 100 | 55 | 91 | 82 | 82 | 82 | 82 | 73 | 100 | 73 |
| U-LEN | 64 | 100 | 100 | 100 | 82 | 91 | 100 | 91 | 91 | 91 | 91 |
| U-MASS | 64 | 64 | 82 | 64 | 64 | 55 | 64 | 64 | 91 | 91 | 100 |
| U-TIME | 70 | 100 | 70 | 100 | 30 | 100 | 90 | 100 | 100 | 100 | 100 |
| WORD-1 | 100 | 100 | 91 | 100 | 82 | 82 | 91 | 91 | 100 | 100 | 100 |
| WORD-2 | 42 | 100 | 25 | 100 | 42 | 92 | 83 | 92 | 100 | 100 | 100 |
