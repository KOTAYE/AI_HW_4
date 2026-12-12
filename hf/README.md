---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language: [uk]
license: gemma
tags: [lora, qlora, math, ukrainian, program-of-thought, distillation]
---

# MamayLM-4B · Ukrainian grade-5 math · PoT LoRA

LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)
trained for HW4 of the UCU AI 2026 course (Kaggle: *Ukrainian School Math with Small LLMs*).
Given a Ukrainian grade-5 word problem, the model writes a short **Python program** (program-of-thought) that
computes the answer into a variable `answer`; the program is executed and the value is formatted canonically.
Code: https://github.com/KOTAYE/AI_HW_4

## Training data
* **Problems:** the training part of the competition `train.csv` (1,226 problems; a fixed, skill-stratified
  validation split of 300 problems was held out, `data/val_ids.txt` in the repository).
* **Solutions (distillation):** written by the open model **Qwen/Qwen3-4B** (no thinking mode) with the same PoT
  prompt that is used at inference. A solution was kept only if its executed answer equals the reference answer
  (greedy decoding, then up to 2 sampled retries for failures): 1,199 / 1,226 verified solutions.
* No proprietary models and no test data were used.

## Training setup
QLoRA: base model in 4-bit NF4 (bitsandbytes, bf16 compute), LoRA r = 16, alpha = 32, dropout 0.05 on all
attention and MLP projections of the language model (29.8 M trainable parameters); 2 epochs, lr 2e-4 cosine,
batch 1 × 16 gradient accumulation, max length 768, loss on the answer tokens only. One RTX 5060 (8 GB), ~25 min.

## Results (validation split, 300 problems, exact match after canonical formatting)

| Model / prompting | Accuracy |
|---|---|
| MamayLM-4B, zero-shot chain-of-thought | 75.3 % |
| MamayLM-4B, zero-shot PoT (code executed) | 85.3 % |
| Qwen3-4B teacher, zero-shot PoT | 93.0 % |
| **MamayLM-4B + this adapter, PoT** | **98.0 %** |

Kaggle public leaderboard (test): 0.98689.

## Usage
```python
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
base = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4"))
model = PeftModel.from_pretrained(model, "KOTAYE/MamayLM-4B-uk-math5-pot-lora")
```
Use the PoT prompt from `src/prompts.py` and execute the returned code with `src/common.py:run_code`.
