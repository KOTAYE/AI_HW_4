"""QLoRA SFT of MamayLM (or Gemma) on verified teacher PoT solutions.

  python scripts/train_lora.py --data data/teacher_train.jsonl --out models/lora_mamay
  python scripts/train_lora.py --data data/teacher_train.jsonl data/teacher_synth.jsonl --out models/lora_mamay_syn
The prompt is exactly the PoT prompt used at inference; loss is computed only on the assistant tokens.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import MODELS  # noqa: E402
from src.prompts import pot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mamay")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=768)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments)

    path = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(path)
    free, total = torch.cuda.mem_get_info()  # fail with OOM instead of spilling into system RAM (Windows)
    torch.cuda.set_per_process_memory_fraction((free - 400 * 2**20) / total)
    rows = [json.loads(l) for f in args.data for l in open(f, encoding="utf-8")]
    random.Random(0).shuffle(rows)

    feats = []
    for r in rows:
        prompt = tok.apply_chat_template(pot(r), add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["solution"] + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
        feats.append({"input_ids": ids, "labels": labels})
    print(f"{len(feats)} training examples from {args.data}", flush=True)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        ids = torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch])
        lab = torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])
        att = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])
        return {"input_ids": ids, "labels": lab, "attention_mask": att, "token_type_ids": torch.zeros_like(ids)}

    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"]))
    # No prepare_model_for_kbit_training: it upcasts the 262k-token embedding matrix to fp32 (+1.3 GB).
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out + "_ckpt", num_train_epochs=args.epochs, per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, logging_steps=10, save_strategy="no", bf16=True, report_to=[],
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, dataloader_num_workers=0, optim="paged_adamw_8bit", seed=0)
    Trainer(model=model, args=targs, train_dataset=feats, data_collator=collate).train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
