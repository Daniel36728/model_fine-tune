#!/usr/bin/env python3
"""
single_file_finetune.py
Fine-tunes causal LLMs using LoRA/QLoRA via Hugging Face ecosystem.
Dependencies: pip install transformers peft trl datasets bitsandbytes accelerate torch
"""
import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune an open-source LLM")
    p.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--dataset", type=str, default="yahma/alpaca-cleaned")
    p.add_argument("--out_dir", type=str, default="./ft_model")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--qlora", action="store_true", help="Use 4-bit quantization")
    return p.parse_args()

def prepare_dataset(name, tokenizer, max_len):
    ds = load_dataset(name, split="train")
    def fmt(ex):
        if "text" in ex: return {"text": ex["text"]}
        inp = ex.get("input", "")
        prompt = f"### Instruction:\n{ex['instruction']}\n\n### Input:\n{inp}\n\n### Output:\n{ex['output']}"
        return {"text": prompt}
    return ds.map(fmt, remove_columns=ds.column_names)

def load_model_tokenizer(name, use_qlora):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    ) if use_qlora else None

    mdl = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    )
    return mdl, tok

def apply_peft(mdl):
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM"
    )
    mdl = prepare_model_for_kbit_training(mdl) if hasattr(mdl, "quantization_config") else mdl
    return get_peft_model(mdl, cfg)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model, tokenizer = load_model_tokenizer(args.model, args.qlora)
    dataset = prepare_dataset(args.dataset, tokenizer, args.max_len)

    train_args = TrainingArguments(
        output_dir=args.out_dir, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=4,
        learning_rate=args.lr, bf16=args.qlora, fp16=not args.qlora,
        logging_steps=10, save_strategy="epoch", save_total_limit=2,
        gradient_checkpointing=True, optim="paged_adamw_8bit", report_to="none"
    )

    trainer = SFTTrainer(
        model=apply_peft(model), train_dataset=dataset,
        tokenizer=tokenizer, args=train_args,
        dataset_text_field="text", max_seq_length=args.max_len
    )

    print("🚀 Training started...")
    trainer.train()
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"✅ Saved to {args.out_dir}")

if __name__ == "__main__":
    main()
