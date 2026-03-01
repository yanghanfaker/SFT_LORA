# -*- coding: utf-8 -*-
"""
MVL105 QLoRA Fine-tuning Script
Uses shared config and utilities for consistency.
"""
import torch
from datasets import Dataset
from transformers import TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

from config import (
    MODEL_ID,
    OUTPUT_DIR,
    LORA_R,
    LORA_ALPHA,
    LORA_TARGET_MODULES,
    DEFAULT_TRAINING_CONFIG,
)
from utils import load_model_and_tokenizer, format_qwen_prompt


def main():
    # 1. Load model and tokenizer
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(MODEL_ID)

    # 2. Load training data (replace with actual data loading)
    data = [
        {"instruction": "MVL105 芯片的主要用途是什么？", "output": "工业控制数据采集。"},
        {"instruction": "MVL105 I2C 地址是多少？", "output": "0x4A。"},
    ]
    dataset = Dataset.from_list(data)

    # 3. LoRA configuration
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 4. Formatting function
    def formatting_func(example):
        return format_qwen_prompt(
            example["instruction"],
            example["output"]
        )

    # 5. Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        **DEFAULT_TRAINING_CONFIG,
        report_to="none",
        remove_unused_columns=False,
    )

    # 6. Initialize trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        formatting_func=formatting_func,
        args=training_args,
    )

    print("Starting training...")
    trainer.train()
    print("Training complete!")


if __name__ == "__main__":
    main()
