# -*- coding: utf-8 -*-
"""
MVL105 Inference Script
Loads base model + LoRA adapter and runs inference.
"""
import torch
from transformers import TextStreamer

from config import MODEL_ID, DEFAULT_LORA_PATH, DEFAULT_GENERATION_CONFIG
from utils import load_model_and_tokenizer, format_qwen_prompt, get_device, merge_lora_model


def main():
    # 1. Configuration
    base_model_path = MODEL_ID
    lora_path = DEFAULT_LORA_PATH
    question = "MVL105 的 I2C 地址是多少？请详细说明读取流程和注意事项。"

    # 2. Load model and tokenizer
    print("Loading model and LoRA adapter...")
    model, tokenizer = load_model_and_tokenizer(
        model_path=base_model_path,
        lora_path=lora_path,
    )

    # Optional: Merge LoRA for faster inference
    # model = merge_lora_model(model)

    # 3. Prepare prompt
    prompt = format_qwen_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(get_device())

    # 4. Stream output
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    print("\n--- Model Response ---")
    with torch.no_grad():
        model.generate(
            **inputs,
            **DEFAULT_GENERATION_CONFIG,
            eos_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )


if __name__ == "__main__":
    main()
