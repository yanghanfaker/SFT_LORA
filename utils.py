# -*- coding: utf-8 -*-
"""
Shared utilities for MVL105 Qwen fine-tuning project.
"""
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_ID, DEFAULT_DEVICE


def get_device():
    """Returns the best available device."""
    return DEFAULT_DEVICE if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(
    model_path: str = MODEL_ID,
    lora_path: str = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
):
    """
    Load model and tokenizer with consistent parameters.

    Args:
        model_path: Path to model or HuggingFace model ID
        lora_path: Optional path to LoRA adapter
        torch_dtype: Data type for model weights
        device_map: Device mapping strategy

    Returns:
        Tuple of (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    # Load LoRA adapter if provided
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        model.eval()

    return model, tokenizer


def merge_lora_model(model):
    """Merge LoRA weights into base model for faster inference."""
    from peft import PeftModel
    if isinstance(model, PeftModel):
        return model.merge_and_unload()
    return model


def format_qwen_prompt(prompt: str, response: str = None) -> str:
    """
    Format prompt using Qwen chat template.

    Args:
        prompt: User prompt
        response: Optional assistant response

    Returns:
        Formatted prompt string
    """
    if response:
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def extract_jsonl_from_response(response: str) -> list:
    """
    Extract valid JSONL entries from model response.

    Args:
        response: Raw model output string

    Returns:
        List of valid JSON objects
    """
    results = []
    for line in response.split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            # Try to parse as JSON
            data = json.loads(line)
            if "instruction" in data and "output" in data:
                results.append(data)
        except json.JSONDecodeError:
            continue
    return results


def ensure_file_exists(path: str) -> None:
    """
    Check if file exists, raise FileNotFoundError if not.

    Args:
        path: Path to file
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
