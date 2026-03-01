# -*- coding: utf-8 -*-
"""
Shared configuration for MVL105 Qwen fine-tuning project.
Centralizes model paths, paths, and hyperparameters.
"""

# ================= Model Configuration =================
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DEVICE = "cuda"

# ================= Path Configuration =================
PROJECT_DIR = "./"
OUTPUT_DIR = "./mvl105_qlora_result"
DEFAULT_LORA_PATH = f"{OUTPUT_DIR}/checkpoint-2"

# ================= PDF Processing =================
PDF_PATH = "mvl105_manual.pdf"
OUTPUT_JSONL = "mvl105_train_data.jsonl"
CHUNK_SIZE = 800  # Characters per text chunk

# ================= LoRA Configuration =================
LORA_R = 8
LORA_ALPHA = 16
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# ================= Generation Configuration =================
DEFAULT_GENERATION_CONFIG = {
    "max_new_tokens": 1024,
    "temperature": 0.3,
    "do_sample": True,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}

# ================= Training Configuration =================
DEFAULT_TRAINING_CONFIG = {
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,  # Effective batch size = 8
    "num_train_epochs": 1,
    "logging_steps": 1,
    "bf16": True,
    "gradient_checkpointing": True,  # Save VRAM
}
