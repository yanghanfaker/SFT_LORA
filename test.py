import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)

# 直接加载，不使用 quantization_config
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16, # 4070 硬件支持 BF16，性能极佳
    device_map="auto",
    attn_implementation="sdpa"  # 保持这个加速开启
)

print("✅ 模型加载成功！当前不使用 bitsandbytes，显存占用约 3GB。")