import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

# 1. 配置与模型加载
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
output_dir = "./mvl105_qlora_result"

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# 2. 简易数据准备
data = [
    {"instruction": "MVL105 芯片的主要用途是什么？", "output": "工业控制数据采集。"},
    {"instruction": "MVL105 I2C 地址是多少？", "output": "0x4A。"}
]
dataset = Dataset.from_list(data)

# 3. LoRA 配置
peft_config = LoraConfig(
    r=8, # 稍微调小一点，确保绝对稳定
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

# 4. 格式化函数 (符合 Qwen 对话模版)
def formatting_prompts_func(example):
    # 注意：新版 TRL 的 formatting_func 有时处理的是单个样本而不是 list
    return f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"

# 5. 极简训练参数
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1, # 极简配置
    bf16=True,
    logging_steps=1,
    num_train_epochs=1,
    report_to="none",
    remove_unused_columns=False # 关键：防止自定义字段被删
)

# 6. 启动训练器 (删除了所有争议参数)
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    args=training_args,
    # 不再传 max_seq_length，让它默认或自动处理
)

print("🚀 正在启动 4070 硬件加速训练...")
trainer.train()