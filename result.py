import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from peft import PeftModel

# 1. 路径设置
base_model_path = "Qwen/Qwen2.5-1.5B-Instruct"
lora_path = r"E:\llm-project\mvl105_qlora_result\checkpoint-2"

# 2. 加载模型与分词器
print("正在加载...")
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

# 3. 挂载 LoRA 权重
model = PeftModel.from_pretrained(model, lora_path)
model.eval() # 切换到推理模式

# 4. 准备提问
question = "MVL105 的 I2C 地址是多少？请详细说明读取流程和注意事项。"
prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# 5. 设置流式传输器（直接打印到控制台）
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

print("\n--- 模型回答 ---")
# 6. 生成长文本
with torch.no_grad():
    model.generate(
        **inputs,
        max_new_tokens=1024,      # 🚀 这里加长输出，支持到 1024 tokens
        streamer=streamer,        # 🚀 开启流式显示，边跑边看
        do_sample=True,           # 允许采样
        temperature=0.3,          # 调低温度：芯片场景需要严谨，不能乱编
        top_p=0.9,                # 核心采样概率
        repetition_penalty=1.1,   # 🚀 惩罚重复：防止模型长文本时“复读”
        eos_token_id=tokenizer.eos_token_id
    )