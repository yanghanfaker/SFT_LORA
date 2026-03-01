import fitz  # PyMuPDF
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# =================配置区域=================
PDF_PATH = "mvl105_manual.pdf"  # 你的 PDF 文件名
OUTPUT_JSONL = "mvl105_train_data.jsonl"
MODEL_PATH = "Qwen/Qwen2.5-1.5B-Instruct"  # 使用你本地的模型名
CHUNK_SIZE = 800  # 每段文本的大小（字符数）
# ==========================================

# 1. 加载模型（复用你已经跑通的环境）
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto"
)


# 2. 提取 PDF 文本
def get_pdf_content(path):
    doc = fitz.open(path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text


# 3. 让模型生成 QA 对
def generate_qa_from_text(text_chunk):
    prompt = f"""你现在是一名资深嵌入式工程师。请根据下面这段 MVL105 芯片手册的内容，生成 3 到 5 个高质量的问答对。
要求：
1. 涉及具体的参数、寄存器地址、位定义或操作流程。
2. 格式必须是严格的 JSONL 格式，每一行如下：
{{"instruction": "问题", "output": "答案"}}

手册内容：
{text_chunk}
"""
    input_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

    outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.3)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).split("assistant")[-1].strip()
    return response


# 4. 执行主流程
print("📖 正在读取 PDF...")
full_content = get_pdf_content(PDF_PATH)
chunks = [full_content[i:i + CHUNK_SIZE] for i in range(0, len(full_content), CHUNK_SIZE)]

print(f"🤖 正在调用 Qwen 生成训练数据（预计生成 {len(chunks) * 3} 条）...")
with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
    for i, chunk in enumerate(chunks):
        print(f"处理进度: {i + 1}/{len(chunks)}")
        qa_block = generate_qa_from_text(chunk)
        # 简单清洗，确保写入文件的是合法的行
        for line in qa_block.split('\n'):
            if '{"instruction":' in line:
                f.write(line.strip() + "\n")

print(f"✅ 大功告成！数据集已保存至: {OUTPUT_JSONL}")