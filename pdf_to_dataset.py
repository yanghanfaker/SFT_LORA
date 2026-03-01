# -*- coding: utf-8 -*-
"""
PDF to Training Dataset Generator
Extracts text from PDF and generates QA pairs using Qwen model.
"""
import json
import fitz  # PyMuPDF
import torch
from tqdm import tqdm

from config import (
    MODEL_ID,
    PDF_PATH,
    OUTPUT_JSONL,
    CHUNK_SIZE,
    DEFAULT_GENERATION_CONFIG,
)
from utils import (
    load_model_and_tokenizer,
    format_qwen_prompt,
    extract_jsonl_from_response,
    ensure_file_exists,
    get_device,
)


def get_pdf_content(path: str) -> str:
    """
    Extract all text from PDF file.

    Args:
        path: Path to PDF file

    Returns:
        Concatenated text from all pages
    """
    ensure_file_exists(path)

    doc = fitz.open(path)
    # Use list comprehension + join for efficient string building
    pages_text = [page.get_text() for page in doc]
    doc.close()
    return "".join(pages_text)


def generate_qa_batch(text_chunks: list, model, tokenizer, device: str):
    """
    Generate QA pairs for multiple chunks in a batch.

    Args:
        text_chunks: List of text chunks
        model: Language model
        tokenizer: Tokenizer
        device: Device to run on

    Returns:
        List of generated QA responses
    """
    responses = []

    for chunk in tqdm(text_chunks, desc="Generating QA pairs"):
        prompt = f"""你现在是一名资深嵌入式工程师。请根据下面这段 MVL105 芯片手册的内容，生成 3 到 5 个高质量的问答对。
要求：
1. 涉及具体的参数、寄存器地址、位定义或操作流程。
2. 格式必须是严格的 JSONL 格式，每一行如下：
{{"instruction": "问题", "output": "答案"}}

手册内容：
{chunk}
"""
        input_text = format_qwen_prompt(prompt)
        inputs = tokenizer(input_text, return_tensors="pt").to(device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=DEFAULT_GENERATION_CONFIG["max_new_tokens"],
            temperature=DEFAULT_GENERATION_CONFIG["temperature"],
            do_sample=DEFAULT_GENERATION_CONFIG["do_sample"],
        )

        # Extract response after "assistant" token
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()

        responses.append(response)

    return responses


def main():
    # 1. Load model
    print("Loading model...")
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(MODEL_ID)

    # 2. Extract PDF content
    print(f"Reading PDF: {PDF_PATH}...")
    full_content = get_pdf_content(PDF_PATH)

    # 3. Split into chunks
    chunks = [full_content[i:i + CHUNK_SIZE]
              for i in range(0, len(full_content), CHUNK_SIZE)]
    print(f"Created {len(chunks)} chunks")

    # 4. Generate QA pairs
    print(f"Generating QA pairs for {len(chunks)} chunks...")
    qa_responses = generate_qa_batch(chunks, model, tokenizer, device)

    # 5. Write to JSONL file
    print(f"Writing to {OUTPUT_JSONL}...")
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for response in qa_responses:
            # Use proper JSON parsing instead of string matching
            qa_pairs = extract_jsonl_from_response(response)
            for qa in qa_pairs:
                f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    print(f"Done! Dataset saved to: {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
