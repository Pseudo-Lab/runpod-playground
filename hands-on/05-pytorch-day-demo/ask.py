"""저장한 LoRA 어댑터를 붙여 질문한다.

    python ask.py "주말에 뭐 하면 좋을까?"
    python ask.py --adapter busan-lora-e4 "라면 맛있게 끓이는 법"
    python ask.py --base "주말에 뭐 하면 좋을까?"   # 어댑터 없이 원래 모델로
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="+")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter", default="busan-lora")
    p.add_argument("--base", action="store_true", help="어댑터를 붙이지 않고 원래 모델로 답한다")
    p.add_argument("--max-new-tokens", type=int, default=120)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    if not args.base:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    for question in args.question:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
            )
        answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Q. {question}\nA. {answer}\n")


if __name__ == "__main__":
    main()
