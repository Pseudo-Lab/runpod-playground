"""표준어로 답하는 소형 LLM을 부산 사투리로 LoRA 파인튜닝한다.

Trainer 없이 PyTorch 학습 루프를 그대로 보여 주는 것이 목적이다.
기본값은 PyTorch Day Korea 2026 데모와 같다.

    python train.py
    python train.py --epochs 4 --out busan-lora-e4 --report results-e4.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = [
    "GPU가 딥러닝에 왜 필요해?",
    "파이썬에서 리스트는 뭐야?",
]
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--data", default=str(HERE / "busan.jsonl"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--question", action="append", help="학습 전후에 물어볼 질문 (여러 번 지정 가능)")
    p.add_argument("--out", default="busan-lora", help="LoRA 어댑터 저장 폴더")
    p.add_argument("--report", default="results.json", help="loss 기록과 학습 전후 답변을 저장할 JSON")
    return p.parse_args()


def main():
    args = parse_args()
    questions = args.question or DEFAULT_QUESTIONS
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU가 필요합니다. Runpod Pod에서 실행하세요.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)

    def prompt_text(question):
        # Qwen3의 생각 모드를 끄고 바로 답하게 한다.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @torch.no_grad()
    def ask(question):
        model.eval()
        inputs = tokenizer(prompt_text(question), return_tensors="pt").to(device)
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    before = {q: ask(q) for q in questions}
    for q, a in before.items():
        print(f"[BEFORE] {q}\n  {a}\n", flush=True)

    # 모델 전체가 아니라 attention·MLP 투영층 옆에 붙는 작은 LoRA 가중치만 학습한다.
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.1,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    examples = []
    for row in rows:
        prompt = tokenizer(prompt_text(row["q"]), add_special_tokens=False).input_ids
        answer = tokenizer(row["a"] + "<|im_end|>\n", add_special_tokens=False).input_ids
        # 질문 부분은 -100으로 가려 loss에서 빼고, 답변 토큰만 학습한다.
        examples.append((prompt + answer, [-100] * len(prompt) + answer))

    def batches():
        order = random.sample(examples, len(examples))
        pad = tokenizer.pad_token_id
        for i in range(0, len(order), args.batch_size):
            chunk = order[i:i + args.batch_size]
            width = max(len(ids) for ids, _ in chunk)
            yield {
                "input_ids": torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in chunk], device=device),
                "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in chunk], device=device),
                "labels": torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in chunk], device=device),
            }

    steps_per_epoch = (len(examples) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.2)

    history = []
    step = 0
    torch.cuda.synchronize()
    start = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        for batch in batches():
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            history.append([step, round(loss.item(), 4), round(time.time() - start, 2)])
            if step == 1 or step % 8 == 0:
                print(f"epoch {epoch:02d}/{args.epochs} step {step:03d}/{total_steps} loss {loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    train_seconds = time.time() - start

    after = {q: ask(q) for q in questions}
    for q, a in after.items():
        print(f"[AFTER] {q}\n  {a}\n", flush=True)

    model.save_pretrained(args.out)
    report = {
        "model": args.model,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "config": {
            "examples": len(examples),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "rank": args.rank,
            "alpha": args.alpha,
            "seed": args.seed,
        },
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "history_columns": ["step", "loss", "seconds"],
        "history": history,
        "before": before,
        "after": after,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"DONE train_seconds={train_seconds:.1f} loss {history[0][1]:.2f} -> {history[-1][1]:.2f} adapter={args.out}", flush=True)


if __name__ == "__main__":
    main()
