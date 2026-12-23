"""Round 6 training answers: the served target (FP8 Kanana 8B) answers every built question.

  generate: one answer per question at temperature 0, like the load test  -> answers.jsonl
  export:   train.jsonl and val.jsonl in the conversation format speculators reads, plus
            test1.jsonl (evaluation set 1, questions only). Answers cut off by max_tokens, empty, or
            shorter than MIN_ANSWER_TOKENS are left out. With --train-size / --val-size the split keeps
            each (source, category, question length) group at its share and takes the shortest answers within each
            group, so the training answers sit closer to the evaluation answers in length.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from llm_serving_bench.config import load_config
from llm_serving_bench.eagle import client

ANSWER_TEMPERATURE = 0.0
ANSWER_MAX_TOKENS = 2048
MIN_ANSWER_TOKENS = 10  # "네, 알겠습니다." and the like come from malformed questions


def messages_for(row: dict[str, Any]) -> list[dict[str, str]]:
    messages = []
    if row.get("system_prompt"):
        messages.append({"role": "system", "content": row["system_prompt"]})
    messages.append({"role": "user", "content": row["question"]})
    return messages


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    api_key = os.environ.get("VLLM_API_KEY", "")
    if not api_key:
        raise SystemExit("Set VLLM_API_KEY.")
    model = config["model"]["name"]
    rows = [r for r in load_jsonl(Path(args.questions)) if r["split"] in ("train", "val")]

    def work(row: dict[str, Any]) -> dict[str, Any]:
        result = client.chat(args.base_url, api_key, model, messages_for(row), ANSWER_TEMPERATURE, ANSWER_MAX_TOKENS)
        return {"id": row["id"], "split": row["split"], "category": row["category"], "source": row["source"], **result}

    client.run_parallel(rows, work, Path(args.out), args.workers)
    return 0


def shortest_by_group(rows: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """`size` rows: each (source, category, question length) group keeps its share, shortest answers
    first within a group. Grouping by question length too keeps long questions, whose answers are long."""
    if size >= len(rows):
        return rows
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["category"], row.get("length", "")), []).append(row)
    quotas = {key: round(size * len(items) / len(rows)) for key, items in groups.items()}
    order = sorted(groups, key=lambda key: len(groups[key]), reverse=True)
    diff = size - sum(quotas.values())
    for key in order[: abs(diff)]:
        quotas[key] += 1 if diff > 0 else -1
    chosen = []
    for key, items in groups.items():
        items.sort(key=lambda r: (r["completion_tokens"], r["id"]))
        chosen += items[: quotas[key]]
    return sorted(chosen, key=lambda r: r["id"])


def cmd_export(args: argparse.Namespace) -> int:
    questions = {r["id"]: r for r in load_jsonl(Path(args.questions))}
    answers = {r["id"]: r for r in load_jsonl(Path(args.answers))}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    usable: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    with open(out_dir / "test1.jsonl", "w", encoding="utf-8") as f:
        for qid, row in sorted(questions.items()):
            split = row["split"]
            if split == "test1":
                f.write(json.dumps({"id": qid, "category": row["category"], "messages": messages_for(row)},
                                   ensure_ascii=False) + "\n")
                counts["test1"] += 1
                continue
            answer = answers.get(qid)
            if answer is None:
                counts[f"{split} missing answer"] += 1
            elif answer.get("finish_reason") != "stop" or not answer["content"].strip():
                counts[f"{split} cut off or empty"] += 1
            elif (answer.get("completion_tokens") or 0) < MIN_ANSWER_TOKENS:
                counts[f"{split} too short"] += 1
            else:
                usable[split].append({**row, "content": answer["content"],
                                      "completion_tokens": answer.get("completion_tokens") or 0})
    sizes = {"train": args.train_size, "val": args.val_size}
    for split, rows in usable.items():
        chosen = shortest_by_group(rows, sizes[split]) if sizes[split] else rows
        counts[split] = len(chosen)
        tokens = [r["completion_tokens"] for r in chosen]
        counts[f"{split} answer tokens mean"] = round(sum(tokens) / max(1, len(tokens)))
        counts[f"{split} answer tokens max"] = max(tokens, default=0)
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in chosen:
                conversation = messages_for(r) + [{"role": "assistant", "content": r["content"]}]
                f.write(json.dumps({"id": r["id"], "conversations": conversation}, ensure_ascii=False) + "\n")
    print(dict(counts))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--base-url", default="http://localhost:8000")
    gen.add_argument("--config", default="configs/experiment.toml")
    gen.add_argument("--questions", default="dataset/eagle/questions.jsonl")
    gen.add_argument("--workers", type=int, default=128)
    gen.add_argument("--out", default="dataset/eagle/answers.jsonl")
    exp = sub.add_parser("export")
    exp.add_argument("--questions", default="dataset/eagle/questions.jsonl")
    exp.add_argument("--answers", default="dataset/eagle/answers.jsonl")
    exp.add_argument("--out-dir", default="dataset/eagle/train")
    exp.add_argument("--train-size", type=int, default=0, help="Keep this many training rows (0: all)")
    exp.add_argument("--val-size", type=int, default=0, help="Keep this many validation rows (0: all)")
    args = parser.parse_args()
    return cmd_generate(args) if args.command == "generate" else cmd_export(args)


if __name__ == "__main__":
    raise SystemExit(main())
