"""Sends the quality questions to a running vLLM server one at a time and saves the answers.

Output: results/<round>/<condition>/quality/answers-<run>.jsonl, one answer per line.
Answers already in the file are skipped, so a stopped run can continue.
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from llm_serving_bench.config import load_config


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_request(config: dict[str, Any], question: str) -> dict[str, Any]:
    quality = config["quality"]
    return {
        "model": config["model"]["name"],
        "messages": [
            {"role": "system", "content": quality["system_prompt"]},
            {"role": "user", "content": question},
        ],
        "temperature": quality["temperature"],
        "max_tokens": quality["max_tokens"],
    }


def output_path(round_name: str, condition: str, run: str) -> Path:
    return Path("results") / round_name / condition / "quality" / f"answers-{run}.jsonl"


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def ask(base_url: str, api_key: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        data = json.load(response)
    return data, time.perf_counter() - started


def to_record(question: dict[str, Any], condition: str, run: str, data: dict[str, Any], seconds: float) -> dict[str, Any]:
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    return {
        "id": question["id"],
        "condition": condition,
        "run": run,
        "answer": choice["message"]["content"],
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "seconds": round(seconds, 3),
    }


def print_summary(path: Path, max_tokens: int) -> None:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    lengths = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    cut = sum(1 for r in rows if r["finish_reason"] == "length")
    if lengths:
        print(
            f"{len(rows)} answers | output tokens mean {statistics.mean(lengths):.0f}, "
            f"median {statistics.median(lengths):.0f}, max {max(lengths)} | "
            f"cut at max_tokens ({max_tokens}): {cut}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--round", required=True, help="Folder name under results/, for example round3")
    parser.add_argument("--condition", required=True, help="Server condition the running server uses, for example bf16")
    parser.add_argument("--run", default="run1", help="Name for this pass, for example run1, run2 or pilot")
    parser.add_argument("--limit", type=int, help="Only the first N questions, for a length check")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY to the API key used by the vLLM server.")

    config = load_config(args.config)
    questions = load_questions(config["quality"]["questions"])[: args.limit]
    path = output_path(args.round, args.condition, args.run)
    path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(path)

    with open(path, "a", encoding="utf-8") as out:
        for number, question in enumerate(questions, start=1):
            if question["id"] in finished:
                continue
            data, seconds = ask(args.base_url, api_key, build_request(config, question["question"]))
            record = to_record(question, args.condition, args.run, data, seconds)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{number}/{len(questions)}] {question['id']}: {record['completion_tokens']} tokens", flush=True)

    print_summary(path, config["quality"]["max_tokens"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
