"""Load test with a shared system prompt: questions (by default Claude's 1,012 round 6 questions,
dataset/eagle/questions-claude.jsonl), each sent with the [quality] system prompt, streamed so TTFT and
inter-token gaps are measured per request.

This is the prefix caching scenario the ShareGPT load test cannot show: every request starts with the
same system prompt. The questions are shuffled once with a fixed seed; a step at concurrency C takes
the first max(100, 20 x C) of them (capped at the file size), so no question repeats within a step and
every condition and repeat gets the same questions in the same order. With
--reset-prefix-cache the cache is emptied before each step, so the first request of a step pays for
the system prompt and later ones can reuse it.

Result files use the same names and fields as `vllm bench serve` results
(results/<round>/<condition>/concurrency/concurrency-<level>-rep<n>.json), so analysis.metrics reads them.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_serving_bench import conditions
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan
from llm_serving_bench.loadgen.run import SETTLE_SECONDS, reset_prefix_cache, save_server_metrics
from llm_serving_bench.quality.generate import load_questions

TIMEOUT_SECONDS = 600
SHUFFLE_SEED = 42


def questions_for(pool: list[dict[str, Any]], concurrency: int) -> list[dict[str, Any]]:
    shuffled = pool[:]
    random.Random(SHUFFLE_SEED).shuffle(shuffled)
    return shuffled[: min(len(shuffled), max(100, 20 * concurrency))]


def build_body(config: dict[str, Any], model: str, question: str) -> dict[str, Any]:
    quality = config["quality"]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": quality["system_prompt"]},
            {"role": "user", "content": question},
        ],
        "temperature": quality["temperature"],
        "max_tokens": quality["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def stream_request(base_url: str, api_key: str, body: dict[str, Any], clock_zero: float) -> dict[str, Any]:
    """One streamed request: start time, TTFT, gaps between content chunks, token counts, text."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    started = time.perf_counter()
    record: dict[str, Any] = {"start": started - clock_zero, "ttft": 0.0, "itl": [], "text": "", "error": "",
                              "input_tokens": 0, "output_tokens": 0}
    last = None
    parts = []
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    record["input_tokens"] = chunk["usage"].get("prompt_tokens", 0)
                    record["output_tokens"] = chunk["usage"].get("completion_tokens", 0)
                for choice in chunk.get("choices", []):
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        now = time.perf_counter()
                        if last is None:
                            record["ttft"] = now - started
                        else:
                            record["itl"].append(now - last)
                        last = now
                        parts.append(text)
    except Exception as error:  # recorded, the step goes on
        record["error"] = f"{type(error).__name__}: {error}"
    record["text"] = "".join(parts)
    if not record["error"] and last is None:
        record["error"] = "no content received"
    return record


def run_step(config: dict[str, Any], model: str, questions: list[dict[str, Any]], base_url: str, api_key: str,
             concurrency: int) -> dict[str, Any]:
    clock_zero = time.perf_counter()
    lock = threading.Lock()
    records: list[dict[str, Any] | None] = [None] * len(questions)

    def work(index: int) -> None:
        result = stream_request(base_url, api_key, build_body(config, model, questions[index]["question"]), clock_zero)
        with lock:
            records[index] = result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(work, range(len(questions))))
    duration = time.perf_counter() - clock_zero
    done = [r for r in records if r is not None]
    failed = sum(1 for r in done if r["error"])
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "backend": "system-prompt-bench",
        "model_id": model,
        "max_concurrency": concurrency,
        "num_prompts": len(questions),
        "completed": len(done) - failed,
        "failed": failed,
        "duration": duration,
        "question_ids": [q["id"] for q in questions],
        "start_times": [r["start"] for r in done],
        "errors": [r["error"] for r in done],
        "ttfts": [r["ttft"] for r in done],
        "itls": [r["itl"] for r in done],
        "input_lens": [r["input_tokens"] for r in done],
        "output_lens": [r["output_tokens"] for r in done],
        "generated_texts": [r["text"] for r in done],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--round", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--repeats", help="Comma-separated repeat numbers, for example 1 or 1,3")
    parser.add_argument("--levels", default="1,16,64", help="Comma-separated concurrency levels")
    parser.add_argument("--questions", default="dataset/eagle/questions-claude.jsonl")
    parser.add_argument("--reset-prefix-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    model = conditions.model_name(config, args.condition)
    pool = load_questions(args.questions)
    repeats = [int(r) for r in args.repeats.split(",")] if args.repeats else [1]
    levels = [int(level) for level in args.levels.split(",")]
    result_dir = plan.result_dir(args.round, args.condition)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not args.dry_run and not api_key:
        raise SystemExit("Set OPENAI_API_KEY to the API key used by the vLLM server.")

    steps = [(r, level) for r in repeats for level in levels]
    for number, (repeat, level) in enumerate(steps, start=1):
        questions = questions_for(pool, level)
        target = result_dir / f"concurrency-{level}-rep{repeat}.json"
        if args.dry_run:
            print(f"{target}: {len(questions)} questions with the system prompt, concurrency {level}"
                  + (", reset cache first" if args.reset_prefix_cache else ""))
            continue
        if target.exists() and not args.force:
            print(f"[{number}/{len(steps)}] skip, already measured: {target}")
            continue
        result_dir.mkdir(parents=True, exist_ok=True)
        if args.reset_prefix_cache:
            reset_prefix_cache(args.base_url, api_key)
        save_server_metrics(args.base_url, api_key, target.with_suffix(".metrics_before.prom"))
        print(f"[{number}/{len(steps)}] {target}: {len(questions)} questions, concurrency {level}", flush=True)
        result = run_step(config, model, questions, args.base_url, api_key, level)
        target.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        time.sleep(SETTLE_SECONDS)
        save_server_metrics(args.base_url, api_key, target.with_suffix(".metrics_after.prom"))
        ttfts = sorted(result["ttfts"])
        print(f"  done in {result['duration']:.1f}s, failed {result['failed']}, "
              f"TTFT p50 {ttfts[len(ttfts) // 2] * 1000:.1f}ms", flush=True)
        if result["failed"]:
            print("Stopped: some requests failed; see the errors field in the result file.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
