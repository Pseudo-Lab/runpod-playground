"""Sends chat requests to the vLLM server in parallel and appends results to a JSONL file.

Results are written one line per finished item, so a stopped run continues where it left off.
"""
import json
import threading
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    top_p: float | None = None,
    seed: int | None = None,
    timeout: int = 900,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    choice = data["choices"][0]
    return {
        "content": choice["message"]["content"] or "",
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": data.get("usage", {}).get("completion_tokens"),
    }


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def run_parallel(
    items: Iterable[dict[str, Any]],
    work: Callable[[dict[str, Any]], dict[str, Any]],
    out_path: Path,
    workers: int,
    progress_every: int = 200,
) -> int:
    """Runs `work` on every item whose id is not in `out_path` yet; returns the number written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out_path)
    todo = [item for item in items if item["id"] not in finished]
    print(f"{len(finished)} already done, {len(todo)} to go", flush=True)
    lock = threading.Lock()
    written = 0
    failed = 0
    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, item): item["id"] for item in todo}
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as error:  # a failed request is retried on the next run
                failed += 1
                print(f"failed {futures[future]}: {error}", flush=True)
                continue
            with lock:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                written += 1
                if written % progress_every == 0:
                    print(f"{written}/{len(todo)} written", flush=True)
    print(f"done: {written} written, {failed} failed (run again to retry failures)", flush=True)
    return written
