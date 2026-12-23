"""Runs the concurrency test by calling `vllm bench serve` for each step.

Result files keep the generated text (`generated_texts`). Rounds 1 and 2 removed it to save space.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from llm_serving_bench import conditions
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan

SETTLE_SECONDS = 2


def save_server_metrics(base_url: str, api_key: str, target: Path) -> None:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/metrics", headers={"Authorization": f"Bearer {api_key}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        target.write_bytes(response.read())


def reset_prefix_cache(base_url: str, api_key: str) -> None:
    """Empties the server's prefix cache. Needs a server started with VLLM_SERVER_DEV_MODE=1;
    raises if the server refuses, so a step never runs on a warm cache by mistake."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/reset_prefix_cache",
        method="POST",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"/reset_prefix_cache answered {response.status}")


def run_steps(
    config: dict[str, Any],
    steps: list[plan.Step],
    base_url: str,
    result_dir: Path,
    api_key: str,
    dry_run: bool = False,
    force: bool = False,
    reset_cache: bool = False,
    model: str | None = None,
) -> int:
    """Runs the steps in order and returns the first non-zero exit code, or 0.
    With `reset_cache`, the prefix cache is emptied before each step."""
    for number, step in enumerate(steps, start=1):
        target = result_dir / step.filename
        command = plan.build_command(config, step, base_url, result_dir, model)
        if dry_run:
            print(shlex.join(command))
            continue
        if target.exists() and not force:
            print(f"[{number}/{len(steps)}] skip, already measured: {target}")
            continue
        print(f"[{number}/{len(steps)}] {target}: {step.num_prompts} prompts", flush=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        if reset_cache:
            reset_prefix_cache(base_url, api_key)
        save_server_metrics(base_url, api_key, target.with_suffix(".metrics_before.prom"))
        completed = subprocess.run(command)
        if completed.returncode != 0:
            print(f"Stopped: {step.filename} exited with {completed.returncode}", file=sys.stderr)
            return completed.returncode
        time.sleep(SETTLE_SECONDS)
        save_server_metrics(base_url, api_key, target.with_suffix(".metrics_after.prom"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="For example http://localhost:8000")
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--round", default="round1", help="Folder name under results/")
    parser.add_argument("--condition", help="Server condition name; results go to results/<round>/<condition>/")
    parser.add_argument("--repeats", help="Comma-separated repeat numbers to run, for example 2 or 1,3")
    parser.add_argument("--levels", help="Comma-separated concurrency levels to run, for example 1,64")
    parser.add_argument(
        "--reset-prefix-cache", action="store_true", help="Empty the server's prefix cache before each step"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    parser.add_argument("--force", action="store_true", help="Run again even if a result file exists")
    args = parser.parse_args()

    config = load_config(args.config)
    repeats = [int(r) for r in args.repeats.split(",")] if args.repeats else None
    levels = [int(level) for level in args.levels.split(",")] if args.levels else None
    steps = plan.concurrency_steps(config, repeats, levels)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not args.dry_run and not api_key:
        raise SystemExit("Set OPENAI_API_KEY to the API key used by the vLLM server.")
    return run_steps(
        config,
        steps,
        args.base_url,
        plan.result_dir(args.round, args.condition),
        api_key,
        args.dry_run,
        args.force,
        args.reset_prefix_cache,
        conditions.model_name(config, args.condition) if args.condition else None,
    )


if __name__ == "__main__":
    sys.exit(main())
