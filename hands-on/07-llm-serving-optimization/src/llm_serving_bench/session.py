"""Runs one experiment round on the Pod: for each block, start the server with one condition,
generate quality answers if this block has a quality pass, run one repeat of the concurrency
test, then stop the server.

Blocks alternate conditions and flip the order every repeat (bf16, fp8 / fp8, bf16 / ...),
so slow drift such as GPU temperature does not land on one condition.
Finished result files are skipped, so running the same command again continues a stopped round.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan

READY_TIMEOUT_SECONDS = 900
STOP_TIMEOUT_SECONDS = 60
GPU_RELEASE_SECONDS = 10


@dataclass(frozen=True)
class Block:
    condition: str
    repeat: int
    quality_run: str | None


def schedule(conditions: list[str], repeats: int, quality_passes: int) -> list[Block]:
    blocks = []
    for repeat in range(1, repeats + 1):
        order = conditions if repeat % 2 == 1 else list(reversed(conditions))
        for condition in order:
            quality_run = f"run{repeat}" if repeat <= quality_passes else None
            blocks.append(Block(condition, repeat, quality_run))
    return blocks


BENCH_MODULES = {
    "sharegpt": "llm_serving_bench.loadgen.run",  # vllm bench serve on the ShareGPT load test data
    "system-prompt": "llm_serving_bench.loadgen.system_bench",  # quality questions with the system prompt
}


def block_commands(
    block: Block, round_name: str, base_url: str, levels: str | None = None, reset_cache: bool = False,
    bench: str = "sharegpt",
) -> list[list[str]]:
    python = [sys.executable, "-m"]
    commands = []
    if block.quality_run:
        commands.append([
            *python, "llm_serving_bench.quality.generate", "--base-url", base_url,
            "--round", round_name, "--condition", block.condition, "--run", block.quality_run,
        ])
    load_test = [
        *python, BENCH_MODULES[bench], "--base-url", base_url,
        "--round", round_name, "--condition", block.condition, "--repeats", str(block.repeat),
    ]
    if levels:
        load_test += ["--levels", levels]
    if reset_cache:
        load_test.append("--reset-prefix-cache")
    commands.append(load_test)
    return commands


def server_ready(base_url: str, api_key: str) -> bool:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def parse_levels(levels: str | None) -> list[int] | None:
    return [int(level) for level in levels.split(",")] if levels else None


def block_done(config: dict, block: Block, round_name: str, levels: str | None) -> bool:
    """True when every load test result of the block already exists and it has no quality pass,
    so a rerun of the session skips the block without starting a server."""
    if block.quality_run:
        return False
    steps = plan.concurrency_steps(config, [block.repeat], parse_levels(levels))
    folder = plan.result_dir(round_name, block.condition)
    return all((folder / step.filename).exists() for step in steps)


def condition_env(config: dict, condition: str) -> dict[str, str]:
    """Extra environment variables the server needs for this condition, as strings."""
    return {key: str(value) for key, value in config["conditions"][condition].get("env", {}).items()}


def start_server(condition: str, log_dir: Path, env: dict[str, str]) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    start_log = open(log_dir / "start.log", "w")
    return subprocess.Popen(
        ["sh", "deploy/pod/start_vllm.sh", condition],
        env={**env, "LOG_DIR": str(log_dir)},
        stdout=start_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_ready(server: subprocess.Popen, base_url: str, api_key: str) -> bool:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            return False
        if server_ready(base_url, api_key):
            return True
        time.sleep(5)
    return False


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    time.sleep(GPU_RELEASE_SECONDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, help="Folder name under results/, for example round3")
    parser.add_argument("--conditions", required=True, help="Comma-separated condition names, for example bf16,fp8")
    parser.add_argument("--quality-passes", type=int, default=2, help="Repeats that also generate quality answers")
    parser.add_argument("--levels", help="Comma-separated concurrency levels, for example 1,64. Default: all in the config")
    parser.add_argument("--repeats", type=int, help="Number of repeats. Default: concurrency_test.repeats in the config")
    parser.add_argument("--bench", choices=sorted(BENCH_MODULES), default="sharegpt",
                        help="Load test to run in each block (system-prompt: quality questions with the system prompt)")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--log-root", default="/workspace/logs", help="Server logs go to <log-root>/<round>/<condition>-rep<n>/")
    parser.add_argument("--dry-run", action="store_true", help="Print the blocks and commands without running them")
    args = parser.parse_args()

    config = load_config(args.config)
    conditions = args.conditions.split(",")
    unknown = [c for c in conditions if c not in config.get("conditions", {})]
    if unknown:
        raise SystemExit(f"Unknown condition(s): {', '.join(unknown)}")
    repeats = args.repeats if args.repeats is not None else config["concurrency_test"]["repeats"]
    blocks = schedule(conditions, repeats, args.quality_passes)

    def reset_of(condition: str) -> bool:
        return bool(config["conditions"][condition].get("reset_prefix_cache", False))

    if args.dry_run:
        for number, block in enumerate(blocks, start=1):
            if block_done(config, block, args.round, args.levels):
                print(f"block {number}: '{block.condition}' repeat {block.repeat} already measured, skip")
                continue
            print(f"block {number}: start server '{block.condition}', repeat {block.repeat}")
            for command in block_commands(block, args.round, args.base_url, args.levels, reset_of(block.condition), args.bench):
                print("  " + " ".join(command[1:]))
            extra_env = condition_env(config, block.condition)
            if extra_env:
                print("  server env: " + " ".join(f"{k}={v}" for k, v in extra_env.items()))
        return 0

    api_key = os.environ.get("VLLM_API_KEY", "")
    if not api_key:
        raise SystemExit("Set VLLM_API_KEY (and OPENAI_API_KEY to the same value).")
    env = {**os.environ, "OPENAI_API_KEY": api_key, "PYTHONPATH": "src"}
    session_log = Path("results") / args.round / "session-log.txt"
    session_log.parent.mkdir(parents=True, exist_ok=True)

    def note(message: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with open(session_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    for number, block in enumerate(blocks, start=1):
        label = f"block {number}/{len(blocks)} {block.condition} rep{block.repeat}"
        log_dir = Path(args.log_root) / args.round / f"{block.condition}-rep{block.repeat}"
        if block_done(config, block, args.round, args.levels):
            note(f"{label}: already measured, skip")
            continue
        if server_ready(args.base_url, api_key):
            note(f"{label}: another server is already answering on {args.base_url}; stop it first")
            return 1
        note(f"{label}: starting server, logs in {log_dir}")
        server = start_server(block.condition, log_dir, {**env, **condition_env(config, block.condition)})
        try:
            if not wait_ready(server, args.base_url, api_key):
                note(f"{label}: server did not become ready; see {log_dir}/vllm-server.log")
                return 1
            note(f"{label}: server ready")
            for command in block_commands(block, args.round, args.base_url, args.levels, reset_of(block.condition), args.bench):
                code = subprocess.run(command, env=env).returncode
                if code != 0:
                    note(f"{label}: stopped, {command[2]} exited with {code}")
                    return code
            note(f"{label}: done")
        finally:
            stop_server(server)
    note("all blocks done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
