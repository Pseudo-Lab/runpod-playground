"""Turns the experiment config into a list of `vllm bench serve` runs."""
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Step:
    filename: str
    num_prompts: int
    max_concurrency: int
    repeat: int


def concurrency_steps(
    config: dict[str, Any], repeats: Iterable[int] | None = None, levels: Iterable[int] | None = None
) -> list[Step]:
    """All steps in run order. `repeats` keeps only those repeat numbers, for example [2].
    `levels` keeps only those concurrency levels, for example [1, 64]; each must be in the config."""
    test = config["concurrency_test"]
    selected = range(1, test["repeats"] + 1) if repeats is None else sorted(set(repeats))
    chosen_levels = test["levels"]
    if levels is not None:
        wanted = set(levels)
        unknown = wanted - set(test["levels"])
        if unknown:
            raise ValueError(f"Levels not in the config: {sorted(unknown)}")
        chosen_levels = [level for level in test["levels"] if level in wanted]
    return [
        Step(
            filename=f"concurrency-{level}-rep{repeat}.json",
            num_prompts=max(test["min_prompts"], level * test["prompts_per_level_slot"]),
            max_concurrency=level,
            repeat=repeat,
        )
        for repeat in selected
        for level in chosen_levels
    ]


def result_dir(round_name: str, condition: str | None = None) -> Path:
    """results/<round>/concurrency, or results/<round>/<condition>/concurrency from round 3 on."""
    base = Path("results") / round_name
    return (base / condition if condition else base) / "concurrency"


def build_command(
    config: dict[str, Any], step: Step, base_url: str, result_dir: Path, model: str | None = None
) -> list[str]:
    """`model` is the served model; it defaults to the config's main model."""
    model = model or config["model"]["name"]
    return [
        "vllm", "bench", "serve",
        "--backend", config["request"]["backend"],
        "--endpoint", config["request"]["endpoint"],
        "--base-url", base_url,
        "--model", model,
        "--tokenizer", model,
        "--dataset-name", config["dataset"]["name"],
        "--dataset-path", config["dataset"]["path"],
        "--seed", str(config["dataset"]["seed"]),
        "--temperature", str(config["request"]["temperature"]),
        "--num-prompts", str(step.num_prompts),
        "--request-rate", "inf",
        "--max-concurrency", str(step.max_concurrency),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--ready-check-timeout-sec", "120",
        "--save-result",
        "--save-detailed",
        "--result-dir", str(result_dir),
        "--result-filename", step.filename,
    ]
