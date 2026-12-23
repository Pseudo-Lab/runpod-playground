"""Server conditions: the model and `vllm serve` arguments for each named condition in the config.

`python -m llm_serving_bench.conditions <name>` prints the arguments for the shell.
`python -m llm_serving_bench.conditions --model <name>` prints the model the condition serves.
"""
import argparse
import shlex
import sys
from typing import Any

from llm_serving_bench.config import load_config


def server_args(config: dict[str, Any], name: str) -> list[str]:
    conditions = config.get("conditions", {})
    if name not in conditions:
        raise KeyError(f"Unknown condition '{name}'. Known: {', '.join(conditions) or '(none)'}")
    common = config.get("server", {}).get("common_args", [])
    return [*common, *conditions[name].get("args", [])]


def model_name(config: dict[str, Any], name: str) -> str:
    """The condition's own `model`, or the config's main model. Round 5 serves the draft alone."""
    conditions = config.get("conditions", {})
    if name not in conditions:
        raise KeyError(f"Unknown condition '{name}'. Known: {', '.join(conditions) or '(none)'}")
    return conditions[name].get("model", config["model"]["name"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--model", action="store_true", help="Print the model name instead of the arguments")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        print(model_name(config, args.name) if args.model else shlex.join(server_args(config, args.name)))
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
