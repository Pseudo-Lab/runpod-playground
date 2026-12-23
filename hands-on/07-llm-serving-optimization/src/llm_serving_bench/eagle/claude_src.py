"""Turns Claude's question files (dataset/eagle/claude-src/<category>.txt) into questions-claude.jsonl.

Each file holds one category. A line "@@ <length>" (짧게, 중간, 길게) starts a question; the question
is every line until the next "@@". `--check` prints counts per category and length without writing.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from llm_serving_bench.eagle import topics


def parse(path: Path) -> list[dict[str, str]]:
    category = path.stem
    if category not in topics.CATEGORIES:
        raise SystemExit(f"{path.name}: unknown category '{category}'")
    rows, length, lines = [], None, []

    def flush():
        text = "\n".join(lines).strip()
        if length is not None and text:
            rows.append({"category": category, "length": length, "question": text})

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@@ "):
            flush()
            length, lines = line[3:].strip(), []
            if length not in topics.LENGTHS:
                raise SystemExit(f"{path.name}: unknown length '{length}'")
        else:
            lines.append(line)
    flush()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="dataset/eagle/claude-src")
    parser.add_argument("--out", default="dataset/eagle/questions-claude.jsonl")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = [row for path in sorted(Path(args.src).glob("*.txt")) for row in parse(path)]
    by_category = Counter(r["category"] for r in rows)
    for category, (weight, _) in topics.CATEGORIES.items():
        lengths = Counter(r["length"] for r in rows if r["category"] == category)
        print(f"{category}: {by_category[category]} (target {weight * 10}) {dict(lengths)}")
    print("total", len(rows), dict(Counter(r["length"] for r in rows)))
    if not args.check:
        with open(args.out, "w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                f.write(json.dumps({"id": f"c{i:04d}", **row}, ensure_ascii=False) + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
