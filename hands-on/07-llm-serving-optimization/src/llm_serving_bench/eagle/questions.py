"""Round 6 training questions, written by Kanana 8B from the specs in topics.py.

  generate: ask the served model for one user question per spec  -> questions-raw.jsonl
  review:   list kept questions whose wording is close to an evaluation set 2 question
            (dataset/quality-eval) -> review-candidates.tsv, for a person to check; ids judged
            to ask the same thing go into review-excluded.tsv
  build:    clean, drop near-duplicates, anything close to an evaluation question and the ids in
            review-excluded.tsv, then split into train / val / test1 by category share  -> questions.jsonl

Two sources, recorded in each row's `source`:
  kanana  written by Kanana 8B (`generate`); val and test1 (evaluation set 1) come only from here
  claude  written by Claude in dataset/eagle/questions-claude.jsonl; training only

Evaluation questions kept out: every user turn of dataset/sharegpt_ko.json (load test, set 3)
and dataset/quality-eval/questions.jsonl (set 2).
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from llm_serving_bench.config import load_config
from llm_serving_bench.eagle import client, topics
from llm_serving_bench.eagle.dedup import MeaningCheck, NearDuplicateIndex

GEN_TEMPERATURE = 1.0
GEN_TOP_P = 0.95
GEN_MAX_TOKENS = 700
DUPLICATE_THRESHOLD = 0.6  # Jaccard of character 5-grams among training questions
EVAL_THRESHOLD = 0.5  # stricter: anything this close to an evaluation question is dropped
REVIEW_THRESHOLD = 0.25  # 2-gram TF-IDF cosine to an evaluation set 2 question; flagged for review
MIN_CHARS, MAX_CHARS = 6, 2000


def make_specs(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = list(topics.CATEGORIES)
    weights = [topics.CATEGORIES[n][0] for n in names]
    length_names = list(topics.LENGTHS)
    length_weights = [topics.LENGTHS[n][0] for n in length_names]
    specs = []
    for i in range(count):
        category = rng.choices(names, weights)[0]
        system = rng.choice(topics.SYSTEM_PROMPTS) if rng.random() < topics.SYSTEM_PROMPT_SHARE else None
        length = rng.choices(length_names, length_weights)[0]
        if category in topics.NEEDS_MATERIAL and length == "짧게":
            length = "중간"  # the material alone makes these questions longer than one short line
        # a keyword-style question cannot be 200-800 characters long
        tones = [t for t in topics.TONES if not (length == "길게" and t == "키워드")]
        specs.append({
            "id": f"g{i:05d}",
            "category": category,
            "subtopic": rng.choice(topics.CATEGORIES[category][1]),
            "person": rng.choice(topics.PEOPLE),
            "tone": rng.choice(tones),
            "length": length,
            "system_prompt": system,
        })
    return specs


def build_prompt(spec: dict[str, Any]) -> list[dict[str, str]]:
    lines = [
        "당신은 AI 어시스턴트에게 질문을 보내는 한국어 사용자입니다. 답변하는 쪽이 아니라 질문하는 쪽입니다.",
        "아래 조건에 맞는 질문을 하나만 쓰세요. 답변, 설명, 제목, 머리말 없이 사용자가 보낼 메시지 내용만 출력하세요.",
        "'보내 주시면 ~해 드릴게요'처럼 답변자의 말투는 쓰지 마세요.",
        "",
        f"- 분야: {spec['category']}",
        f"- 주제: {spec['subtopic']}",
        f"- 질문하는 사람: {spec['person']}",
        f"- 말투: {topics.TONES[spec['tone']]}",
        f"- 길이: {topics.LENGTHS[spec['length']][1]}",
    ]
    hint = topics.CATEGORY_HINTS.get(spec["category"])
    if hint:
        lines.append(f"- 참고: {hint}")
    return [{"role": "user", "content": "\n".join(lines)}]


_PREFIX = re.compile(r"^\s*(?:\*\*)?(?:질문|사용자|제목|User|Q)\s*[:：]\s*(?:\*\*)?\s*", re.IGNORECASE)
# The model sometimes writes as the assistant: "보내주시면 첨삭해 드릴게요". A user's polite request
# such as "보내주시면 감사하겠습니다" or "알려주시면 감사드리겠습니다" is kept.
_ASSISTANT_VOICE = re.compile(r"주시면[^.?!\n]{0,30}?(?<!감사)(?<!감사 )(드릴게요|드리겠습니다|드릴\s*수|해\s*드릴)")
_ANSWER_MARK = re.compile(r"\n\s*(?:\*\*)?(?:답변|답|Answer|A)\s*[:：]", re.IGNORECASE)


def clean(text: str) -> str | None:
    """The question alone, or None if the output does not look like a usable question."""
    text = text.strip()
    match = _ANSWER_MARK.search(text)
    if match:  # the model also answered; keep only the question part
        text = text[: match.start()].strip()
    text = _PREFIX.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”「」":
        text = text[1:-1].strip()
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return None
    return text


def hangul_ratio(text: str) -> float:
    return len(re.findall("[가-힣]", text)) / max(1, len(text))


def accept(spec: dict[str, Any], raw: dict[str, Any]) -> str | None:
    if raw.get("finish_reason") != "stop":
        return None
    question = clean(raw.get("content", ""))
    if question is None:
        return None
    if spec["category"] not in ("코딩", "번역") and hangul_ratio(question) < 0.3:
        return None
    if len(question) < topics.MIN_CHARS_BY_LENGTH.get(spec.get("length", ""), 0):
        return None  # e.g. a "길게" spec answered with one short line
    if _ASSISTANT_VOICE.search(question):
        return None
    return question


def evaluation_texts(sharegpt_path: Path, quality_path: Path) -> list[str]:
    texts = []
    with open(sharegpt_path, encoding="utf-8") as f:
        for conversation in json.load(f):
            for turn in conversation.get("conversations", []):
                if turn.get("from") in ("human", "user") and turn.get("value"):
                    texts.append(turn["value"])
    with open(quality_path, encoding="utf-8") as f:
        texts += [json.loads(line)["question"] for line in f if line.strip()]
    return texts


def split_by_category(
    rows: list[dict[str, Any]], sizes: dict[str, int], seed: int
) -> dict[str, list[dict[str, Any]]]:
    """test1 and val take each category in proportion to its share of the kept rows; train gets the rest
    up to its size."""
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    for items in by_category.values():
        rng.shuffle(items)
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in sizes}
    for name in ("test1", "val"):
        want = sizes[name]
        total = sum(len(items) for items in by_category.values())
        quotas = {c: round(want * len(items) / total) for c, items in by_category.items()}
        # fix rounding so the split has exactly `want` rows
        order = sorted(by_category, key=lambda c: len(by_category[c]), reverse=True)
        diff = want - sum(quotas.values())
        for c in order[: abs(diff)]:
            quotas[c] += 1 if diff > 0 else -1
        for c, quota in quotas.items():
            out[name] += by_category[c][:quota]
            by_category[c] = by_category[c][quota:]
    rest = [row for items in by_category.values() for row in items]
    rng.shuffle(rest)
    out["train"] = rest[: sizes["train"]]
    return out


def cmd_generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    api_key = os.environ.get("VLLM_API_KEY", "")
    if not api_key:
        raise SystemExit("Set VLLM_API_KEY.")
    model = config["model"]["name"]
    specs = make_specs(args.count, args.seed)

    def work(spec: dict[str, Any]) -> dict[str, Any]:
        result = client.chat(
            args.base_url, api_key, model, build_prompt(spec), GEN_TEMPERATURE, GEN_MAX_TOKENS, GEN_TOP_P,
            seed=args.seed + int(spec["id"][1:]),
        )
        return {**spec, **result}

    client.run_parallel(specs, work, Path(args.out), args.workers)
    return 0


def claude_rows(path: Path, seed: int) -> list[dict[str, Any]]:
    """Claude's questions with a system prompt on the same share of rows as the Kanana specs."""
    if not path.exists():
        return []
    rng = random.Random(seed + 1)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                system = rng.choice(topics.SYSTEM_PROMPTS) if rng.random() < topics.SYSTEM_PROMPT_SHARE else None
                rows.append({**row, "system_prompt": system})
    return rows


def excluded_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.split("\t", 1)[0].strip() for line in f if line.strip() and not line.startswith("#")}


def cmd_review(args: argparse.Namespace) -> int:
    """Writes every candidate question scoring at least REVIEW_THRESHOLD against evaluation set 2."""
    with open(args.quality, encoding="utf-8") as f:
        refs = [json.loads(line) for line in f if line.strip()]
    rows = [{**r, "question": clean(r["question"])} for r in claude_rows(Path(args.claude), args.seed)]
    if Path(args.raw).exists():
        with open(args.raw, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw = json.loads(line)
                    rows.append({"id": raw["id"], "question": accept(raw, raw)})
    rows = [r for r in rows if r["question"]]
    check = MeaningCheck([r["question"] for r in refs], [r["question"] for r in rows])
    flagged = []
    for row in rows:
        score, index = check.best(row["question"])
        if score >= REVIEW_THRESHOLD:
            flagged.append((score, row["id"], refs[index]["id"], row["question"], refs[index]["question"]))
    flagged.sort(reverse=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("score\tid\teval_id\tquestion\teval_question\n")
        for score, qid, eid, q, e in flagged:
            f.write(f"{score:.2f}\t{qid}\t{eid}\t{' '.join(q.split())[:200]}\t{' '.join(e.split())[:120]}\n")
    print(f"{len(flagged)} of {len(rows)} questions flagged -> {args.out}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    with open(args.raw, encoding="utf-8") as f:
        raws = [json.loads(line) for line in f if line.strip()]
    raws.sort(key=lambda r: r["id"])
    evaluation = NearDuplicateIndex(EVAL_THRESHOLD)
    for text in evaluation_texts(Path(args.sharegpt), Path(args.quality)):
        evaluation.add(text)
    kept_index = NearDuplicateIndex(DUPLICATE_THRESHOLD)
    counts: dict[str, int] = defaultdict(int)
    reviewed_out = excluded_ids(Path(args.exclude))

    def keep(source: str, question: str | None, qid: str = "") -> bool:
        if qid in reviewed_out:
            counts[f"{source} excluded after review"] += 1
        elif question is None:
            counts[f"{source} unusable"] += 1
        elif evaluation.is_near_duplicate(question):
            counts[f"{source} close to evaluation"] += 1
        elif kept_index.is_near_duplicate(question):
            counts[f"{source} near-duplicate"] += 1
        else:
            kept_index.add(question)
            return True
        return False

    # Claude first, so a Kanana question that repeats one of Claude's is the one dropped.
    claude = []
    for row in claude_rows(Path(args.claude), args.seed):
        question = clean(row["question"])
        if keep("claude", question, row["id"]):
            claude.append({**row, "question": question, "source": "claude"})
    kanana = []
    for raw in raws:
        question = accept(raw, raw)
        if keep("kanana", question, raw["id"]):
            spec = {k: raw[k] for k in ("id", "category", "subtopic", "person", "tone", "length", "system_prompt")}
            kanana.append({**spec, "question": question, "source": "kanana"})
    print(f"kanana raw {len(raws)} kept {len(kanana)}; claude kept {len(claude)}; dropped {dict(counts)}")
    if len(claude) < args.train_claude:
        raise SystemExit(f"Only {len(claude)} usable Claude questions; need {args.train_claude}.")
    sizes = {"train": args.train, "val": args.val, "test1": args.test}
    needed = sum(sizes.values())
    if len(kanana) < needed:
        raise SystemExit(f"Only {len(kanana)} usable Kanana questions; need {needed}. Generate more and run build again.")
    splits = split_by_category(kanana, sizes, args.seed)
    splits["train"] += random.Random(args.seed).sample(claude, args.train_claude)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for name, rows in splits.items():
            for row in rows:
                f.write(json.dumps({**row, "split": name}, ensure_ascii=False) + "\n")
    for name, rows in splits.items():
        share = defaultdict(int)
        for row in rows:
            share[row["category"]] += 1
        sources = Counter(row["source"] for row in rows)
        print(name, len(rows), sources, dict(sorted(share.items(), key=lambda kv: -kv[1])))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--base-url", default="http://localhost:8000")
    gen.add_argument("--config", default="configs/experiment.toml")
    gen.add_argument("--count", type=int, default=8000)
    gen.add_argument("--seed", type=int, default=6)
    gen.add_argument("--workers", type=int, default=64)
    gen.add_argument("--out", default="dataset/eagle/questions-raw.jsonl")
    review = sub.add_parser("review")
    review.add_argument("--raw", default="dataset/eagle/questions-raw.jsonl")
    review.add_argument("--claude", default="dataset/eagle/questions-claude.jsonl")
    review.add_argument("--quality", default="dataset/quality-eval/questions.jsonl")
    review.add_argument("--out", default="dataset/eagle/review-candidates.tsv")
    review.add_argument("--seed", type=int, default=6)
    build = sub.add_parser("build")
    build.add_argument("--exclude", default="dataset/eagle/review-excluded.tsv")
    build.add_argument("--raw", default="dataset/eagle/questions-raw.jsonl")
    build.add_argument("--out", default="dataset/eagle/questions.jsonl")
    build.add_argument("--sharegpt", default="dataset/sharegpt_ko.json")
    build.add_argument("--quality", default="dataset/quality-eval/questions.jsonl")
    build.add_argument("--claude", default="dataset/eagle/questions-claude.jsonl")
    build.add_argument("--train", type=int, default=4000, help="Kanana questions for training")
    build.add_argument("--train-claude", type=int, default=1000, help="Claude questions for training")
    build.add_argument("--val", type=int, default=250)
    build.add_argument("--test", type=int, default=100)
    build.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()
    return {"generate": cmd_generate, "review": cmd_review, "build": cmd_build}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
