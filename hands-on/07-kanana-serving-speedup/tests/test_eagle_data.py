"""Checks the round 6 data pipeline: question specs, cleaning, near-duplicate filtering, splits,
and an end-to-end run against a fake chat server."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from llm_serving_bench.eagle import dedup, questions, topics

ROOT = Path(__file__).resolve().parents[1]


class SpecsTest(unittest.TestCase):
    def test_weights_add_up_and_specs_are_reproducible(self):
        self.assertEqual(sum(w for w, _ in topics.CATEGORIES.values()), 100)
        self.assertEqual(sum(w for w, _ in topics.LENGTHS.values()), 100)
        self.assertEqual(questions.make_specs(50, 6), questions.make_specs(50, 6))
        self.assertNotEqual(questions.make_specs(50, 6), questions.make_specs(50, 7))

    def test_shares_follow_the_design(self):
        specs = questions.make_specs(8000, 6)
        categories = Counter(s["category"] for s in specs)
        for name, (weight, _) in topics.CATEGORIES.items():
            self.assertAlmostEqual(categories[name] / 80, weight, delta=1.5, msg=name)
        lengths = Counter(s["length"] for s in specs)
        self.assertAlmostEqual(lengths["길게"] / 80, 25, delta=1.5)
        system = sum(1 for s in specs if s["system_prompt"])
        self.assertAlmostEqual(system / 80, 20, delta=1.5)

    def test_all_quality_eval_categories_are_covered(self):
        with open(ROOT / "dataset" / "quality-eval" / "questions.jsonl", encoding="utf-8") as f:
            eval_categories = {json.loads(line)["category"] for line in f}
        self.assertTrue(eval_categories <= set(topics.CATEGORIES), eval_categories - set(topics.CATEGORIES))

    def test_prompt_carries_the_spec(self):
        spec = {"category": "번역", "subtopic": "이메일 번역", "person": "직장인", "tone": "반말", "length": "길게"}
        text = questions.build_prompt(spec)[0]["content"]
        for part in ("번역", "이메일 번역", "직장인", topics.TONES["반말"], topics.LENGTHS["길게"][1], "참고"):
            self.assertIn(part, text)


class CleanTest(unittest.TestCase):
    def test_prefix_quotes_and_answers_are_removed(self):
        self.assertEqual(questions.clean("질문: 오늘 날씨 어때?"), "오늘 날씨 어때?")
        self.assertEqual(questions.clean('"파이썬 리스트 정렬하는 법 알려줘"'), "파이썬 리스트 정렬하는 법 알려줘")
        self.assertEqual(questions.clean("**질문:** 환율이 뭐야?\n\n답변: 환율은 ..."), "환율이 뭐야?")

    def test_too_short_is_rejected(self):
        self.assertIsNone(questions.clean("뭐?"))

    def test_long_spec_needs_a_long_question_and_no_assistant_voice(self):
        spec = {"category": "지식 설명", "length": "길게"}
        self.assertIsNone(questions.accept(spec, {"finish_reason": "stop", "content": "철학의 존재론을 설명해 주세요."}))
        voice = {"category": "요약과 고쳐쓰기", "length": "중간"}
        self.assertIsNone(questions.accept(voice, {"finish_reason": "stop",
            "content": "표로 정리할 자료를 보내주시면 요약해서 표로 만들어드릴 수 있을까요?"}))

    def test_polite_user_requests_are_not_assistant_voice(self):
        spec = {"category": "창작", "length": "짧게"}
        for text in ("참고할 아이디어를 보내주시면 감사하겠습니다.", "방법을 알려주시면 감사드리겠습니다.",
                     "예시를 보내 주시면 수정해서 사용할게요."):
            self.assertEqual(questions.accept(spec, {"finish_reason": "stop", "content": text}), text)
        for text in ("자기소개서 보내주시면 첨삭해 드릴게요.", "코드를 보내주시면 분석해 드리겠습니다.",
                     "자료를 보내주시면 표로 만들어 드릴 수 있을까요?"):
            self.assertIsNone(questions.accept(spec, {"finish_reason": "stop", "content": text}))

    def test_material_categories_are_never_short(self):
        specs = questions.make_specs(2000, 6)
        self.assertFalse([s for s in specs if s["category"] in topics.NEEDS_MATERIAL and s["length"] == "짧게"])

    def test_accept_needs_stop_and_korean(self):
        spec = {"category": "지식 설명"}
        self.assertIsNone(questions.accept(spec, {"finish_reason": "length", "content": "블록체인이 뭔가요?"}))
        self.assertIsNone(questions.accept(spec, {"finish_reason": "stop", "content": "What is a blockchain?"}))
        self.assertEqual(questions.accept({"category": "코딩"}, {"finish_reason": "stop", "content": "print(1) error?"}),
                         "print(1) error?")


class DedupTest(unittest.TestCase):
    def test_spacing_and_punctuation_do_not_hide_duplicates(self):
        index = dedup.NearDuplicateIndex(0.6)
        index.add("서울에서 가볼 만한 여행지를 추천해 주세요.")
        self.assertTrue(index.is_near_duplicate("서울에서 가볼만한 여행지를 추천해주세요!"))
        self.assertFalse(index.is_near_duplicate("파이썬으로 CSV 파일을 읽는 방법을 알려줘."))

    def test_paraphrases_are_not_caught(self):
        # Known limit: character 5-grams catch near-copies, not rewordings of the same request.
        a = dedup.shingles("자취를 처음 시작했는데 한 달 식비를 아끼는 방법을 알려줘")
        b = dedup.shingles("자취 처음 시작했는데 식비 아끼는 현실적인 방법 알려줘")
        self.assertLess(dedup.jaccard(a, b), questions.DUPLICATE_THRESHOLD)


class ReviewTest(unittest.TestCase):
    def test_paraphrase_of_an_evaluation_question_is_flagged(self):
        refs = ["환경을 보호하는 방법을 초등학생 눈높이로 설명해줘.", "자취를 처음 시작했는데 한 달 식비를 아끼는 현실적인 방법을 알려줘."]
        corpus = ["블랙홀 사건의 지평선이 뭐예요?", "면접 준비 어떻게 해야 하나요?"] * 20
        check = dedup.MeaningCheck(refs, corpus)
        self.assertGreaterEqual(check.best("자취하는데 한 달 식비 줄이는 방법 알려줘")[0], questions.REVIEW_THRESHOLD)
        self.assertEqual(check.best("자취하는데 한 달 식비 줄이는 방법 알려줘")[1], 1)
        self.assertLess(check.best("면접 준비 어떻게 해야 하나요?")[0], questions.REVIEW_THRESHOLD)

    def test_excluded_ids_skip_comments(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "x.tsv"
            path.write_text("# header\nc0001\tq001\treason\n\ng0002\tq002\tr\n", encoding="utf-8")
            self.assertEqual(questions.excluded_ids(path), {"c0001", "g0002"})


class ShortestTest(unittest.TestCase):
    def test_keeps_group_shares_and_takes_the_shortest(self):
        from llm_serving_bench.eagle import answers
        rows = [{"id": f"g{i:03d}", "source": "kanana", "category": "A", "completion_tokens": i} for i in range(80)]
        rows += [{"id": f"c{i:03d}", "source": "claude", "category": "B", "completion_tokens": 100 + i} for i in range(20)]
        chosen = answers.shortest_by_group(rows, 50)
        self.assertEqual(len(chosen), 50)
        self.assertEqual(Counter(r["source"] for r in chosen), {"kanana": 40, "claude": 10})
        self.assertEqual(max(r["completion_tokens"] for r in chosen if r["source"] == "kanana"), 39)
        self.assertEqual(max(r["completion_tokens"] for r in chosen if r["source"] == "claude"), 109)


class SplitTest(unittest.TestCase):
    def test_sizes_are_exact_disjoint_and_proportional(self):
        rows = [{"id": f"g{i:04d}", "category": "A" if i % 4 else "B"} for i in range(1000)]
        out = questions.split_by_category(rows, {"train": 700, "val": 100, "test1": 100}, seed=1)
        self.assertEqual({k: len(v) for k, v in out.items()}, {"train": 700, "val": 100, "test1": 100})
        ids = [r["id"] for v in out.values() for r in v]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(Counter(r["category"] for r in out["test1"]), {"A": 75, "B": 25})


class FakeChat(BaseHTTPRequestHandler):
    """Answers every chat request; questions vary with the request so they are not duplicates."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        if "질문을 하나만 쓰세요" in prompt:
            seed = body.get("seed", 0)
            content = f"질문: {seed}번째로 궁금한 점인데 {prompt.split('주제: ')[1].splitlines()[0]}에 대해 {seed * 7919 % 100003}가지 관점으로 알려줘"
            if "300~800자" in prompt:  # follow the long-length instruction
                content += " 배경을 자세히 설명하면 " + "회사에서 맡은 일이 많아져서 정리가 필요한 상황입니다. " * 6
        else:
            content = f"답변입니다: {prompt[:20]}"
        data = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"completion_tokens": 50}}
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class EndToEndTest(unittest.TestCase):
    def test_generate_build_answer_export(self):
        server = HTTPServer(("127.0.0.1", 0), FakeChat)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        env = {**os.environ, "VLLM_API_KEY": "test", "PYTHONPATH": str(ROOT / "src")}

        def run(*args):
            subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, check=True, capture_output=True)

        try:
            with tempfile.TemporaryDirectory() as temp:
                t = Path(temp)
                run("llm_serving_bench.eagle.questions", "generate", "--base-url", base_url, "--count", "60",
                    "--workers", "8", "--out", str(t / "raw.jsonl"))
                run("llm_serving_bench.eagle.questions", "generate", "--base-url", base_url, "--count", "60",
                    "--workers", "8", "--out", str(t / "raw.jsonl"))  # resume: nothing new
                self.assertEqual(len((t / "raw.jsonl").read_text().splitlines()), 60)
                claude = [
                    {"id": f"c{i:04d}", "category": "코딩", "length": "짧게", "question": f"{i}번 예제의 정렬 함수가 왜 {i * 13}번째에서 멈추는지 알려줘"}
                    for i in range(8)
                ]
                (t / "claude.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in claude) + "\n")
                # a stand-in for dataset/sharegpt_ko.json, which is downloaded separately and not in the repository
                sharegpt = [{"conversations": [{"from": "human", "value": "부하 테스트용 예시 질문입니다"}, {"from": "gpt", "value": "답"}]}]
                (t / "sharegpt.json").write_text(json.dumps(sharegpt, ensure_ascii=False))
                run("llm_serving_bench.eagle.questions", "build", "--raw", str(t / "raw.jsonl"), "--claude",
                    str(t / "claude.jsonl"), "--sharegpt", str(t / "sharegpt.json"), "--out", str(t / "q.jsonl"), "--train", "40", "--train-claude", "5",
                    "--val", "10", "--test", "5")
                rows = [json.loads(l) for l in (t / "q.jsonl").read_text().splitlines()]
                self.assertEqual(Counter(r["split"] for r in rows), {"train": 45, "val": 10, "test1": 5})
                self.assertEqual(Counter(r["source"] for r in rows if r["split"] == "train"), {"kanana": 40, "claude": 5})
                self.assertTrue(all(r["source"] == "kanana" for r in rows if r["split"] != "train"))
                self.assertFalse(any(r["question"].startswith("질문") for r in rows))
                run("llm_serving_bench.eagle.answers", "generate", "--base-url", base_url, "--questions",
                    str(t / "q.jsonl"), "--workers", "8", "--out", str(t / "a.jsonl"))
                run("llm_serving_bench.eagle.answers", "export", "--questions", str(t / "q.jsonl"), "--answers",
                    str(t / "a.jsonl"), "--out-dir", str(t / "train"))
                train = [json.loads(l) for l in (t / "train" / "train.jsonl").read_text().splitlines()]
                self.assertEqual(len(train), 45)
                self.assertEqual(train[0]["conversations"][-1]["role"], "assistant")
                self.assertIn(train[0]["conversations"][-2]["role"], ("user",))
                test1 = [json.loads(l) for l in (t / "train" / "test1.jsonl").read_text().splitlines()]
                self.assertEqual(len(test1), 5)
                self.assertEqual(test1[0]["messages"][-1]["role"], "user")
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
