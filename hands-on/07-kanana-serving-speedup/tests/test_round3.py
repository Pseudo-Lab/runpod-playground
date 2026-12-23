"""Checks the round 3 pieces: server conditions, step selection, block order and quality requests."""
import json
import tempfile
import unittest
from pathlib import Path

from llm_serving_bench import conditions, session
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan
from llm_serving_bench.quality import generate

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment.toml")


class ConditionsTest(unittest.TestCase):
    def test_common_args_come_first(self):
        self.assertEqual(conditions.server_args(CONFIG, "bf16"), ["--no-enable-prefix-caching"])
        self.assertEqual(
            conditions.server_args(CONFIG, "fp8"), ["--no-enable-prefix-caching", "--quantization", "fp8"]
        )

    def test_unknown_condition_is_rejected(self):
        with self.assertRaises(KeyError):
            conditions.server_args(CONFIG, "int4")


class PlanTest(unittest.TestCase):
    def test_all_repeats_by_default(self):
        steps = plan.concurrency_steps(CONFIG)
        self.assertEqual(len(steps), 27)
        self.assertEqual(steps[0].filename, "concurrency-1-rep1.json")
        self.assertEqual(steps[-1].num_prompts, 5120)

    def test_selected_repeat_only(self):
        steps = plan.concurrency_steps(CONFIG, [2])
        self.assertEqual({s.repeat for s in steps}, {2})
        self.assertEqual(len(steps), 9)

    def test_result_dir_with_and_without_condition(self):
        self.assertEqual(plan.result_dir("round2-fp8"), Path("results/round2-fp8/concurrency"))
        self.assertEqual(plan.result_dir("round3", "bf16"), Path("results/round3/bf16/concurrency"))


class ScheduleTest(unittest.TestCase):
    def test_order_flips_every_repeat_and_quality_runs_first_passes(self):
        blocks = session.schedule(["bf16", "fp8"], repeats=3, quality_passes=2)
        self.assertEqual(
            [(b.condition, b.repeat, b.quality_run) for b in blocks],
            [
                ("bf16", 1, "run1"), ("fp8", 1, "run1"),
                ("fp8", 2, "run2"), ("bf16", 2, "run2"),
                ("bf16", 3, None), ("fp8", 3, None),
            ],
        )

    def test_block_without_quality_runs_only_load_test(self):
        commands = session.block_commands(session.Block("fp8", 3, None), "round3", "http://x")
        self.assertEqual(len(commands), 1)
        self.assertIn("llm_serving_bench.loadgen.run", commands[0])
        self.assertEqual(commands[0][commands[0].index("--repeats") + 1], "3")


class QualityTest(unittest.TestCase):
    def test_questions_file_is_complete(self):
        questions = generate.load_questions(Path(__file__).resolve().parents[1] / CONFIG["quality"]["questions"])
        self.assertEqual(len(questions), 100)
        self.assertEqual(len({q["id"] for q in questions}), 100)

    def test_request_has_system_prompt_and_limits(self):
        body = generate.build_request(CONFIG, "질문")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][1]["content"], "질문")
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 1024)

    def test_record_and_resume(self):
        data = {
            "choices": [{"message": {"content": "답"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 12},
        }
        record = generate.to_record({"id": "q001"}, "bf16", "run1", data, 1.23456)
        self.assertEqual(record["answer"], "답")
        self.assertEqual(record["completion_tokens"], 12)
        self.assertEqual(record["seconds"], 1.235)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "answers.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(generate.done_ids(path), {"q001"})


if __name__ == "__main__":
    unittest.main()
