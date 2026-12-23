"""Checks the round 5 pieces: speculative decoding conditions, served model per condition,
repeat count, skipping finished blocks, and the acceptance metrics."""
import json
import shlex
import tempfile
import unittest
from pathlib import Path

from llm_serving_bench import conditions, session
from llm_serving_bench.analysis import metrics
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment.toml")
TARGET = "kakaocorp/kanana-1.5-8b-instruct-2505"
DRAFT = "kakaocorp/kanana-1.5-2.1b-instruct-2505"


def spec_config(name: str) -> dict:
    args = conditions.server_args(CONFIG, name)
    return json.loads(args[args.index("--speculative-config") + 1])


class SpecConditionsTest(unittest.TestCase):
    def test_bf16_draft_conditions(self):
        for k in (1, 2, 3):
            name = f"fp8-draft-bf16-k{k}"
            args = conditions.server_args(CONFIG, name)
            self.assertEqual(args[:3], ["--no-enable-prefix-caching", "--quantization", "fp8"])
            self.assertEqual(
                spec_config(name), {"method": "draft_model", "model": DRAFT, "num_speculative_tokens": k}
            )
            self.assertEqual(conditions.model_name(CONFIG, name), TARGET)

    def test_fp8_draft_conditions_quantize_the_draft(self):
        for k in (1, 2, 3):
            config = spec_config(f"fp8-draft-fp8-k{k}")
            self.assertEqual(config["quantization"], "fp8")
            self.assertEqual(config["num_speculative_tokens"], k)

    def test_json_survives_the_shell(self):
        printed = shlex.join(conditions.server_args(CONFIG, "fp8-draft-bf16-k2"))
        self.assertEqual(shlex.split(printed), conditions.server_args(CONFIG, "fp8-draft-bf16-k2"))

    def test_draft_alone_serves_the_draft(self):
        self.assertEqual(conditions.model_name(CONFIG, "draft-bf16"), DRAFT)
        self.assertEqual(conditions.server_args(CONFIG, "draft-bf16"), ["--no-enable-prefix-caching"])
        self.assertIn("fp8", conditions.server_args(CONFIG, "draft-fp8"))

    def test_load_test_uses_the_served_model(self):
        step = plan.concurrency_steps(CONFIG, [1], [1])[0]
        command = plan.build_command(CONFIG, step, "http://x", Path("r"), DRAFT)
        self.assertEqual(command[command.index("--model") + 1], DRAFT)
        self.assertEqual(command[command.index("--tokenizer") + 1], DRAFT)
        default = plan.build_command(CONFIG, step, "http://x", Path("r"))
        self.assertEqual(default[default.index("--model") + 1], TARGET)


class SessionRepeatsTest(unittest.TestCase):
    def test_repeat_count_and_finished_blocks(self):
        with tempfile.TemporaryDirectory() as temp:
            cwd = Path.cwd()
            try:
                import os

                os.chdir(temp)
                block = session.Block("fp8-draft-bf16-k2", 1, None)
                self.assertFalse(session.block_done(CONFIG, block, "round5", "1,32"))
                folder = plan.result_dir("round5", "fp8-draft-bf16-k2")
                folder.mkdir(parents=True)
                (folder / "concurrency-1-rep1.json").write_text("{}")
                self.assertFalse(session.block_done(CONFIG, block, "round5", "1,32"))
                (folder / "concurrency-32-rep1.json").write_text("{}")
                self.assertTrue(session.block_done(CONFIG, block, "round5", "1,32"))
                self.assertFalse(session.block_done(CONFIG, session.Block("fp8-draft-bf16-k2", 2, None), "round5", "1,32"))
                self.assertFalse(session.block_done(CONFIG, session.Block("fp8-draft-bf16-k2", 1, "run1"), "round5", "1,32"))
            finally:
                os.chdir(cwd)

    def test_one_repeat_keeps_the_given_order(self):
        blocks = session.schedule(["fp8-draft-bf16-k2", "fp8-draft-bf16-k1", "fp8-draft-bf16-k3"], 1, 0)
        self.assertEqual([b.condition for b in blocks], ["fp8-draft-bf16-k2", "fp8-draft-bf16-k1", "fp8-draft-bf16-k3"])


class SpecMetricsTest(unittest.TestCase):
    def write(self, folder: Path, name: str, drafts: float, proposed: float, accepted: float, per_pos: list[float]) -> Path:
        lines = [
            f'vllm:spec_decode_num_drafts_total{{engine="0"}} {drafts}',
            f'vllm:spec_decode_num_draft_tokens_total{{engine="0"}} {proposed}',
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {accepted}',
        ]
        lines += [
            f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{i}"}} {v}'
            for i, v in enumerate(per_pos)
        ]
        path = folder / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_rates_are_differences_between_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            before = self.write(Path(temp), "b.prom", 10, 20, 10, [6, 4])
            after = self.write(Path(temp), "a.prom", 110, 220, 160, [86, 64])
            stats = metrics.spec_decode_stats(before, after)
            self.assertEqual(stats.drafts, 100)
            self.assertEqual(stats.draft_tokens, 200)
            self.assertEqual(stats.accepted_tokens, 150)
            self.assertAlmostEqual(stats.acceptance_rate, 0.75)
            self.assertAlmostEqual(stats.mean_acceptance_length, 2.5)
            self.assertEqual([round(x, 2) for x in stats.per_position], [0.8, 0.6])

    def test_no_drafts_means_off(self):
        with tempfile.TemporaryDirectory() as temp:
            before = self.write(Path(temp), "b.prom", 0, 0, 0, [])
            after = self.write(Path(temp), "a.prom", 0, 0, 0, [])
            self.assertIsNone(metrics.spec_decode_stats(before, after))

    def test_round3_files_have_no_spec_decode(self):
        root = Path(__file__).resolve().parents[1] / "results" / "round3" / "fp8" / "concurrency"
        if not root.exists():
            self.skipTest("round 3 results not present")
        self.assertIsNone(
            metrics.spec_decode_stats(
                root / "concurrency-1-rep1.metrics_before.prom", root / "concurrency-1-rep1.metrics_after.prom"
            )
        )


if __name__ == "__main__":
    unittest.main()
