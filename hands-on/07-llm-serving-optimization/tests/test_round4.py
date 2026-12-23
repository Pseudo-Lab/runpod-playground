"""Checks the round 4 pieces: prefix caching conditions, level selection, cache reset and hit rate."""
import tempfile
import unittest
from pathlib import Path

from llm_serving_bench import conditions, session
from llm_serving_bench.analysis import metrics
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import plan

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment.toml")


class PrefixConditionsTest(unittest.TestCase):
    def test_enable_flag_comes_after_the_common_disable_flag(self):
        for name in ("bf16-prefix", "fp8-prefix"):
            args = conditions.server_args(CONFIG, name)
            self.assertEqual(args[0], "--no-enable-prefix-caching")
            self.assertEqual(args[-1], "--enable-prefix-caching")
        self.assertIn("fp8", conditions.server_args(CONFIG, "fp8-prefix"))
        self.assertNotIn("--quantization", conditions.server_args(CONFIG, "bf16-prefix"))

    def test_only_prefix_conditions_reset_and_get_dev_mode(self):
        for name in ("bf16-prefix", "fp8-prefix"):
            self.assertTrue(CONFIG["conditions"][name]["reset_prefix_cache"])
            self.assertEqual(session.condition_env(CONFIG, name), {"VLLM_SERVER_DEV_MODE": "1"})
        for name in ("bf16", "fp8"):
            self.assertFalse(CONFIG["conditions"][name].get("reset_prefix_cache", False))
            self.assertEqual(session.condition_env(CONFIG, name), {})


class LevelSelectionTest(unittest.TestCase):
    def test_selected_levels_keep_config_order(self):
        steps = plan.concurrency_steps(CONFIG, levels=[64, 1])
        self.assertEqual([s.max_concurrency for s in steps], [1, 64, 1, 64, 1, 64])
        self.assertEqual([s.num_prompts for s in steps[:2]], [100, 1280])
        self.assertEqual(steps[1].filename, "concurrency-64-rep1.json")

    def test_level_not_in_config_is_rejected(self):
        with self.assertRaises(ValueError):
            plan.concurrency_steps(CONFIG, levels=[1, 3])

    def test_block_passes_levels_and_reset(self):
        commands = session.block_commands(
            session.Block("fp8-prefix", 1, None), "round4-prefix", "http://x", levels="1,64", reset_cache=True
        )
        self.assertEqual(len(commands), 1)
        command = commands[0]
        self.assertEqual(command[command.index("--levels") + 1], "1,64")
        self.assertIn("--reset-prefix-cache", command)

    def test_block_without_options_is_unchanged(self):
        command = session.block_commands(session.Block("fp8", 1, None), "round3", "http://x")[0]
        self.assertNotIn("--levels", command)
        self.assertNotIn("--reset-prefix-cache", command)


class HitRateTest(unittest.TestCase):
    def write(self, folder: Path, name: str, queries: float, hits: float) -> Path:
        path = folder / name
        path.write_text(
            f'vllm:prefix_cache_queries_total{{engine="0"}} {queries}\n'
            f'vllm:prefix_cache_hits_total{{engine="0"}} {hits}\n',
            encoding="utf-8",
        )
        return path

    def test_hit_rate_is_the_difference_between_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            before = self.write(Path(temp), "before.prom", 1000, 100)
            after = self.write(Path(temp), "after.prom", 3000, 600)
            self.assertAlmostEqual(metrics.prefix_cache_hit_rate(before, after), 0.25)

    def test_no_lookups_means_caching_was_off(self):
        with tempfile.TemporaryDirectory() as temp:
            before = self.write(Path(temp), "before.prom", 0, 0)
            after = self.write(Path(temp), "after.prom", 0, 0)
            self.assertIsNone(metrics.prefix_cache_hit_rate(before, after))

    def test_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            after = self.write(Path(temp), "after.prom", 10, 1)
            self.assertIsNone(metrics.prefix_cache_hit_rate(Path(temp) / "none.prom", after))


if __name__ == "__main__":
    unittest.main()
