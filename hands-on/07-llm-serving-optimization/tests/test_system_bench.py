"""Checks the system-prompt load test: request body, streaming parse, result file format, and the
session switch that runs it."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from llm_serving_bench import session
from llm_serving_bench.analysis import metrics
from llm_serving_bench.config import load_config
from llm_serving_bench.loadgen import system_bench

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "experiment.toml")


class FakeStream(BaseHTTPRequestHandler):
    seen_system = []
    resets = 0

    def do_GET(self):
        body = b'vllm:prefix_cache_queries_total{engine="0"} 100.0\nvllm:prefix_cache_hits_total{engine="0"} 40.0\n'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/reset_prefix_cache":
            FakeStream.resets += 1
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeStream.seen_system.append(body["messages"][0])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for word in ("안녕", "하세요", "."):
            chunk = {"choices": [{"delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.005)
        usage = {"choices": [], "usage": {"prompt_tokens": 70, "completion_tokens": 3}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    def log_message(self, *args):
        pass


class SystemBenchTest(unittest.TestCase):
    def test_body_has_the_system_prompt_and_streams(self):
        body = system_bench.build_body(CONFIG, "m", "질문")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][0]["content"], CONFIG["quality"]["system_prompt"])
        self.assertTrue(body["stream"])
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertEqual(body["temperature"], 0.0)

    def test_question_counts_per_level(self):
        pool = [{"id": f"c{i:04d}", "question": "q"} for i in range(1012)]
        self.assertEqual([len(system_bench.questions_for(pool, c)) for c in (1, 16, 64)], [100, 320, 1012])
        self.assertEqual(system_bench.questions_for(pool, 16)[:100], system_bench.questions_for(pool, 1))

    def test_session_switch(self):
        command = session.block_commands(session.Block("fp8-prefix", 2, None), "r", "http://x", "1,16", True,
                                         "system-prompt")[0]
        self.assertIn("llm_serving_bench.loadgen.system_bench", command)
        self.assertIn("--reset-prefix-cache", command)
        self.assertEqual(command[command.index("--levels") + 1], "1,16")
        default = session.block_commands(session.Block("fp8", 1, None), "r", "http://x")[0]
        self.assertIn("llm_serving_bench.loadgen.run", default)

    def test_end_to_end_against_a_fake_streaming_server(self):
        FakeStream.seen_system.clear()
        FakeStream.resets = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeStream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                env = {**os.environ, "OPENAI_API_KEY": "k", "PYTHONPATH": str(ROOT / "src")}
                # run from a temp copy of the needed files so results/ lands in the temp folder
                t = Path(temp)
                (t / "configs").mkdir()
                (t / "configs" / "experiment.toml").write_text((ROOT / "configs" / "experiment.toml").read_text())
                (t / "dataset" / "eagle").mkdir(parents=True)
                (t / "dataset" / "eagle" / "questions-claude.jsonl").write_text(
                    (ROOT / "dataset" / "eagle" / "questions-claude.jsonl").read_text())
                subprocess.run([sys.executable, "-m", "llm_serving_bench.loadgen.system_bench", "--base-url",
                                f"http://127.0.0.1:{server.server_port}", "--round", "rt", "--condition", "fp8-prefix",
                                "--levels", "1,16", "--reset-prefix-cache"], cwd=t, env=env, check=True,
                               capture_output=True)
                folder = t / "results" / "rt" / "fp8-prefix" / "concurrency"
                data = json.loads((folder / "concurrency-16-rep1.json").read_text())
                self.assertEqual(data["num_prompts"], 320)
                self.assertEqual(len(set(data["question_ids"])), 320)
                one = json.loads((folder / "concurrency-1-rep1.json").read_text())
                self.assertEqual(one["question_ids"], data["question_ids"][:100])  # same order across steps
                self.assertEqual(data["failed"], 0)
                self.assertEqual(data["generated_texts"][0], "안녕하세요.")
                self.assertEqual(len(data["itls"][0]), 2)
                self.assertGreater(data["ttfts"][0], 0)
                self.assertEqual(FakeStream.resets, 2)
                self.assertTrue(all(m["role"] == "system" for m in FakeStream.seen_system))
                run = metrics.summarize_run(folder / "concurrency-16-rep1.json")
                self.assertEqual(run.concurrency, 16)
                self.assertEqual(run.mean_output_tokens, 3)
                self.assertEqual(run.prefix_cache_hit_rate, None)  # fake metrics do not change between snapshots
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
