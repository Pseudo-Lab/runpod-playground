"""GPU 없이 레시피 파일 구성을 확인한다."""
import ast
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook_code():
    nb = json.loads((ROOT / "busan_finetune.ipynb").read_text(encoding="utf-8"))
    return nb, "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def train_defaults():
    tree = ast.parse((ROOT / "train.py").read_text(encoding="utf-8"))
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            if node.args and "default" in kw and isinstance(kw["default"], ast.Constant):
                defaults[node.args[0].value] = kw["default"].value
    return defaults


class DatasetTest(unittest.TestCase):
    def test_sixty_question_answer_pairs(self):
        lines = [l for l in (ROOT / "busan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(lines), 60)
        questions = set()
        for line in lines:
            row = json.loads(line)
            self.assertEqual(set(row), {"q", "a"})
            self.assertTrue(row["q"].strip() and row["a"].strip())
            questions.add(row["q"])
        self.assertEqual(len(questions), 60, "중복 질문이 있습니다")

    def test_demo_questions_are_not_in_training_data(self):
        questions = {json.loads(l)["q"] for l in (ROOT / "busan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        for q in ["GPU가 딥러닝에 왜 필요해?", "파이썬에서 리스트는 뭐야?"]:
            self.assertNotIn(q, questions)


class NotebookTest(unittest.TestCase):
    def test_outputs_are_cleared(self):
        nb, _ = notebook_code()
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

    def test_same_settings_as_train_script(self):
        _, code = notebook_code()
        d = train_defaults()
        self.assertIn(f'MODEL = "{d["--model"]}"', code)
        self.assertIn(f"EPOCHS = {d['--epochs']}", code)
        self.assertIn(f"BATCH_SIZE = {d['--batch-size']}", code)
        self.assertEqual(float(re.search(r"^LR = (\S+)", code, re.M).group(1)), d["--lr"])
        self.assertIn(f"SEED = {d['--seed']}", code)
        self.assertIn(f"r={d['--rank']},", code)
        self.assertIn(f"lora_alpha={d['--alpha']},", code)


class ScriptTest(unittest.TestCase):
    def test_scripts_parse(self):
        for name in ["train.py", "ask.py"]:
            ast.parse((ROOT / name).read_text(encoding="utf-8"))

    def test_evidence_matches_readme(self):
        ev = json.loads((ROOT / "evidence" / "talk-run-2026-11-18.json").read_text(encoding="utf-8"))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(len(ev["history"]), 64)
        self.assertIn(f'{ev["train_seconds"]}초', readme)
        self.assertIn(f'{ev["peak_gpu_gb"]}GB', readme)
        first, last = ev["history"][0][1], ev["history"][-1][1]
        self.assertRegex(readme, re.escape(f"{first} → {last:.3f}"))


if __name__ == "__main__":
    unittest.main()
