import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evalforge.comparison import load_answers
from evalforge.core import Example, evaluate, exact_match
from evalforge.report import render

ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.answers = self.folder / "answers.jsonl"
        self.examples = [Example("a", "same", ("one",)), Example("b", "same", ("two",))]

    def test_alignment_by_id_with_repeated_question(self):
        self.answers.write_text('{"id":"b","answer":"two"}\n{"id":"a","answer":"one"}')
        result = evaluate(
            self.examples,
            load_answers(self.answers, self.examples),
            {"exact_match": exact_match},
        )
        self.assertEqual(result["metrics"]["exact_match"], 1)

    def test_invalid_predictions(self):
        row = '{"id":"a","answer":""}\n'
        for data, msg in [
            (row, "missing answers"),
            (row * 2, ":2: duplicate"),
            ('{"id":"x","answer":""}', "unknown id"),
            ('{"id":"a","answer":42}', "string answer"),
            ("invalid", ":1:"),
        ]:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, msg):
                self.answers.write_text(data)
                load_answers(self.answers, self.examples)

    def test_html_escapes_generated_text(self):
        result = evaluate(
            self.examples,
            {"a": "</script><script>alert(1)</script>", "b": ""},
            {"exact_match": exact_match},
        )
        html = render(result, self.examples)
        self.assertNotIn("<script>alert", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("Empty answer", html)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "evalforge.cli", "data/synthetic_qa.jsonl", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_regression_even_when_mean_improves(self):
        page = self.folder / "review.html"
        run = self.cli(
            "--baseline",
            "data/before.jsonl",
            "--predictions",
            "data/after.jsonl",
            "--html",
            page,
            "--fail-on-regression",
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        data = json.loads(run.stdout)
        self.assertEqual(
            data["comparison"],
            dict(fixed=2, regressed=1, passed=5, missed=0, baseline_exact_match=0.75),
        )
        self.assertEqual(data["metrics"]["exact_match"], 0.875)
        self.assertIn("plant-06", page.read_text(encoding="utf-8"))

    def test_unchanged_passes(self):
        self.assertEqual(
            self.cli(
                "--baseline", "data/before.jsonl", "--fail-on-regression"
            ).returncode,
            0,
        )

    def test_guardrails(self):
        self.assertEqual(self.cli("--fail-on-regression").returncode, 2)
        self.answers.write_text("keep")
        self.assertEqual(
            self.cli("--predictions", self.answers, "--html", self.answers).returncode,
            2,
        )
        self.assertEqual(self.answers.read_text(), "keep")
