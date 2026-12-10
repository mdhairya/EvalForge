import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_synthetic_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evalforge.cli",
                    "data/synthetic_qa.jsonl",
                    "--output",
                    str(report),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["count"], 8)
        self.assertEqual(result["metrics"]["exact_match"], 0.75)

    def test_missing_dataset_reports_usage_error(self):
        result = subprocess.run(
            [sys.executable, "-m", "evalforge.cli", "missing.jsonl"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing.jsonl", result.stderr)
