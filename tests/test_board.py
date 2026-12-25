import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from evalforge.board import build, render, token_f1
from evalforge.checkpoint import collect
from evalforge.core import Example

DATA = Path(__file__).resolve().parents[1] / "data"


class BoardTests(unittest.TestCase):
    def test_overlap_uses_multiplicity_and_best_alias(self):
        e = Example("a", "test", ("zzz", "one two"))
        self.assertAlmostEqual(token_f1("ONE ONE TWO", e), 0.8)
        self.assertEqual(token_f1("", e), 0)
        self.assertEqual(token_f1("ＯＮＥ two!", e), 1)

    def test_board_three_runs(self):
        data = build(
            DATA / "synthetic_qa.jsonl",
            [DATA / f"{n}.jsonl" for n in ("before", "after", "alternate")],
        )
        self.assertEqual([r["exact"] for r in data["runs"]], [0.75, 0.875, 0.75])
        self.assertFalse(data["runs"][1]["cells"][5]["match"])
        self.assertIn("plant-06", render(data))

    def test_embedded_text_cannot_break_out(self):
        attack = "</script><script>alert(1)</script>"
        html = render({"attack": attack})
        self.assertNotIn(attack, html)
        self.assertIn(r"\u003c/script>", html)

    def test_duplicate_run_names(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            build(DATA / "synthetic_qa.jsonl", [DATA / "before.jsonl"] * 2)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "resume.jsonl"
        self.examples = [Example(k, k, ("a",)) for k in ("1", "2")]
        self.model = Mock(provider="ollama", model="test", return_value="a")

    def run_saved(self):
        return collect(self.path, self.examples, self.model)

    def test_resume_after_failure(self):
        self.model.side_effect = ["first", RuntimeError("offline"), "second"]
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.run_saved()
        self.assertEqual(self.run_saved(), {"1": "first", "2": "second"})
        self.model.assert_called_with("2", ())
        self.run_saved()
        self.assertEqual(self.model.call_count, 3)

    def test_mismatch_before_requests(self):
        self.run_saved()
        self.model.reset_mock()
        self.model.model = "new"
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_saved()
        self.model.assert_not_called()

    def test_changed_evidence(self):
        self.run_saved()
        self.examples[0] = Example("1", "1", ("a",), ("different",))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_saved()

    def test_corrupt_record(self):
        self.run_saved()
        lines = self.path.read_text().splitlines()
        lines[1] = json.dumps({"id": "other", "answer": "invalid"})
        self.path.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.run_saved()
