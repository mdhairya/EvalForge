import tempfile
import unittest
from pathlib import Path

from evalforge.core import (
    Example,
    SentenceRetrieval,
    evaluate,
    exact_match,
    load_dataset,
)


class CoreTests(unittest.TestCase):
    def test_exact_match_accepts_unicode_and_reference_aliases(self):
        example = Example("a", "What state?", ("active", "ON"))
        self.assertEqual(exact_match("  ＯＮ! ", example), 1.0)
        self.assertEqual(exact_match("not on", example), 0.0)

    def test_duplicate_ids_report_line(self):
        row = '{"id":"x","question":"Q","references":["A"]}\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text(row * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r":2: duplicate id"):
                load_dataset(path)

    def test_retrieval_uses_evidence_order_to_break_ties(self):
        model = SentenceRetrieval()
        self.assertEqual(model("pump", ("Pump one. Pump two.",)), "Pump one.")
        self.assertEqual(model("valve", ("Pump one.",)), "")

    def test_aggregates_scores_from_a_complete_run(self):
        data = [
            Example("a", "pump", ("Pump one",), ("Pump one.",)),
            Example("b", "valve", ("closed",), ("Pump two.",)),
        ]
        report = evaluate(data, SentenceRetrieval(), {"exact_match": exact_match})
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["metrics"], {"exact_match": 0.5})
        self.assertEqual(report["examples"][1]["answer"], "")
