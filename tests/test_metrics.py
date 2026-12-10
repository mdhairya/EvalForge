import math
import unittest

from evalforge.core import Example
from evalforge.metrics import EvidenceMetrics, NLIProbabilities, SemanticSimilarity


class SemanticMetricsTests(unittest.TestCase):
    def test_cosine_selects_best_reference(self):
        metric = SemanticSimilarity(lambda texts: [[3, 4], [4, -3], [0, 8]])
        example = Example("a", "What?", ("reference one", "reference two"))
        self.assertAlmostEqual(metric("answer", example), 0.8)
        self.assertEqual(metric("", example), 0.0)

    def test_zero_and_nonfinite_vectors(self):
        example = Example("a", "What?", ("reference",))
        self.assertEqual(SemanticSimilarity(lambda texts: [[0], [1]])("a", example), 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            SemanticSimilarity(lambda texts: [[math.nan], [1]])("a", example)

    def test_claim_coverage_and_conflicting_evidence(self):
        calls = []

        def predict(pairs):
            calls.append(pairs)
            return [
                NLIProbabilities(0.9, 0.05),
                NLIProbabilities(0.1, 0.8),
                NLIProbabilities(0.3, 0.1),
                NLIProbabilities(0.2, 0.1),
            ]

        example = Example("a", "What?", ("answer",), ("first", "second"))
        metric = EvidenceMetrics(predict)
        answer = "One fact. Another fact."
        self.assertAlmostEqual(metric.groundedness(answer, example), 0.6)
        self.assertAlmostEqual(metric.factual_consistency(answer, example), 0.225)
        self.assertEqual(
            calls,
            [
                [
                    ("first", "One fact."),
                    ("second", "One fact."),
                    ("first", "Another fact."),
                    ("second", "Another fact."),
                ]
            ],
        )
        self.assertEqual(metric.score(answer, Example("b", "What?", ("a",))), (0, 0))
        self.assertEqual(metric.score("", example), (0, 0))

    def test_invalid_probability_and_backend_output_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "probabilities"):
            NLIProbabilities(0.8, 0.8)
        with self.assertRaisesRegex(ValueError, "unexpected number"):
            EvidenceMetrics(lambda pairs: []).score(
                "answer", Example("a", "What?", ("answer",), ("evidence",))
            )
