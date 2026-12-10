"""Reference similarity, passage grounding and contradiction-aware consistency."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from evalforge.core import Example


class Embedder(Protocol):
    def __call__(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class NLIProbabilities:
    entailment: float
    contradiction: float

    def __post_init__(self) -> None:
        if (
            not 0 <= self.entailment <= 1
            or not 0 <= self.contradiction <= 1
            or self.entailment + self.contradiction > 1.000001
        ):
            raise ValueError("invalid entailment and contradiction probabilities")


class EntailmentModel(Protocol):
    def __call__(
        self, pairs: Sequence[tuple[str, str]]
    ) -> Sequence[NLIProbabilities]: ...


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not len(left):
        raise ValueError("embedding vectors must have the same nonzero dimension")
    if not all(map(math.isfinite, left)) or not all(map(math.isfinite, right)):
        raise ValueError("embedding contains nonfinite values")
    left_norm, right_norm = math.hypot(*left), math.hypot(*right)
    if not left_norm or not right_norm:
        return 0.0
    score = math.fsum(
        (a / left_norm) * (b / right_norm) for a, b in zip(left, right, strict=True)
    )
    return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class SemanticSimilarity:
    embed: Embedder

    def __call__(self, answer: str, example: Example) -> float:
        if not answer.strip():
            return 0.0
        vectors = self.embed((answer, *example.references))
        if len(vectors) != 1 + len(example.references):
            raise ValueError(
                "embedding backend returned an unexpected number of vectors"
            )
        return max(_cosine(vectors[0], reference) for reference in vectors[1:])


def _claims(answer: str) -> list[str]:
    return [
        claim.strip()
        for claim in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if claim.strip()
    ]


def _evidence_scores(
    model: EntailmentModel, answer: str, evidence: tuple[str, ...]
) -> tuple[float, float]:
    claims = _claims(answer)
    if not claims or not evidence:
        return 0.0, 0.0

    probabilities = model(
        [(passage, claim) for claim in claims for passage in evidence]
    )
    if len(probabilities) != len(claims) * len(evidence):
        raise ValueError("entailment backend returned an unexpected number of scores")

    groundedness, consistency = [], []
    width = len(evidence)
    for start in range(0, len(probabilities), width):
        row = probabilities[start : start + width]
        support = max(score.entailment for score in row)
        contradiction = max(score.contradiction for score in row)
        groundedness.append(support)
        consistency.append(support * (1 - contradiction))
    return math.fsum(groundedness) / len(claims), math.fsum(consistency) / len(claims)


class EvidenceMetrics:
    """Share NLI scores when the evaluator calls both metrics consecutively."""

    def __init__(self, model: EntailmentModel):
        self.model = model
        self._cached: tuple[tuple[str, tuple[str, ...]], tuple[float, float]] | None = (
            None
        )

    def score(self, answer: str, example: Example) -> tuple[float, float]:
        key = (answer, example.evidence)
        cached = self._cached
        if cached is not None and cached[0] == key:
            return cached[1]
        scores = _evidence_scores(self.model, *key)
        self._cached = key, scores
        return scores

    def groundedness(self, answer: str, example: Example) -> float:
        return self.score(answer, example)[0]

    def factual_consistency(self, answer: str, example: Example) -> float:
        return self.score(answer, example)[1]
