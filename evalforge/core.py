"""Typed benchmark records and a deterministic retrieval baseline."""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    references: tuple[str, ...]
    evidence: tuple[str, ...] = ()


class Model(Protocol):
    def __call__(self, question: str, evidence: tuple[str, ...]) -> str: ...


Metric = Callable[[str, Example], float]


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+", normalized)


def exact_match(answer: str, example: Example) -> float:
    normalized = normalize(answer)
    return float(
        bool(normalized)
        and any(normalized == normalize(reference) for reference in example.references)
    )


class SentenceRetrieval:
    """Select the sentence with the most distinct terms shared with the query."""

    def __call__(self, question: str, evidence: tuple[str, ...]) -> str:
        terms = set(tokens(question))
        candidates = [
            sentence.strip()
            for passage in evidence
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage)
            if sentence.strip()
        ]
        best = max(
            candidates,
            key=lambda sentence: len(terms & set(tokens(sentence))),
            default="",
        )
        return best if terms & set(tokens(best)) else ""


def _strings(value: object, field: str, *, required: bool = True) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or (required and not value)
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{field} must be an array of nonblank strings")
    return tuple(value)


def load_dataset(path: Path) -> list[Example]:
    """Parse a UTF-8 JSONL dataset and report the source line of invalid records."""
    examples = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                identifier, question = row.get("id"), row.get("question")
                if not isinstance(identifier, str) or not identifier.strip():
                    raise ValueError("id must be a nonblank string")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("question must be a nonblank string")
                if identifier in seen:
                    raise ValueError(f"duplicate id {identifier!r}")
                example = Example(
                    identifier,
                    question,
                    _strings(row.get("references"), "references"),
                    _strings(row.get("evidence", []), "evidence", required=False),
                )
                seen.add(identifier)
                examples.append(example)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: dataset contains no examples")
    return examples


def evaluate(
    examples: list[Example],
    model: Model | dict[str, str],
    metrics: dict[str, Metric],
) -> dict:
    """Produce per-example scores and macro means without exposing references to the model."""
    if not examples or not metrics:
        raise ValueError("evaluation needs at least one example and one metric")
    rows = []
    totals: Counter[str] = Counter()
    for example in examples:
        answer = (
            model[example.id]
            if isinstance(model, dict)
            else model(example.question, example.evidence)
        )
        scores = {name: metric(answer, example) for name, metric in metrics.items()}
        totals.update(scores)
        rows.append({"id": example.id, "answer": answer, "scores": scores})
    return {
        "count": len(rows),
        "metrics": {name: totals[name] / len(rows) for name in metrics},
        "examples": rows,
    }
