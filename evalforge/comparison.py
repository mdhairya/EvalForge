"""Score recorded responses by ID and compare exact matches."""

import json
from pathlib import Path

from evalforge.core import Example, exact_match


def load_answers(path: Path, examples: list[Example]) -> dict[str, str]:
    expected = {ex.id for ex in examples}
    answers = {}
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("answer"), str):
                    raise ValueError("expected object with a string answer")
                key = row.get("id")
                if not isinstance(key, str) or key not in expected:
                    raise ValueError(f"unknown id {key!r}")
                if key in answers:
                    raise ValueError(f"duplicate id {key!r}")
                answers[key] = row["answer"]
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    missing = expected - answers.keys()
    if missing:
        raise ValueError(f"{path}: missing answers for {sorted(missing)!r}")
    return answers


def compare(report: dict, examples: list[Example], baseline: dict[str, str]) -> None:
    counts = {"fixed": 0, "regressed": 0, "passed": 0, "missed": 0}
    for row, ex in zip(report["examples"], examples, strict=True):
        before = exact_match(baseline[ex.id], ex)
        after = row["scores"]["exact_match"]
        status = (
            ("passed" if before else "fixed")
            if after
            else ("regressed" if before else "missed")
        )
        counts[status] += 1
        row.update(status=status, baseline_answer=baseline[ex.id])
    report["comparison"] = {
        **counts,
        "baseline_exact_match": (counts["passed"] + counts["regressed"])
        / len(examples),
    }
