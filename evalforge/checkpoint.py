"""Resume provider runs only when the request configuration still matches."""

import hashlib
import json
from pathlib import Path

from evalforge.core import Example
from evalforge.providers import PROMPT, Provider


def collect(path: Path, examples: list[Example], model: Provider) -> dict[str, str]:
    config = [
        model.provider,
        model.model,
        PROMPT,
        [(e.id, e.question, e.evidence) for e in examples],
    ]
    digest = hashlib.sha256(json.dumps(config).encode()).hexdigest()
    header = {"version": 1, "request_sha256": digest}
    answers = {}
    if path.exists():
        with path.open(encoding="utf-8") as source:
            if json.loads(source.readline()) != header:
                raise ValueError(
                    "checkpoint differs from this run; choose a fresh path"
                )
            for i, line in enumerate(source):
                row = json.loads(line)
                if (
                    i >= len(examples)
                    or not isinstance(row, dict)
                    or row.get("id") != examples[i].id
                    or not isinstance(row.get("answer"), str)
                    or not row["answer"].strip()
                ):
                    raise ValueError(f"invalid checkpoint record at line {i + 2}")
                answers[row["id"]] = row["answer"]
    else:
        with path.open("x", encoding="utf-8") as dest:
            print(json.dumps(header), file=dest)
    if len(answers) == len(examples):
        return answers
    with path.open("rb") as source:
        source.seek(-1, 2)
        needs_newline = source.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as dest:
        if needs_newline:
            print(file=dest)
        for e in examples[len(answers) :]:
            answer = model(e.question, e.evidence)
            print(json.dumps({"id": e.id, "answer": answer}), file=dest, flush=True)
            answers[e.id] = answer
    return answers
