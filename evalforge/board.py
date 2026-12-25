"""Compare two or more saved answer sets in a portable HTML dashboard."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evalforge.comparison import load_answers
from evalforge.core import Example, exact_match, load_dataset, tokens


def token_f1(answer: str, example: Example) -> float:
    predicted = Counter(tokens(answer))
    if not predicted:
        return 0.0
    best = 0.0
    for reference in example.references:
        expected = Counter(tokens(reference))
        common = (predicted & expected).total()
        best = max(best, 2 * common / (predicted.total() + expected.total()))
    return best


def build(dataset: Path, paths: list[Path]) -> dict:
    if len(paths) < 2 or len({p.stem for p in paths}) != len(paths):
        raise ValueError("provide at least two runs with distinct file stems")
    examples = load_dataset(dataset)
    runs = []
    for path in paths:
        answers = load_answers(path, examples)
        cells = []
        for ex in examples:
            answer = answers[ex.id]
            cells.append(
                dict(
                    answer=answer,
                    match=exact_match(answer, ex),
                    f1=token_f1(answer, ex),
                )
            )
        runs.append(
            dict(
                name=path.stem,
                cells=cells,
                exact=sum(c["match"] for c in cells) / len(cells),
                f1=sum(c["f1"] for c in cells) / len(cells),
            )
        )
    return dict(dataset=dataset.name, cases=[vars(e) for e in examples], runs=runs)


def render(data: dict) -> str:
    # JS lowercasing lacks full Unicode case folding (e.g. German sharp S).
    folds = {
        ch: ch.casefold()
        for ch in map(chr, range(0x110000))
        if ch.casefold() != ch.lower()
    }
    importer = Path(__file__).with_name("import.js").read_text(encoding="utf-8-sig")
    importer = importer.replace("__FOLDS__", json.dumps(folds))
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    return (
        Path(__file__)
        .with_name("board.html")
        .read_text(encoding="utf8")
        .replace("/*IMPORT*/", importer)
        .replace("__DATA__", payload, 1)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    targets = [p.resolve() for p in [args.html, args.json] if p]
    if len(set(targets)) != len(targets) or any(
        p.resolve() in targets for p in [args.dataset, *args.runs]
    ):
        parser.error("use distinct output paths separate from inputs")
    try:
        data = build(args.dataset, args.runs)
        args.html.write_text(render(data), encoding="utf8")
        if args.json:
            args.json.write_text(json.dumps(data, indent=2), encoding="utf8")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
