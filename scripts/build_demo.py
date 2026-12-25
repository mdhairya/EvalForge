"""Build the public GitHub Pages demo using only the bundled synthetic fixtures."""

from pathlib import Path

from evalforge.board import build, render


def build_page() -> str:
    data = Path(__file__).resolve().parents[1] / "data"
    demo = build(
        data / "synthetic_qa.jsonl",
        [data / f"{name}.jsonl" for name in ("before", "after", "alternate")],
    )
    demo["demo"] = True
    page = render(demo).replace(
        "<title>",
        '<meta name="description" content="Compare LLM answers in your browser. Find regressions, inspect evidence and score JSONL runs locally with EvalForge."><title>',
        1,
    )
    return page


if __name__ == "__main__":
    Path("docs/index.html").write_text(build_page(), encoding="utf8", newline="\n")
