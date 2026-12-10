"""Run an evaluation from a JSONL benchmark."""

import argparse
import json
import logging
from pathlib import Path

from evalforge.core import SentenceRetrieval, evaluate, exact_match, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="UTF-8 JSONL benchmark")
    parser.add_argument("--output", type=Path, help="write results to this path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        dataset = load_dataset(args.dataset)
        report = evaluate(dataset, SentenceRetrieval(), {"exact_match": exact_match})
        output = (
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        if args.output:
            args.output.write_text(output, encoding="utf-8")
            logging.info(
                "Wrote %d evaluated examples to %s", report["count"], args.output
            )
        else:
            print(output, end="")
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
