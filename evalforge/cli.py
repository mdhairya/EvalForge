"""Run an evaluation from a JSONL benchmark."""

import argparse
import json
import logging
from pathlib import Path

from evalforge.core import SentenceRetrieval, evaluate, exact_match, load_dataset
from evalforge.local_metrics import LocalEmbedder, LocalEntailmentModel
from evalforge.metrics import EvidenceMetrics, SemanticSimilarity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="UTF-8 JSONL benchmark")
    parser.add_argument("--output", type=Path, help="write results to this path")
    parser.add_argument(
        "--embedding-model", type=Path, help="local embedding checkpoint"
    )
    parser.add_argument(
        "--nli-model", type=Path, help="local three-class NLI checkpoint"
    )
    parser.add_argument("--entailment-index", type=int, choices=range(3))
    parser.add_argument("--contradiction-index", type=int, choices=range(3))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.nli_model and (
        args.entailment_index is None or args.contradiction_index is None
    ):
        parser.error("--nli-model requires both NLI class indices")
    if not args.nli_model and (
        args.entailment_index is not None or args.contradiction_index is not None
    ):
        parser.error("NLI class indices require --nli-model")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        dataset = load_dataset(args.dataset)
        metrics = {"exact_match": exact_match}
        if args.embedding_model:
            metrics["semantic_similarity"] = SemanticSimilarity(
                LocalEmbedder(args.embedding_model, args.device)
            )
        if args.nli_model:
            evidence = EvidenceMetrics(
                LocalEntailmentModel(
                    args.nli_model,
                    args.device,
                    args.entailment_index,
                    args.contradiction_index,
                )
            )
            metrics["groundedness"] = evidence.groundedness
            metrics["factual_consistency"] = evidence.factual_consistency
        report = evaluate(dataset, SentenceRetrieval(), metrics)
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
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
