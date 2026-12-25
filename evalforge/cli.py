"""Run an evaluation from a JSONL benchmark."""

import argparse
import json
import logging
from pathlib import Path

from evalforge.checkpoint import collect
from evalforge.comparison import compare, load_answers
from evalforge.core import SentenceRetrieval, evaluate, exact_match, load_dataset
from evalforge.local_metrics import LocalEmbedder, LocalEntailmentModel
from evalforge.metrics import EvidenceMetrics, SemanticSimilarity
from evalforge.providers import Provider
from evalforge.report import render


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
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--ollama", metavar="MODEL", help="query Ollama on localhost:11434"
    )
    source.add_argument(
        "--openai",
        metavar="MODEL",
        help="send questions and evidence to OpenAI (billable)",
    )
    parser.add_argument(
        "--save-predictions", type=Path, help="save reusable JSONL answers"
    )
    source.add_argument(
        "--predictions",
        type=Path,
        help="JSONL answers keyed by id instead of retrieval",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="previous JSONL answers for exact-match comparison",
    )
    parser.add_argument("--html", type=Path, help="write an offline review page")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 if any previously matched answer fails",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="save and resume live answers at this private path",
    )
    args = parser.parse_args()
    if args.checkpoint and not (args.ollama or args.openai):
        parser.error("--checkpoint requires --ollama or --openai")
    if args.fail_on_regression and not args.baseline:
        parser.error("--fail-on-regression requires --baseline")
    paths = [
        p.resolve()
        for p in (args.output, args.html, args.save_predictions, args.checkpoint)
        if p
    ]
    if len(set(paths)) != len(paths) or any(
        p and p.resolve() in paths
        for p in (args.dataset, args.predictions, args.baseline)
    ):
        parser.error("use distinct input and output paths")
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
        baseline = load_answers(args.baseline, dataset) if args.baseline else None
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
        if args.openai is not None:
            model = Provider("openai", args.openai)
        elif args.ollama is not None:
            model = Provider("ollama", args.ollama)
        elif args.predictions:
            model = load_answers(args.predictions, dataset)
        else:
            model = SentenceRetrieval()
        source_model = (
            collect(args.checkpoint, dataset, model) if args.checkpoint else model
        )
        report = evaluate(dataset, source_model, metrics)
        if isinstance(model, Provider):
            report["provider"] = model.provider
            report["model"] = model.model
        if baseline:
            compare(report, dataset, baseline)
        if args.save_predictions:
            with args.save_predictions.open("w", encoding="utf-8") as dest:
                for row in report["examples"]:
                    print(
                        json.dumps(
                            {"id": row["id"], "answer": row["answer"]},
                            ensure_ascii=False,
                        ),
                        file=dest,
                    )
        output = (
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        if args.html:
            args.html.write_text(render(report, dataset), encoding="utf-8")
        if args.output:
            args.output.write_text(output, encoding="utf-8")
            logging.info(
                "Wrote %d evaluated examples to %s", report["count"], args.output
            )
        else:
            print(output, end="")
        if args.fail_on_regression and report["comparison"]["regressed"]:
            parser.exit(
                1, "Exact-match regression detected. See report for affected IDs.\n"
            )
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
