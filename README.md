# EvalForge

EvalForge runs repeatable evaluations of evidence-based question answering with a local, deterministic retrieval baseline. A benchmark row contains a question, acceptable references and optional evidence.

```mermaid
flowchart LR
    A[JSONL benchmark] --> B[Validated examples]
    B --> C[Question and evidence]
    C --> D[Model adapter]
    D --> E[Metric runner]
    B --> E
    E --> F[JSON report]
```

## Run locally

Python 3.11 or later is required. The retrieval baseline uses the standard library.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/evalforge.exe data/synthetic_qa.jsonl --output report.json
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Use the corresponding `.venv/bin/` executables on Linux.

## Data contract

Each UTF-8 JSONL record has a unique nonblank `id`, a nonblank `question`, a nonempty `references` array, and an optional `evidence` array. The bundled fictional industrial fixture was authored for this repository and is covered by the repository license.

## Baseline and measured result

Split the provided evidence into sentences. Select the sentence with the greatest cardinality of the intersection between its distinct normalized tokens and the question tokens. Input order breaks ties. Return an empty answer if there is no overlap. The exact-match metric case-folds and tokenizes the answer and references after Unicode NFKC normalization. Each example scores one when its normalized answer equals any normalized reference. The report averages those indicators.

Local run on Windows 11 with Python 3.12.10 scored **0.750 normalized exact match** on **8** synthetic examples (6 matches). Two answers retrieved the correct sentence but included more text than the reference. The fixture verifies the pipeline and illustrates the brittleness of exact match. Claims about real model quality require a larger dataset with human-reviewed references and evidence.
