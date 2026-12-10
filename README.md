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

## Optional local neural metrics

Install the optional runtime with `.venv/Scripts/python.exe -m pip install -e ".[local,dev]"`.
Provide an embedding checkpoint and a three-class NLI checkpoint in local directories.
For example, the [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [NLI MiniLM model card](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768)
describe suitable Apache-2.0 weights. Keep downloaded weights under the ignored
`checkpoints/` directory and record the model revisions for comparisons.

```powershell
.venv/Scripts/hf.exe download sentence-transformers/all-MiniLM-L6-v2 config.json config_sentence_transformers.json sentence_bert_config.json modules.json 1_Pooling/config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir checkpoints/minilm
.venv/Scripts/hf.exe download cross-encoder/nli-MiniLM2-L6-H768 config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt model.safetensors --revision b95119ce93d3e065de6214e38cd4a97b0f2f2c6d --local-dir checkpoints/nli
.venv/Scripts/evalforge.exe data/synthetic_qa.jsonl --embedding-model checkpoints/minilm --nli-model checkpoints/nli --entailment-index 1 --contradiction-index 0 --device cpu
```

- **Semantic similarity** takes the largest cosine similarity across reference
  embeddings and clips it to [0, 1].
- **Groundedness** averages the highest passage-to-claim entailment probability
  for each answer sentence.
- **Factual consistency** averages the same per-claim support multiplied by
  one minus the strongest contradiction probability across passages. Neutral
  evidence contributes little support. An empty answer or collection of
  evidence receives zero on these evidence metrics.

The claim splitter uses sentence and line boundaries. Claims that depend on
multiple passages, negation, domain vocabulary or context beyond the model's
input length can receive misleading scores. Treat the NLI output as evidence
for debugging and calibrate against reviewed examples before making release
decisions.

Set `--device auto` to use CUDA when the installed PyTorch build detects it.
Batch size is selected from current free GPU memory and capped at 32. Native
BF16 is enabled on compatible CUDA devices. The heuristic leaves headroom
for other processes, and long inputs or large checkpoints can still exhaust memory.

The offline CPU run used Python 3.12.10, PyTorch 2.15.0+cpu and
Sentence Transformers 5.7.0. It scored **0.7500 exact match**, **0.9109 semantic
similarity**, **0.8493 groundedness** and **0.8112 factual consistency** across
the eight synthetic examples. Each metric has its own scale. The neural
scores describe agreement with these checkpoints on this fixture.
