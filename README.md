# EvalForge

**[Try EvalForge live →](https://mdhairya.github.io/EvalForge/)** · No download, sign-in or API key needed.

**Catch broken answers even when your QA score goes up.**

Compare saved runs from any LLM or RAG pipeline. EvalForge scores them locally, shows exactly which questions regressed, and can fail a CI job on a single lost match. The default workflow needs Python 3.11+ and no API keys, model downloads, or third-party packages.

## Compare three runs in your browser

[Open the live demo](https://mdhairya.github.io/EvalForge/) and select **Show the regression**. The score climbs from 75% to 87.5%, but one answer confuses the purge time with the drying time. Select **Reset demo** to start over.

Drop one benchmark and two or more answer files together. Files are processed in your browser. **Save HTML** includes all questions, answers and evidence. Only share reports with people who should see that data.

Prefer to work offline? [Download the standalone dashboard](https://github.com/mdhairya/EvalForge/releases/download/v0.4.0/EvalForge.html) or generate one with Python below.

![EvalForge ranking three synthetic runs and showing the newly incorrect answer](docs/board.png)

```sh
git clone https://github.com/mdhairya/EvalForge.git
cd EvalForge
python -m evalforge.board data/synthetic_qa.jsonl data/before.jsonl data/after.jsonl data/alternate.jsonl --html board.html --json board.json
```

Open **board.html** locally. Choose any baseline and candidate. Select **Regressed** to see which answers broke. Expand a case for evidence and all model outputs. **Export filtered JSONL** downloads the matching benchmark cases across all pages, ready to rerun with a live model. The sample runs are hand-authored examples, not live model measurements.

Use two or more answer files with distinct file stems. The first two set the initial comparison. Exact match determines the ranking, with mean token F1 as the tiebreaker. For each answer, token F1 is twice the number of shared normalized tokens, counting repeats, divided by the combined token count, taking the best reference. Empty answers score zero. In the demo, the wrong duration still scores 83.3% F1. Overlap alone cannot establish correctness.

After installation, use `evalforge-board` in place of `python -m evalforge.board`. The self-contained dashboard needs JavaScript. HTML and optional JSON include all inputs and answers, so treat both as private when using sensitive data.

## Run a two-way CI check

From the repository root, generate the report below. Add `--fail-on-regression` to return exit code 1 on the bundled regression.

```sh
python -m evalforge.cli data/synthetic_qa.jsonl --baseline data/before.jsonl --predictions data/after.jsonl --html review.html --output scores.json
```

Open **review.html** in your browser. In this synthetic example, two fixes lift exact match from 75% to 87.5%. One answer quietly gets worse. The new answer confuses a 20-second purge with a 45-second drying cycle. Select **Regressed** and expand the evidence to see why.

![EvalForge report highlighting a wrong duration despite a higher overall score](docs/review.png)

## Run Ollama or OpenAI directly

Use a local model already installed in [Ollama](https://docs.ollama.com/api/chat). Start Ollama on port 11434 and replace `llama3.2` with your model name.

```sh
python -m evalforge.cli data/synthetic_qa.jsonl --ollama llama3.2 --save-predictions local.jsonl --output local.json
```

To compare against [OpenAI Responses](https://developers.openai.com/api/docs/guides/text), set `OPENAI_API_KEY` in your environment and choose a model available to your API account. **This sends each question and its evidence to OpenAI and can incur API charges.** References stay local. EvalForge requests `store=false`. Use only data you have permission to send.

```sh
python -m evalforge.cli data/synthetic_qa.jsonl --openai gpt-4.1-mini --baseline local.jsonl --save-predictions candidate.jsonl --html review.html --output scores.json
```

Both modes make one sequential request per example with a 120-second socket timeout. A failed request stops the run. Predictions are saved only after the evaluation finishes. For an offline replay, replace `--openai gpt-4.1-mini` with `--predictions candidate.jsonl` and remove `--save-predictions candidate.jsonl`. Model responses can vary across runs.

### Resume a live run

Add `--checkpoint runs/local.checkpoint.jsonl` to a live command after creating the `runs` directory. Each successful answer is flushed to disk. After a provider failure, repeat the command with the same path to skip completed answers. A fully populated checkpoint replays without new inference. The provider configuration is still required.

Use a separate private file per run, with one writer at a time. EvalForge checks provider, model name, prompt, ordered IDs, questions and evidence before reuse. Changing references allows rescoring. If a model tag now points to different weights, use a new path. Corrupt checkpoints stop the run. Keep this file separate from `--save-predictions`, which produces standard answer JSONL at the end.

## Compare your own answers

Create a UTF-8 benchmark with one JSON object per line. Save it as `qa.jsonl`.

```json
{"id":"delivery","question":"How long does delivery take?","references":["Two days","2 days"],"evidence":["Delivery takes two days."]}
```

Save each run separately with one string answer per ID. For example, put this in `current.jsonl`.

```json
{"id":"delivery","answer":"2 days"}
```

```sh
python -m evalforge.cli qa.jsonl --predictions current.jsonl --html review.html
```

- **Compare runs.** Add `--baseline previous.jsonl` using the same answer format. Order is irrelevant. Missing, duplicate or unknown IDs raise errors. Empty answers count as misses.
- **Protect CI.** Add `--fail-on-regression` with a baseline. Exit code 1 means at least one prior exact match was lost. Reports are written first. A successful run returns 0 and input errors return 2.
- **Review privately.** HTML contains questions, references, evidence and answers. Keep sensitive reports out of public repositories. JSON goes to stdout unless you specify `--output`.
- **Start without model output.** Omit `--predictions` to run the bundled sentence retriever.

A fix changes a miss to a match. A regression changes a match to a miss. Passed and missed cases retain their previous result. These labels use normalized exact match only. A good paraphrase can still fail, so review flagged answers before drawing conclusions.

## Development setup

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
