# Complete or Silent: code and benchmark for review

This archive holds the code of **Complete or Silent** (CoS), the trap benchmark's question
files and clause templates, and the offline scripts behind the paper's ablations. It is
anonymised for review. The contract text is not included: you rebuild the data rooms from
CUAD with the commands below. The build is deterministic (seed 7), so your rooms and
question files should match ours.

## What is here

| Path | What it is |
|---|---|
| `src/gnn_pruner/` | the system. `certify/` is the CoS method (qualifier graph, closure, canaries, certificates); `workers/` is the chapter-by-chapter reader; `longbench.py` and `certify/traps.py` build the benchmark; `longbench_eval.py` runs it with a model |
| `src/gnn_pruner/baselines/` | baselines: a Certify-style sufficiency reader, strong retrieval with a reranker, Chain of Agents |
| `scripts/` | offline studies (ablations, gate study, cost curves, baselines), and two shell helpers |
| `tests/` | the offline test suite (no network, no model calls) |
| `app/` | a small local web app for trying the system on your own files (needs an API key) |
| `eval/long/*.jsonl` | the benchmark questions with gold evidence, as used in the paper |
| `eval/traps2/clause_templates.json` | the clause templates of `traps2`, each with its source CUAD contract and category |
| `eval/*.jsonl`, `examples/` | small question sets and two synthetic contracts used by the tests |
| `docs/TRAPS_DATA_CARD.md` | the trap benchmark's data card: what is planted, gold, sizes, licences, limitations |
| `MANIFEST.txt` | every file with its size and hash, and what the anonymisation replaced |

Model run logs, trained models and the data rooms themselves are not included.

## Setup

Python 3.10 or newer (we use 3.11). From the folder holding this README:

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy scipy scikit-learn pytest "pymupdf>=1.24,<2" python-docx
export PYTHONPATH=src
```

Optional: `pip install sentence-transformers` for the dense gate study and the reranker
baseline (they download MiniLM models from Hugging Face on first use), and `pip install
openai anthropic` only if you want to run the system with a hosted model.

## 1. Run the offline tests

```bash
PYTHONPATH=src python -m pytest -q tests
```

No network and no API key are needed. Tests whose optional packages are missing (PyTorch
Geometric, FAISS, Docling, Ray and similar, used by older parts of the project) are skipped.
Tests that call a model use fake clients.

## 2. Rebuild the benchmark

### Raw data

Put these files in `data/longbench/raw/` (create the folder):

| File | Where from | Licence |
|---|---|---|
| `CUADv1.json` | CUAD v1 (The Atticus Project): `data.zip` in the CUAD GitHub repository, or the Zenodo release; unzip and keep `CUADv1.json` | CC BY 4.0 |
| `nqa_documents.csv` | NarrativeQA (DeepMind): `documents.csv` from its GitHub repository, renamed | Apache 2.0 |
| `nqa_qaps.csv` | NarrativeQA: `qaps.csv`, renamed | Apache 2.0 |

The long-benchmark build also downloads about 50 novels from Project Gutenberg (public
domain in the USA) and caches them in `data/longbench/raw/books/`. The book family is not
part of the paper's core results, but the build makes both families.

### Build

```bash
# 1. the nested CUAD data rooms (and book libraries): data/longbench/*.md, eval/long/*.jsonl
python -m gnn_pruner.longbench build

# 2. the trap rooms: v1 (hand-written templates) and traps2 (templates from real CUAD clauses)
python -m gnn_pruner.certify.traps build --name traps --counts S=60,M=300,L=0
python -m gnn_pruner.certify.traps build --name traps2 \
  --library eval/traps2/clause_templates.json --counts S=300,M=300,L=300
```

Step 1 also writes the 10,000-page (L) rooms, which are large; run it alone on a machine
with little memory. For the trap rooms, `--only S,M` renders only the S and M rooms (all
traps are still planted, so the S and M questions do not change).

The build overwrites `eval/long/*.jsonl`. To check that your rebuild matches ours, keep a
copy first and compare:

```bash
cp -r eval/long eval/long.shipped
# ... build as above ...
diff -r eval/long.shipped eval/long && echo "questions identical"
```

The first question asked of a room builds its calibration (planted canaries, seed 0) and
caches it next to the room as `<room>.calibration.v2.json`; later runs reuse it.

## 3. Run the offline studies

None of these calls a model. They read the rebuilt rooms. We ran them on a laptop with
8 GB of memory, on the S and M rooms only.

| Paper | Command | What it measures |
|---|---|---|
| RQ5, Table "ablation" | `python scripts/ablations_structural.py traps2 M` | which traps get every required provision into the closure when the reverse index, the sweep, forward links or the precedence step are switched off; an oracle qualifier accepts exactly the gold provisions, so the closure's reach is measured, not a model's judgement |
| RQ5, gate ablations | `python scripts/ablations_gate.py contracts S` (also `contracts M`, `traps2 S`, `traps2 M`) | a fixed reading budget instead of calibrated canaries, and template canaries instead of real-clause canaries |
| RQ1, RQ4 | `python scripts/gate_dense_vs_lexical.py M` (needs sentence-transformers) | lexical, dense and fused chapter ranking with type canaries |
| RQ4, cost curves | `python scripts/cost_curves.py contracts_S contracts_M traps2_S traps2_M --cal-dir results/cal --out results` | chapters to open and canaries per alpha (0.90, 0.95, 0.98). The model-call columns need run logs, which are not included |
| Baseline, sufficiency | `python scripts/baseline_sufficiency.py traps S traps M traps2 S traps2 M` | a Certify-style "stop when sufficient" reader against CoS closure, with the same oracle judge |
| Baseline, retrieval | `python scripts/baseline_rerank.py traps2 S` (needs sentence-transformers) | BM25 + dense + cross-encoder at the CoS evidence budget: is every required provision in the pack? |

`scripts/check_answer_order.py` and `python -m gnn_pruner.certify.report` read model run
logs (`eval/runs/`), which are not part of this archive.

## 4. Running the system with a model (optional)

The paper's model runs used hosted models through their APIs. To repeat one, set the
provider's key in your environment and run, for example:

```bash
python -m gnn_pruner.longbench_eval --family traps2 --tier S --system workers_certify \
  --llm gemini:gemini-3.5-flash-lite
```

`python -m gnn_pruner.longbench_eval --help` lists the systems and options. These runs cost
money or free-tier quota; nothing above needs them.

## Licences

CUAD v1 is CC BY 4.0; NarrativeQA is Apache 2.0; Project Gutenberg texts are public domain
in the USA. The planted provisions and company names in the trap rooms are fictitious. See
`docs/TRAPS_DATA_CARD.md`. Nothing here is legal advice.
