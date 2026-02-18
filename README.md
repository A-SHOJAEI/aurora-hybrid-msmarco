# AURORA: Query-Adaptive Sparse-Dense Hybrid Retrieval for MS MARCO

## Overview

This repository implements a hybrid retrieval pipeline that fuses BM25 sparse retrieval
with dense semantic retrieval (via sentence-transformers) using a learned per-query
fusion weight. The system is evaluated on the MS MARCO passage ranking benchmark.

The core research question: can a lightweight query-adaptive fusion policy
(predicting per-query alpha for score interpolation) outperform fixed-weight
hybrid retrieval?

## Architecture

- **Sparse retriever**: In-repo BM25 implementation with Okapi TF-IDF scoring
- **Dense retriever**: Pretrained sentence-transformers encoder (default: `all-MiniLM-L6-v2`)
- **Hybrid fusion**: Z-normalize BM25 and dense scores, then combine as
  `score = alpha * z(BM25) + (1 - alpha) * z(Dense)`
- **Adaptive alpha**: A small MLP trained on query/retrieval features to predict
  the optimal per-query alpha

## Pipeline Stages

1. **Data** -- Download MS MARCO v1.1 from HuggingFace, extract passages/queries/qrels,
   build BM25 index, mine hard negatives
2. **Train** -- Grid search over alpha values to find best fixed alpha, then train
   FusionMLP to predict per-query alpha from 7 features (query length, BM25 score
   statistics, dense score statistics)
3. **Eval** -- Evaluate BM25-only, fixed-alpha hybrid, tuned fixed-alpha hybrid, and
   adaptive hybrid; compute MRR@10, NDCG@10, MAP@100, Recall@100/1000; run paired
   bootstrap significance tests

## Quick Start

```bash
pip install -r requirements.txt

# Smoke test (small subset, ~200 queries)
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli data --config configs/smoke.yaml
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli train --config configs/smoke.yaml
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli eval --config configs/smoke.yaml

# Full evaluation
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli data --config configs/full.yaml
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli train --config configs/full.yaml
PYTHONPATH=src python -m aurora_hybrid_msmarco.cli eval --config configs/full.yaml
```

Or using Make:

```bash
make setup
make all CONFIG=configs/smoke.yaml
```

## Systems Compared

| System | Description |
|---|---|
| BM25-only | Sparse retrieval baseline |
| Fixed-alpha hybrid (alpha=0.5) | Equal-weight BM25 + dense fusion |
| Tuned fixed-alpha hybrid | Best fixed alpha from grid search on dev |
| AURORA adaptive hybrid | Per-query alpha predicted by FusionMLP |

## Requirements

- Python 3.10+
- PyTorch 2.2+
- sentence-transformers
- HuggingFace datasets (for MS MARCO download)
- CUDA GPU recommended for dense encoding

## Project Structure

```
src/aurora_hybrid_msmarco/
  bm25.py          -- BM25 inverted index
  models.py        -- Dense encoder wrapper, FusionMLP
  data_pipeline.py -- MS MARCO data loading and preprocessing
  retrieval.py     -- Score fusion and z-normalization
  training.py      -- Fusion alpha grid search and MLP training
  evaluation.py    -- Full system evaluation with bootstrap significance
  metrics.py       -- MRR, NDCG, MAP, Recall, paired bootstrap CI
  reporting.py     -- Markdown report generation
  cli.py           -- Command-line interface
  config.py        -- YAML config loader
  utils.py         -- I/O, hashing, reproducibility utilities
configs/
  smoke.yaml       -- Small subset for testing (~200 queries)
  full.yaml        -- Full MS MARCO dev evaluation
```

## Limitations

- The dense encoder is used as a frozen pretrained model (no fine-tuning on MS MARCO
  training triples). Fine-tuning would likely improve dense retrieval quality.
- BM25 candidate generation limits recall to passages in the BM25 top-k.
- The FusionMLP is trained on a small feature set; richer features (query type
  classification, lexical overlap statistics) could improve adaptive fusion.
- No cross-encoder reranker is included; this sets a ceiling on ranking quality.

## Data

This pipeline uses [MS MARCO v1.1](https://microsoft.github.io/msmarco/) loaded via
HuggingFace `datasets`. Data is downloaded automatically on first run. No synthetic
or fabricated data is used.
