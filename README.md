# VBA — Self-Correcting RAG Assistant

A modular Retrieval-Augmented Generation (RAG) framework focused on evidence retrieval, answer generation, verification, and iterative correction.

## Overview

This project implements an evidence-grounded question-answering system using semantic retrieval, keyword-based retrieval, hybrid ranking, and transformer-based language models.

The framework follows a modular development approach, enabling independent component testing, comparative benchmarking, failure analysis, and incremental integration of answer verification and correction mechanisms.

## System Architecture

```mermaid
flowchart TD
    A[Input Question] --> B[Document Preprocessing]

    B --> C[Dense Semantic Retrieval]
    B --> D[BM25 Sparse Retrieval]

    C --> E[Dense Ranking]
    D --> F[Sparse Ranking]

    E --> G[Reciprocal Rank Fusion]
    F --> G

    E --> H[Top-K Evidence Selection]
    F --> H
    G --> H

    H --> I[FLAN-T5 Answer Generation]
    I --> J[Generated Answer]

    J --> K[Unified Evaluation Engine]

    K --> L[Performance Metrics]
    K --> M[Failure Analysis]
    K --> N[Comparative Benchmarking]
    K --> O[Experiment Checkpointing]
```

## Retrieval Strategies

| Method | Description |
|---|---|
| Dense Retrieval | Semantic similarity-based retrieval using sentence embeddings |
| BM25 Retrieval | Keyword-based document ranking using term relevance |
| Hybrid Retrieval | Combination of dense and sparse rankings using Reciprocal Rank Fusion |

Each retrieval strategy is implemented as an independent module and integrated with a common answer generation and evaluation pipeline.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | PyTorch |
| Embedding Model | all-MiniLM-L6-v2 |
| Generation Model | FLAN-T5-small |
| NLP Framework | Hugging Face Transformers |
| Dense Retrieval | Sentence Transformers |
| Sparse Retrieval | Rank-BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Benchmark Dataset | HotpotQA |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Configuration | YAML |
| Version Control | Git and GitHub |

## Project Structure

```text
VBA-SCRAG/
├── src/
│   ├── prepare_dataset.py
│   ├── prepare_full_dataset.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── bm25_retrieval.py
│   ├── hybrid_retrieval.py
│   └── generator.py
│
├── baselines/
│   ├── vanilla_rag.py
│   ├── bm25_rag.py
│   └── hybrid_rag.py
│
├── evaluation/
│   ├── metrics.py
│   ├── benchmark.py
│   ├── unified_benchmark.py
│   ├── failure_analysis.py
│   └── visualization.py
│
├── data/                   # Generated locally
├── results/                # Generated locally
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Implemented Features

### Document Processing

- Document preprocessing and normalization
- Structured document representation
- Semantic embedding generation
- Reproducible dataset preparation
- Independent development and evaluation splits
- Dataset integrity checks

### Retrieval

- Cosine similarity-based dense retrieval
- BM25-based sparse retrieval
- Hybrid dense and sparse retrieval
- Reciprocal Rank Fusion
- Configurable retrieval depth
- Top-K evidence selection
- Independent retrieval pipelines

### Answer Generation

- Transformer-based answer generation
- Context-aware question answering
- Evidence-grounded generation prompts
- Local CPU-based inference

### Evaluation and Benchmarking

- Unified multi-method benchmarking engine
- Exact Match and Answer F1 evaluation
- Semantic grounding similarity measurement
- Retrieval recall measurement
- Document-level evidence completeness analysis
- Inference latency measurement
- Automated comparative CSV and JSON reports
- Experiment checkpointing
- Resume support for interrupted experiments
- Dataset and implementation integrity checks

### Diagnostic Analysis

- Automated failure categorization
- Question-type performance analysis
- Evidence completeness analysis
- Performance visualization

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/panjalashambhavi/VBA-Self-Correcting-Rag-Assistant.git
cd VBA-Self-Correcting-Rag-Assistant
```

### 2. Create a Virtual Environment

Python 3.11 is recommended.

```bash
py -3.11 -m venv venv
```

Activate the environment using Windows CMD:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The framework supports CPU-based execution without requiring a dedicated GPU.

An internet connection is required for initial dataset and pretrained model downloads. Subsequent inference can use locally cached model files.

## Execution

### Dataset Preparation

Prepare the initial benchmark datasets:

```bash
python src/prepare_dataset.py
```

Prepare the expanded benchmark datasets:

```bash
python src/prepare_full_dataset.py
```

### Component Testing

Test document preprocessing:

```bash
python src/preprocessing.py
```

Test embedding generation:

```bash
python src/embeddings.py
```

Test dense retrieval:

```bash
python src/retrieval.py
```

Test BM25 retrieval:

```bash
python src/bm25_retrieval.py
```

Test hybrid retrieval:

```bash
python src/hybrid_retrieval.py
```

Test answer generation:

```bash
python src/generator.py
```

### Independent RAG Pipelines

Execute Vanilla RAG:

```bash
python baselines/vanilla_rag.py
```

Execute BM25 RAG:

```bash
python baselines/bm25_rag.py
```

Execute Hybrid RAG:

```bash
python baselines/hybrid_rag.py
```

## Unified Comparative Benchmarking

The unified benchmark engine provides a common evaluation interface for the implemented RAG pipelines.

### Run All Baselines

```bash
python evaluation/unified_benchmark.py --method all --split pilot
```

### Run Individual Baselines

```bash
python evaluation/unified_benchmark.py --method vanilla --split pilot
```

```bash
python evaluation/unified_benchmark.py --method bm25 --split pilot
```

```bash
python evaluation/unified_benchmark.py --method hybrid --split pilot
```

### Perform a Smoke Test

```bash
python evaluation/unified_benchmark.py --method all --split pilot --limit 5
```

### Configure Retrieval Depth

```bash
python evaluation/unified_benchmark.py --method all --split pilot --top-k 3
```

### Resume an Interrupted Benchmark

Repeat the original execution command to resume from the saved checkpoint, provided the checkpoint is intact and the experiment configuration remains unchanged.

### Restart an Experiment

```bash
python evaluation/unified_benchmark.py --method all --split pilot --restart
```

The restart option replaces the existing checkpoint and output files for the selected experiment.

## Evaluation Metrics

| Metric | Description |
|---|---|
| Exact Match | Normalized exact answer agreement |
| Answer F1 | Token-level overlap with the reference answer |
| Grounding Similarity | Semantic similarity between the answer and retrieved documents |
| Retrieval Recall | Proportion of reference supporting documents retrieved |
| Evidence Completeness | Availability of all reference supporting document titles |
| Inference Latency | Time required for retrieval and answer generation |

All baseline methods use a common evaluation interface to support consistent comparison.

## Failure Analysis and Visualization

Execute the original Vanilla RAG benchmark:

```bash
python evaluation/benchmark.py --split pilot
```

Perform failure analysis:

```bash
python evaluation/failure_analysis.py
```

Generate performance visualizations:

```bash
python evaluation/visualization.py
```

## Experiment Management

The unified benchmark engine supports:

- Independent experiment configurations
- Per-question checkpoint storage
- Interrupted experiment recovery
- Dataset checksum validation
- Implementation checksum validation
- Automated metric aggregation
- Structured comparative reports

Generated datasets, model weights, virtual environments, and experimental outputs are maintained locally and excluded from version control.

## Development Progress

| Module | Status |
|---|---|
| Environment Setup | Completed |
| Dataset Preparation | Completed |
| Expanded Dataset Preparation | Completed |
| Document Preprocessing | Completed |
| Embedding Generation | Completed |
| Dense Semantic Retrieval | Completed |
| BM25 Sparse Retrieval | Completed |
| Answer Generation | Completed |
| Vanilla RAG Integration | Completed |
| BM25 RAG Integration | Completed |
| Evaluation Metrics | Completed |
| Automated Benchmarking | Completed |
| Failure Analysis | Completed |
| Performance Visualization | Completed |
| Unified Comparative Benchmarking | Completed |
| Experiment Checkpointing | Implemented |
| Hybrid Retrieval | Completed |
| Hybrid RAG Integration | Completed |
| Evidence Reranking | Planned |
| Answer Verification | Planned |
| Iterative Correction | Planned |
| End-to-End Integration | Planned |

## Project Status

**Active Development**

The current implementation provides three functional
RAG pipelines: dense semantic RAG, BM25-based RAG,
and hybrid RAG using Reciprocal Rank Fusion.

All three pipelines have been validated through pilot
benchmarking using a unified evaluation framework.

The framework supports automated performance evaluation,
experiment checkpointing, comparative reporting,
and diagnostic analysis.

The next development phase focuses on cross-encoder
evidence reranking, followed by answer verification
and iterative correction mechanisms.