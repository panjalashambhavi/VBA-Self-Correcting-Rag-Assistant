# VBA — Self-Correcting RAG Assistant

A modular Retrieval-Augmented Generation (RAG) framework focused on evidence retrieval, relevance ranking, answer generation, verification, and iterative correction.

## Overview

This project implements an evidence-grounded question-answering system using semantic retrieval, keyword-based retrieval, hybrid ranking, cross-encoder evidence reranking, and transformer-based language models.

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

    E --> J[Top-K Evidence Selection]
    F --> J
    G --> J

    G --> H[Candidate Evidence Selection]
    H --> I[Cross-Encoder Reranking]
    I --> J

    J --> K[FLAN-T5 Answer Generation]
    K --> L[Generated Answer]

    L --> M[Unified Evaluation Engine]

    M --> N[Performance Metrics]
    M --> O[Failure Analysis]
    M --> P[Comparative Benchmarking]
    M --> Q[Experiment Checkpointing]
```

## Retrieval Strategies

| Method | Description |
|---|---|
| Dense Retrieval | Semantic similarity-based retrieval using sentence embeddings |
| BM25 Retrieval | Keyword-based document ranking using term relevance |
| Hybrid Retrieval | Combination of dense and sparse rankings using Reciprocal Rank Fusion |
| Cross-Encoder Reranking | Joint question-document relevance scoring for candidate evidence ranking |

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
| Evidence Reranking | MS MARCO MiniLM Cross-Encoder |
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
│   ├── reranker.py
│   └── generator.py
│
├── baselines/
│   ├── vanilla_rag.py
│   ├── bm25_rag.py
│   ├── hybrid_rag.py
│   └── reranked_rag.py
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

### Retrieval and Evidence Ranking

- Cosine similarity-based dense retrieval
- BM25-based sparse retrieval
- Hybrid dense and sparse retrieval
- Reciprocal Rank Fusion
- Configurable retrieval depth
- Top-K evidence selection
- Independent retrieval pipelines
- Cross-encoder question-document relevance scoring
- Candidate document reranking
- Configurable candidate and final retrieval depth
- Original and reranked position tracking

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

```cmd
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

Test cross-encoder evidence reranking:

```bash
python src/reranker.py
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

Execute Cross-Encoder Reranked RAG:

```bash
python baselines/reranked_rag.py
```

## Unified Comparative Benchmarking

The unified benchmark engine provides a common evaluation interface for the implemented RAG pipelines.

### Run All Baselines

```bash
python evaluation/unified_benchmark.py --method all --split pilot
```

### Run Individual Baselines

Vanilla RAG:

```bash
python evaluation/unified_benchmark.py --method vanilla --split pilot
```

BM25 RAG:

```bash
python evaluation/unified_benchmark.py --method bm25 --split pilot
```

Hybrid RAG:

```bash
python evaluation/unified_benchmark.py --method hybrid --split pilot
```

Reranked RAG:

```bash
python evaluation/unified_benchmark.py --method reranked --split pilot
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

The restart option replaces the existing checkpoint and output files for the selected experiment. Existing experimental outputs should be backed up before restarting.

## Evaluation Metrics

| Metric | Description |
|---|---|
| Exact Match | Normalized exact answer agreement |
| Answer F1 | Token-level overlap with the reference answer |
| Grounding Similarity | Maximum semantic similarity between the answer and retrieved documents |
| Retrieval Recall | Proportion of reference supporting document titles retrieved |
| Evidence Completeness | Retrieval of all reference supporting document titles |
| Inference Latency | Time required for retrieval, optional reranking, and answer generation |

All baseline methods use a common evaluation interface to support consistent comparison.

Grounding similarity measures semantic alignment and should not be interpreted as direct proof of factual correctness.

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
| Cross-Encoder Evidence Reranking | Completed |
| Reranked RAG Integration | Completed |
| Multi-Hop Question Processing | Planned |
| Evidence Selection and Optimization | Planned |
| Answer Verification | Planned |
| Iterative Correction | Planned |
| End-to-End Integration | Planned |

## Project Status

**Active Development**

The current implementation supports four independent RAG pipelines:

- Dense Semantic RAG
- BM25 RAG
- Hybrid RAG using Reciprocal Rank Fusion
- Cross-Encoder Reranked RAG

All four pipelines have been individually validated through pilot benchmarking using a unified evaluation framework.

The framework supports modular retrieval, relevance ranking, answer generation, automated performance evaluation, experiment checkpointing, comparative reporting, and diagnostic analysis.

The next development phase focuses on multi-hop question processing, evidence selection, answer verification, and iterative correction mechanisms.