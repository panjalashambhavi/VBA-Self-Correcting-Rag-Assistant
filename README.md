# VBA — Self-Correcting RAG Assistant

A modular Retrieval-Augmented Generation framework focused on evidence retrieval, answer generation, verification, and iterative correction.

## Overview

This project implements an evidence-grounded question-answering system using semantic retrieval and transformer-based language models. The framework is developed incrementally with modular components, automated evaluation, and diagnostic analysis.

## Current Pipeline

```mermaid
flowchart TD
    A[Input Question] --> B[Document Preprocessing]
    B --> C[Embedding Generation]
    C --> D[Semantic Similarity Retrieval]
    D --> E[Top-K Evidence Selection]
    E --> F[Answer Generation]
    F --> G[Generated Answer]
    G --> H[Performance Evaluation]
    H --> I[Failure Analysis]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Deep Learning | PyTorch |
| Embedding Model | all-MiniLM-L6-v2 |
| Generation Model | FLAN-T5-small |
| NLP Framework | Hugging Face Transformers |
| Semantic Retrieval | Sentence Transformers |
| Benchmark Dataset | HotpotQA |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |

## Project Structure

```text
VBA-SCRAG/
├── src/
│   ├── prepare_dataset.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── retrieval.py
│   └── generator.py
├── baselines/
│   └── vanilla_rag.py
├── evaluation/
│   ├── metrics.py
│   ├── benchmark.py
│   ├── failure_analysis.py
│   └── visualization.py
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Implemented Features

- Document preprocessing and normalization
- Semantic embedding generation
- Cosine similarity-based retrieval
- Top-K evidence selection
- Context-aware answer generation
- Local CPU-based inference
- Automated performance benchmarking
- Exact Match and Answer F1 evaluation
- Retrieval recall and evidence completeness analysis
- Inference latency measurement
- Automated failure analysis
- Performance visualization
- BM25-based sparse document retrieval
- Independent dense and sparse retrieval pipelines
- Configurable retrieval parameters
- Unified multi-method benchmarking engine
- Automatic experiment checkpointing
- Resume support for interrupted experiments
- Dataset and implementation integrity checks
- Automated comparative CSV and JSON reports

## Installation

Clone the repository:

```bash
git clone https://github.com/panjalashambhavi/VBA-Self-Correcting-RAG-Assistant.git
cd VBA-Self-Correcting-RAG-Assistant
```

Create a Python 3.11 virtual environment:

```bash
py -3.11 -m venv venv
```

Activate the environment on Windows CMD:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Execution

### Dataset Preparation

```bash
python src/prepare_dataset.py
```

### Test Preprocessing

```bash
python src/preprocessing.py
```

### Test Embedding Generation

```bash
python src/embeddings.py
```

### Test Retrieval

```bash
python src/retrieval.py
```

### Test Answer Generation

```bash
python src/generator.py
```

### Execute Baseline Pipeline

```bash
python baselines/vanilla_rag.py
```

### Run Automated Benchmark

```bash
python evaluation/benchmark.py --split pilot
```

### Perform Failure Analysis

```bash
python evaluation/failure_analysis.py
```

### Generate Visualizations

```bash
python evaluation/visualization.py
```
### Test BM25 Retrieval

```bash
python src/bm25_retrieval.py
```

### Execute BM25 RAG Baseline

```bash
python baselines/bm25_rag.py
```
### Unified Comparative Benchmark

Run all implemented baseline methods:

```bash
python evaluation/unified_benchmark.py --method all --split pilot
```

Run an individual baseline:

```bash
python evaluation/unified_benchmark.py --method bm25 --split pilot
```

Resume an interrupted benchmark by repeating
the original execution command.

## Development Progress

- [x] Environment setup
- [x] Dataset preparation
- [x] Document preprocessing
- [x] Embedding generation
- [x] Dense semantic retrieval
- [x] Answer generation
- [x] Traditional RAG integration
- [x] Evaluation metrics
- [x] Automated benchmarking
- [x] Failure analysis
- [x] Performance visualization
- [x] Expanded benchmark preparation
- [x] Sparse retrieval
- [x] Unified comparative benchmarking
- [x] Experiment checkpointing and recovery
- [ ] Hybrid retrieval
- [ ] Evidence reranking
- [ ] Answer verification
- [ ] Iterative correction
- [ ] End-to-end integration

## Project Status

**Active Development**

The current implementation provides a functional traditional RAG pipeline with automated evaluation and diagnostic analysis. Additional retrieval, verification, and correction components are being developed incrementally.