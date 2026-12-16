
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "baselines"))

from vanilla_rag import VanillaRAG

from preprocessing import (
    load_questions,
    build_documents
)

from metrics import (
    exact_match,
    answer_f1,
    retrieval_recall,
    evidence_complete
)


def calculate_grounding(rag, answer, documents):

    if not documents or not answer.strip():
        return 0.0

    answer_embedding = (
        rag.embedding_model.encode(answer)[0]
    )

    document_embeddings = (
        rag.embedding_model.encode([
            document["content"]
            for document in documents
        ])
    )

    similarities = np.clip(
        document_embeddings @ answer_embedding,
        -1.0,
        1.0
    )

    return float(np.max(similarities))


def benchmark(dataset_path, split):

    questions = load_questions(dataset_path)

    print("\nDataset:", split)
    print("Total questions:", len(questions))

    rag = VanillaRAG(top_k=3)

    results = []

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    start_time = time.perf_counter()

    for record in tqdm(
        questions,
        desc="Evaluating Vanilla RAG"
    ):

        question = record["question"]
        reference = record["answer"]

        documents = build_documents(record)

        question_start = time.perf_counter()

        result = rag.answer(
            question,
            documents
        )

        latency = (
            time.perf_counter() - question_start
        )

        prediction = result["answer"]

        retrieved = result["retrieved_documents"]

        grounding = calculate_grounding(
            rag,
            prediction,
            retrieved
        )

        row = {
            "question_id": record["id"],
            "question": question,
            "question_type": record["type"],
            "reference_answer": reference,
            "predicted_answer": prediction,
            "exact_match": exact_match(
                prediction, reference
            ),
            "answer_f1": answer_f1(
                prediction, reference
            ),
            "grounding_score": grounding,
            "retrieval_recall": retrieval_recall(
                retrieved,
                record["supporting_facts"]
            ),
            "evidence_complete": evidence_complete(
                retrieved,
                record["supporting_facts"]
            ),
            "latency_seconds": latency,
            "retrieved_titles": [
                doc["title"] for doc in retrieved
            ],
            "gold_titles": list(dict.fromkeys(
                record["supporting_facts"]["title"]
            ))
        }

        results.append(row)

    total_time = time.perf_counter() - start_time

    df = pd.DataFrame(results)

    summary = {
        "method": "Vanilla RAG",
        "dataset": "HotpotQA Distractor",
        "split": split,
        "questions": len(df),
        "top_k": 3,
        "exact_match_percent": float(
            df["exact_match"].mean() * 100
        ),
        "answer_f1_percent": float(
            df["answer_f1"].mean() * 100
        ),
        "mean_grounding_score": float(
            df["grounding_score"].mean()
        ),
        "retrieval_recall_percent": float(
            df["retrieval_recall"].mean() * 100
        ),
        "complete_evidence_percent": float(
            df["evidence_complete"].mean() * 100
        ),
        "average_latency_seconds": float(
            df["latency_seconds"].mean()
        ),
        "total_benchmark_seconds": total_time
    }

    csv_path = (
        output_dir / f"vanilla_rag_{split}.csv"
    )

    json_path = (
        output_dir / f"vanilla_rag_{split}_summary.json"
    )

    df.to_csv(csv_path, index=False)

    with open(
        json_path, "w", encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 55)
    print("VANILLA RAG BENCHMARK RESULTS")
    print("=" * 55)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nDetailed results:", csv_path)
    print("Summary results:", json_path)

    print("\nBenchmark completed successfully!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["pilot", "dev", "test"],
        default="pilot"
    )

    args = parser.parse_args()

    paths = {
        "pilot": ROOT / "data/raw/pilot_50.json",
        "dev": ROOT / "data/development/dev_200.json",
        "test": ROOT / "data/test/test_500.json"
    }

    benchmark(
        paths[args.split],
        args.split
    )
