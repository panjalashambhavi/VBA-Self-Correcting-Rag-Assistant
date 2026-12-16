
import sys
import csv
import json
import time
import argparse
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "baselines"))

from vanilla_rag import VanillaRAG
from bm25_rag import BM25RAG
from hybrid_rag import HybridRAG
from reranked_rag import RerankedRAG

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


RESULTS_DIR = ROOT / "results" / "unified"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


DATASETS = {

    "pilot": ROOT / "data/raw/pilot_50.json",

    "dev": ROOT / "data/development/dev_500.json",

    "eval": ROOT / "data/test/eval_6855.json"

}


METHODS = {
    "vanilla": VanillaRAG,
    "bm25": BM25RAG,
    "hybrid": HybridRAG,
    "reranked": RerankedRAG
}


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def implementation_hash():

    digest = hashlib.sha256()

    for folder in [
        ROOT / "src",
        ROOT / "baselines",
        ROOT / "evaluation"
    ]:

        for path in sorted(folder.glob("*.py")):

            digest.update(
                str(path.relative_to(ROOT)).encode()
            )

            digest.update(path.read_bytes())

    for name in ["config.yaml", "requirements.txt"]:

        path = ROOT / name

        if path.exists():

            digest.update(path.read_bytes())

    return digest.hexdigest()


def calculate_grounding(
    rag,
    answer,
    documents
):

    if not answer or not documents:

        return 0.0

    answer_vector = rag.embedding_model.encode(
        answer
    )[0]

    document_vectors = rag.embedding_model.encode(
        [
            document["content"]
            for document in documents
        ]
    )

    similarities = document_vectors @ answer_vector

    return float(
        np.clip(
            np.max(similarities),
            -1.0,
            1.0
        )
    )


def load_checkpoint(path):

    if not path.exists():

        return []

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                rows.append(json.loads(line))

    return rows


def append_checkpoint(path, row):

    with open(
        path,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                row,
                ensure_ascii=False
            ) + "\n"
        )

        file.flush()


def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def summarize(
    rows,
    method,
    split,
    top_k
):

    df = pd.DataFrame(rows)

    return {

        "method": method,

        "dataset": "HotpotQA Distractor",

        "split": split,

        "questions": len(df),

        "top_k": top_k,

        "exact_match_percent": round(
            df["exact_match"].mean() * 100,
            6
        ),

        "answer_f1_percent": round(
            df["answer_f1"].mean() * 100,
            6
        ),

        "mean_grounding_score": round(
            df["grounding_score"].mean(),
            6
        ),

        "retrieval_recall_percent": round(
            df["retrieval_recall"].mean() * 100,
            6
        ),

        "complete_evidence_percent": round(
            df["evidence_complete"].mean() * 100,
            6
        ),

        "average_latency_seconds": round(
            df["latency_seconds"].mean(),
            6
        ),

        "total_inference_seconds": round(
            df["latency_seconds"].sum(),
            6
        )

    }


def run_benchmark(
    method,
    split,
    top_k=3,
    limit=None,
    restart=False
):

    dataset_path = DATASETS[split]

    questions = load_questions(dataset_path)

    if limit is not None:

        questions = questions[:limit]

    run_name = (
        f"{method}_{split}"
        f"_k{top_k}_n{len(questions)}"
    )

    checkpoint_path = (
        RESULTS_DIR /
        f"{run_name}_checkpoint.jsonl"
    )

    metadata_path = (
        RESULTS_DIR /
        f"{run_name}_metadata.json"
    )

    csv_path = (
        RESULTS_DIR /
        f"{run_name}.csv"
    )

    summary_path = (
        RESULTS_DIR /
        f"{run_name}_summary.json"
    )

    metadata = {

        "method": method,

        "split": split,

        "top_k": top_k,

        "questions": len(questions),

        "dataset_sha256": file_hash(
            dataset_path
        ),

        "implementation_sha256":
            implementation_hash()

    }

    if restart:

        for path in [
            checkpoint_path,
            metadata_path,
            csv_path,
            summary_path
        ]:

            if path.exists():

                path.unlink()

    if metadata_path.exists():

        with open(
            metadata_path,
            encoding="utf-8"
        ) as file:

            previous_metadata = json.load(file)

        if previous_metadata != metadata:

            raise RuntimeError(
                "Experiment configuration changed. "
                "Use --restart to start a fresh run."
            )

    else:

        if checkpoint_path.exists():

            raise RuntimeError(
                "Checkpoint metadata is missing. "
                "Use --restart."
            )

        save_json(metadata_path, metadata)

    rows = load_checkpoint(checkpoint_path)

    completed_ids = {
        row["question_id"]
        for row in rows
    }

    expected_ids = {
        record["id"]
        for record in questions
    }

    if len(completed_ids) != len(rows):

        raise RuntimeError(
            "Duplicate checkpoint records detected."
        )

    if not completed_ids.issubset(expected_ids):

        raise RuntimeError(
            "Checkpoint contains unexpected questions."
        )

    pending = [

        record

        for record in questions

        if record["id"] not in completed_ids

    ]

    print("\n" + "=" * 60)

    print("Method:", method)

    print("Dataset split:", split)

    print("Total questions:", len(questions))

    print("Already completed:", len(rows))

    print("Remaining:", len(pending))

    print("=" * 60)

    if pending:

        rag = METHODS[method](
            top_k=top_k
        )

        for record in tqdm(
            pending,
            desc=f"{method} benchmark",
            unit="question"
        ):

            question = record["question"]

            reference = record["answer"]

            documents = build_documents(record)

            start = time.perf_counter()

            result = rag.answer(
                question,
                documents
            )

            latency = (
                time.perf_counter() - start
            )

            prediction = result["answer"]

            retrieved = result[
                "retrieved_documents"
            ]

            supporting_facts = record[
                "supporting_facts"
            ]

            row = {

                "question_id": record["id"],

                "question": question,

                "question_type": record["type"],

                "reference_answer": reference,

                "predicted_answer": prediction,

                "exact_match": float(
                    exact_match(
                        prediction,
                        reference
                    )
                ),

                "answer_f1": float(
                    answer_f1(
                        prediction,
                        reference
                    )
                ),

                "grounding_score":
                    calculate_grounding(
                        rag,
                        prediction,
                        retrieved
                    ),

                "retrieval_recall": float(
                    retrieval_recall(
                        retrieved,
                        supporting_facts
                    )
                ),

                "evidence_complete": int(
                    evidence_complete(
                        retrieved,
                        supporting_facts
                    )
                ),

                "latency_seconds": latency,

                "retrieved_titles": [

                    document["title"]

                    for document in retrieved

                ],

                "gold_titles": sorted(
                    set(
                        supporting_facts["title"]
                    )
                )

            }

            append_checkpoint(
                checkpoint_path,
                row
            )

            rows.append(row)

    if len(rows) != len(questions):

        raise RuntimeError(
            "Benchmark is incomplete."
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8"
    )

    summary = summarize(
        rows,
        method,
        split,
        top_k
    )

    save_json(
        summary_path,
        summary
    )

    print("\nBenchmark completed!")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nResults:", csv_path)

    return summary


def save_comparison(
    summaries,
    split,
    top_k
):

    df = pd.DataFrame(summaries)

    columns = [

        "method",

        "questions",

        "exact_match_percent",

        "answer_f1_percent",

        "mean_grounding_score",

        "retrieval_recall_percent",

        "complete_evidence_percent",

        "average_latency_seconds"

    ]

    comparison = df[columns].copy()

    question_count = int(
        comparison["questions"].iloc[0]
    )

    method_names = "-".join(
        comparison["method"].tolist()
    )

    name = (
        f"comparison_{split}"
        f"_k{top_k}_n{question_count}"
        f"_{method_names}"
    )

    comparison.to_csv(

        RESULTS_DIR / f"{name}.csv",

        index=False

    )

    save_json(

        RESULTS_DIR / f"{name}.json",

        summaries

    )

    print("\n" + "=" * 80)

    print("COMPARATIVE BENCHMARK RESULTS")

    print("=" * 80)

    print(
        comparison.to_string(index=False)
    )


def main():

    parser = argparse.ArgumentParser(

        description="Unified RAG benchmark engine"

    )

    parser.add_argument(

        "--method",

        choices=["all"] + list(METHODS),

        default="all"

    )

    parser.add_argument(

        "--split",

        choices=list(DATASETS),

        default="pilot"

    )

    parser.add_argument(

        "--top-k",

        type=int,

        default=3

    )

    parser.add_argument(

        "--limit",

        type=int,

        default=None

    )

    parser.add_argument(

        "--restart",

        action="store_true"

    )

    args = parser.parse_args()

    if args.top_k < 1:

        parser.error(
            "--top-k must be positive"
        )

    if args.limit is not None and args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    selected_methods = (

        list(METHODS)

        if args.method == "all"

        else [args.method]

    )

    summaries = []

    for method in selected_methods:

        summary = run_benchmark(

            method=method,

            split=args.split,

            top_k=args.top_k,

            limit=args.limit,

            restart=args.restart

        )

        summaries.append(summary)

    save_comparison(

        summaries,

        args.split,

        args.top_k

    )


if __name__ == "__main__":

    main()
