
import numpy as np
import torch

from sentence_transformers import CrossEncoder

from embeddings import EmbeddingModel
from hybrid_retrieval import HybridRetriever

from preprocessing import (
    ROOT,
    load_questions,
    build_documents
)


class EvidenceReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        batch_size=4,
        max_length=512
    ):

        self.model_name = model_name
        self.batch_size = batch_size

        torch.set_num_threads(2)

        print("Loading cross-encoder reranking model...")

        self.model = CrossEncoder(
            model_name,
            device="cpu",
            max_length=max_length
        )

        print("Cross-encoder loaded successfully!")

    def rerank(
        self,
        question,
        documents,
        top_k=3
    ):

        if not documents:
            return []

        if top_k < 1:
            raise ValueError(
                "top_k must be positive"
            )

        # Construct question-document pairs
        pairs = [
            (question, document["content"])
            for document in documents
        ]

        # Predict relevance scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(documents):
            raise RuntimeError(
                "Unexpected reranker score shape"
            )

        ranked_documents = []

        for index, document in enumerate(documents):

            result = document.copy()

            # Preserve the original retrieval score
            result["original_retrieval_score"] = (
                document.get("retrieval_score")
            )

            result["original_rank"] = index + 1

            result["reranker_score"] = float(
                scores[index]
            )

            ranked_documents.append(result)

        # Deterministic relevance-based ranking
        ranked_documents.sort(
            key=lambda document: (
                -document["reranker_score"],
                document["document_id"]
            )
        )

        selected_documents = ranked_documents[:top_k]

        for rank, document in enumerate(
            selected_documents, 1
        ):

            document["reranked_position"] = rank

        return selected_documents


if __name__ == "__main__":

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    question = record["question"]

    documents = build_documents(record)

    embedding_model = EmbeddingModel()

    retriever = HybridRetriever(
        embedding_model,
        top_k=10,
        candidate_k=10,
        rrf_k=60
    )

    retriever.index_documents(documents)

    candidates = retriever.retrieve(
        question,
        top_k=10
    )

    print("\nQuestion:", question)

    print("\nOriginal Hybrid Ranking:")

    for rank, document in enumerate(
        candidates, 1
    ):

        print(
            rank,
            document["title"],
            "| RRF:",
            round(document["retrieval_score"], 6)
        )

    reranker = EvidenceReranker()

    reranked_documents = reranker.rerank(
        question,
        candidates,
        top_k=3
    )

    print("\nReranked Top-3 Documents:")

    for document in reranked_documents:

        print("\n" + "=" * 50)

        print(
            "Title:",
            document["title"]
        )

        print(
            "Original Rank:",
            document["original_rank"]
        )

        print(
            "New Rank:",
            document["reranked_position"]
        )

        print(
            "Reranker Score:",
            round(document["reranker_score"], 6)
        )

        print(
            "Content:",
            document["content"][:400]
        )

    print("\nReference Supporting Documents:")

    for title in sorted(
        set(record["supporting_facts"]["title"])
    ):

        print("-", title)

    print("\nEvidence reranking test completed!")
