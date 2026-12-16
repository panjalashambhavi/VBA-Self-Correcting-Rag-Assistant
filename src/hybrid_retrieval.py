
from collections import defaultdict

from embeddings import EmbeddingModel
from retrieval import DenseRetriever
from bm25_retrieval import BM25Retriever

from preprocessing import (
    ROOT,
    load_questions,
    build_documents
)


class HybridRetriever:

    def __init__(
        self,
        embedding_model,
        top_k=3,
        candidate_k=10,
        rrf_k=60
    ):

        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        self.dense_retriever = DenseRetriever(
            embedding_model,
            top_k=candidate_k
        )

        self.bm25_retriever = BM25Retriever(
            top_k=candidate_k
        )

        self.documents = []

    def index_documents(self, documents):

        self.documents = list(documents)

        if not self.documents:
            return

        self.dense_retriever.index_documents(
            self.documents
        )

        self.bm25_retriever.index_documents(
            self.documents
        )

    def retrieve(self, query, top_k=None):

        if not self.documents:
            return []

        k = self.top_k if top_k is None else top_k

        candidate_count = min(
            max(self.candidate_k, k),
            len(self.documents)
        )

        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=candidate_count
        )

        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=candidate_count
        )

        fusion_scores = defaultdict(float)

        dense_ranks = {}
        bm25_ranks = {}

        dense_scores = {}
        bm25_scores = {}

        document_map = {
            doc["document_id"]: doc
            for doc in self.documents
        }

        # Process dense retrieval rankings
        for rank, document in enumerate(
            dense_results, 1
        ):

            doc_id = document["document_id"]

            dense_ranks[doc_id] = rank

            dense_scores[doc_id] = document[
                "retrieval_score"
            ]

            fusion_scores[doc_id] += (
                1.0 / (self.rrf_k + rank)
            )

        # Process BM25 retrieval rankings
        for rank, document in enumerate(
            bm25_results, 1
        ):

            doc_id = document["document_id"]

            bm25_ranks[doc_id] = rank

            bm25_scores[doc_id] = document[
                "retrieval_score"
            ]

            fusion_scores[doc_id] += (
                1.0 / (self.rrf_k + rank)
            )

        # Rank documents using combined RRF scores
        ranked_ids = sorted(
            fusion_scores,
            key=lambda doc_id: (
                -fusion_scores[doc_id],
                doc_id
            )
        )

        results = []

        for doc_id in ranked_ids[:k]:

            document = document_map[doc_id].copy()

            document["retrieval_score"] = float(
                fusion_scores[doc_id]
            )

            document["dense_rank"] = dense_ranks.get(
                doc_id
            )

            document["bm25_rank"] = bm25_ranks.get(
                doc_id
            )

            document["dense_score"] = dense_scores.get(
                doc_id
            )

            document["bm25_score"] = bm25_scores.get(
                doc_id
            )

            results.append(document)

        return results


if __name__ == "__main__":

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    documents = build_documents(record)

    embedding_model = EmbeddingModel()

    retriever = HybridRetriever(
        embedding_model,
        top_k=3,
        candidate_k=10,
        rrf_k=60
    )

    retriever.index_documents(documents)

    results = retriever.retrieve(
        record["question"]
    )

    print("\nQuestion:", record["question"])

    print("\nHybrid Top-3 Retrieved Documents:")

    for rank, document in enumerate(results, 1):

        print("\n" + "=" * 50)

        print("Rank:", rank)

        print("Title:", document["title"])

        print(
            "RRF Score:",
            round(document["retrieval_score"], 6)
        )

        print(
            "Dense Rank:",
            document["dense_rank"]
        )

        print(
            "BM25 Rank:",
            document["bm25_rank"]
        )

        print(
            "Content:",
            document["content"][:400]
        )

    print("\nHybrid retrieval test completed!")
