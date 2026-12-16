
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from embeddings import EmbeddingModel
from generator import AnswerGenerator
from hybrid_retrieval import HybridRetriever
from reranker import EvidenceReranker

from preprocessing import (
    load_questions,
    build_documents
)


class RerankedRAG:

    def __init__(
        self,
        top_k=3,
        candidate_k=10,
        rrf_k=60
    ):

        self.top_k = top_k

        self.candidate_k = max(
            candidate_k,
            top_k
        )

        self.embedding_model = EmbeddingModel()

        self.retriever = HybridRetriever(
            self.embedding_model,
            top_k=self.candidate_k,
            candidate_k=self.candidate_k,
            rrf_k=rrf_k
        )

        self.reranker = EvidenceReranker(
            batch_size=4,
            max_length=512
        )

        self.generator = AnswerGenerator()

    def answer(self, question, documents):

        # Stage 1: Index candidate documents
        self.retriever.index_documents(
            documents
        )

        # Stage 2: Hybrid candidate retrieval
        candidates = self.retriever.retrieve(
            question,
            top_k=self.candidate_k
        )

        # Stage 3: Cross-encoder reranking
        retrieved_documents = self.reranker.rerank(
            question,
            candidates,
            top_k=self.top_k
        )

        # Stage 4: Evidence-grounded generation
        answer = self.generator.generate(
            question,
            retrieved_documents
        )

        return {
            "answer": answer,
            "retrieved_documents": retrieved_documents,
            "candidate_documents": candidates
        }


if __name__ == "__main__":

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    documents = build_documents(record)

    rag = RerankedRAG(
        top_k=3,
        candidate_k=10
    )

    result = rag.answer(
        record["question"],
        documents
    )

    print("\nQuestion:", record["question"])

    print(
        "Generated Answer:",
        result["answer"]
    )

    print(
        "Reference Answer:",
        record["answer"]
    )

    print("\nSelected Evidence:")

    for document in result["retrieved_documents"]:

        print(
            document["title"],
            "| Original Rank:",
            document["original_rank"],
            "| Reranked Position:",
            document["reranked_position"],
            "| Score:",
            round(document["reranker_score"], 6)
        )

    print("\nReranked RAG test completed!")
