
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from embeddings import EmbeddingModel
from generator import AnswerGenerator
from hybrid_retrieval import HybridRetriever

from preprocessing import (
    load_questions,
    build_documents
)


class HybridRAG:

    def __init__(
        self,
        top_k=3,
        candidate_k=10,
        rrf_k=60
    ):

        self.embedding_model = EmbeddingModel()

        self.retriever = HybridRetriever(
            self.embedding_model,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k
        )

        self.generator = AnswerGenerator()

    def answer(self, question, documents):

        self.retriever.index_documents(
            documents
        )

        retrieved_documents = (
            self.retriever.retrieve(question)
        )

        answer = self.generator.generate(
            question,
            retrieved_documents
        )

        return {
            "answer": answer,
            "retrieved_documents": retrieved_documents
        }


if __name__ == "__main__":

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    documents = build_documents(record)

    rag = HybridRAG(top_k=3)

    result = rag.answer(
        record["question"],
        documents
    )

    print("\nQuestion:", record["question"])

    print(
        "Generated answer:",
        result["answer"]
    )

    print(
        "Reference answer:",
        record["answer"]
    )

    print("\nRetrieved documents:")

    for document in result["retrieved_documents"]:

        print(
            document["title"],
            "| RRF:",
            round(document["retrieval_score"], 6),
            "| Dense rank:",
            document["dense_rank"],
            "| BM25 rank:",
            document["bm25_rank"]
        )

    print("\nHybrid RAG test completed!")
