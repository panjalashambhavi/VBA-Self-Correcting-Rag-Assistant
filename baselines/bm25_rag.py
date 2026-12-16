
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from bm25_retrieval import BM25Retriever
from embeddings import EmbeddingModel
from generator import AnswerGenerator

from preprocessing import (
    load_questions,
    build_documents
)


class BM25RAG:

    def __init__(self, top_k=3):

        self.retriever = BM25Retriever(
            top_k=top_k
        )

        self.generator = AnswerGenerator()

        # Used only for grounding evaluation
        self.embedding_model = EmbeddingModel()

    def answer(self, question, documents):

        self.retriever.index_documents(documents)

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

    rag = BM25RAG(top_k=3)

    result = rag.answer(
        record["question"],
        documents
    )

    print("\nQuestion:", record["question"])

    print("Generated answer:", result["answer"])

    print("Reference answer:", record["answer"])

    print("\nRetrieved documents:")

    for document in result["retrieved_documents"]:

        print(
            document["title"],
            round(document["retrieval_score"], 4)
        )

    print("\nBM25 RAG test completed!")
