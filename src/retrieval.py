
import numpy as np

from embeddings import EmbeddingModel
from preprocessing import load_questions, build_documents, ROOT


class DenseRetriever:

    def __init__(self, embedding_model, top_k=3):

        self.embedding_model = embedding_model
        self.top_k = top_k

        self.documents = []
        self.document_embeddings = None

    def index_documents(self, documents):

        self.documents = documents

        if not documents:
            self.document_embeddings = None
            return

        texts = [
            document["content"]
            for document in documents
        ]

        self.document_embeddings = (
            self.embedding_model.encode(texts)
        )

    def retrieve(self, query, top_k=None):

        if self.document_embeddings is None:
            return []

        k = self.top_k if top_k is None else top_k

        query_embedding = (
            self.embedding_model.encode(query)[0]
        )

        scores = np.clip(
            self.document_embeddings @ query_embedding,
            -1.0,
            1.0
        )

        ranked_indices = sorted(
            range(len(self.documents)),
            key=lambda i: (
                -float(scores[i]),
                self.documents[i]["document_id"]
            )
        )

        results = []

        for index in ranked_indices[:k]:

            document = self.documents[index].copy()

            document["retrieval_score"] = float(
                scores[index]
            )

            results.append(document)

        return results


def main():

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    documents = build_documents(record)

    embedding_model = EmbeddingModel()

    retriever = DenseRetriever(
        embedding_model,
        top_k=3
    )

    retriever.index_documents(documents)

    results = retriever.retrieve(
        record["question"]
    )

    print("\nQuestion:", record["question"])

    print("\nTop-3 Retrieved Documents:")

    for rank, document in enumerate(results, 1):

        print("\n" + "=" * 50)

        print("Rank:", rank)

        print("Title:", document["title"])

        print(
            "Similarity:",
            round(document["retrieval_score"], 4)
        )

        print("Content:", document["text"][:400])

    print("\nRetrieval completed successfully!")


if __name__ == "__main__":
    main()
