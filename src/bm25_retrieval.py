
import re
import numpy as np

from rank_bm25 import BM25Okapi

from preprocessing import (
    load_questions,
    build_documents,
    ROOT
)


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


class BM25Retriever:

    def __init__(
        self,
        top_k=3,
        k1=1.5,
        b=0.75
    ):

        self.top_k = top_k
        self.k1 = k1
        self.b = b

        self.documents = []
        self.index = None

    def index_documents(self, documents):

        self.documents = list(documents)

        if not self.documents:

            self.index = None
            return

        tokenized_corpus = [
            tokenize(document["content"])
            for document in self.documents
        ]

        self.index = BM25Okapi(
            tokenized_corpus,
            k1=self.k1,
            b=self.b
        )

    def retrieve(self, query, top_k=None):

        if self.index is None:

            return []

        k = self.top_k if top_k is None else top_k

        query_tokens = tokenize(query)

        scores = np.asarray(
            self.index.get_scores(query_tokens)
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


if __name__ == "__main__":

    questions = load_questions(
        ROOT / "data/raw/pilot_50.json"
    )

    record = questions[0]

    documents = build_documents(record)

    retriever = BM25Retriever(top_k=3)

    retriever.index_documents(documents)

    results = retriever.retrieve(
        record["question"]
    )

    print("\nQuestion:", record["question"])

    print("\nBM25 Top-3 Retrieved Documents:")

    for rank, document in enumerate(results, 1):

        print("\n" + "=" * 50)

        print("Rank:", rank)

        print("Title:", document["title"])

        print(
            "BM25 Score:",
            round(document["retrieval_score"], 4)
        )

        print(
            "Content:",
            document["content"][:400]
        )

    print("\nBM25 retrieval test completed!")
