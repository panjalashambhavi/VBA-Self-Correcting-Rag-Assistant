
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_questions(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_documents(record):
    documents = []

    context = record["context"]

    titles = context["title"]
    sentence_groups = context["sentences"]

    for title, sentences in zip(titles, sentence_groups):

        clean_sentences = [
            " ".join(sentence.split())
            for sentence in sentences
            if sentence.strip()
        ]

        text = " ".join(clean_sentences)

        if not text:
            continue

        documents.append({
            "document_id": (
                f"{record['id']}_{len(documents)}"
            ),
            "title": title,
            "text": text,
            "content": f"{title}: {text}"
        })

    return documents


def main():
    dataset_path = ROOT / "data/raw/pilot_50.json"

    questions = load_questions(dataset_path)

    print("Total questions:", len(questions))

    record = questions[0]

    documents = build_documents(record)

    print("\nQuestion:")
    print(record["question"])

    print("\nAvailable documents:", len(documents))

    for document in documents[:3]:

        print("\n" + "=" * 50)

        print("Document ID:", document["document_id"])
        print("Title:", document["title"])
        print("Content:", document["text"][:300])

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
