
import re
import string
from collections import Counter


def normalize_answer(text):

    text = str(text).lower()

    text = "".join(
        char for char in text
        if char not in string.punctuation
    )

    text = re.sub(
        r"\b(a|an|the)\b",
        " ",
        text
    )

    return " ".join(text.split())


def exact_match(prediction, ground_truth):

    return float(
        normalize_answer(prediction)
        == normalize_answer(ground_truth)
    )


def answer_f1(prediction, ground_truth):

    prediction = normalize_answer(prediction)
    ground_truth = normalize_answer(ground_truth)

    special_answers = ["yes", "no", "noanswer"]

    if (
        prediction in special_answers
        or ground_truth in special_answers
    ) and prediction != ground_truth:

        return 0.0

    prediction_tokens = prediction.split()
    ground_truth_tokens = ground_truth.split()

    common = (
        Counter(prediction_tokens)
        & Counter(ground_truth_tokens)
    )

    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)

    recall = num_same / len(ground_truth_tokens)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def retrieval_recall(documents, supporting_facts):

    gold_titles = set(
        supporting_facts["title"]
    )

    retrieved_titles = {
        document["title"]
        for document in documents
    }

    if not gold_titles:
        return 0.0

    return (
        len(gold_titles & retrieved_titles)
        / len(gold_titles)
    )


def evidence_complete(documents, supporting_facts):

    gold_titles = set(
        supporting_facts["title"]
    )

    retrieved_titles = {
        document["title"]
        for document in documents
    }

    return float(
        bool(gold_titles)
        and gold_titles.issubset(retrieved_titles)
    )


if __name__ == "__main__":

    print(
        "Exact Match:",
        exact_match("New Delhi", "New Delhi")
    )

    print(
        "Answer F1:",
        answer_f1("New Delhi India", "New Delhi")
    )

    print(
        "Incorrect Yes/No:",
        answer_f1("yes", "no")
    )

    print("Metric tests completed!")
