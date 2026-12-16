
import json
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "results/vanilla_rag_pilot.csv"

OUTPUT = ROOT / "results"


def main():

    df = pd.read_csv(INPUT)

    total = len(df)

    correct = df["exact_match"] == 1

    complete = df["evidence_complete"] == 1

    df["failure_category"] = "Unclassified"

    df.loc[
        correct & complete,
        "failure_category"
    ] = "Correct with complete retrieval"

    df.loc[
        correct & ~complete,
        "failure_category"
    ] = "Correct with incomplete retrieval"

    df.loc[
        ~correct & complete,
        "failure_category"
    ] = "Incorrect with complete retrieval"

    df.loc[
        ~correct & ~complete,
        "failure_category"
    ] = "Incorrect with incomplete retrieval"

    print("\n" + "=" * 60)
    print("VANILLA RAG FAILURE ANALYSIS")
    print("=" * 60)

    print("\nTotal questions:", total)

    print("Exact matches:", int(correct.sum()))

    print("Non-exact matches:", int((~correct).sum()))

    print(
        "Complete evidence:",
        int(complete.sum())
    )

    print(
        "Incomplete evidence:",
        int((~complete).sum())
    )

    print("\nFAILURE CATEGORY DISTRIBUTION")

    counts = df["failure_category"].value_counts()

    for category, count in counts.items():

        print(
            f"{category}: {count} "
            f"({count / total * 100:.2f}%)"
        )

    print("\nPERFORMANCE BY QUESTION TYPE")

    type_summary = df.groupby(
        "question_type"
    ).agg(
        questions=("question_id", "count"),
        exact_match=("exact_match", "mean"),
        answer_f1=("answer_f1", "mean"),
        retrieval_recall=("retrieval_recall", "mean"),
        evidence_complete=("evidence_complete", "mean")
    )

    metric_columns = [
        "exact_match",
        "answer_f1",
        "retrieval_recall",
        "evidence_complete"
    ]

    type_summary[metric_columns] *= 100

    print(type_summary.round(2).to_string())

    print("\nPERFORMANCE BY EVIDENCE COMPLETENESS")

    evidence_summary = df.groupby(
        "evidence_complete"
    ).agg(
        questions=("question_id", "count"),
        exact_match=("exact_match", "mean"),
        answer_f1=("answer_f1", "mean")
    )

    evidence_summary[
        ["exact_match", "answer_f1"]
    ] *= 100

    print(evidence_summary.round(2).to_string())

    print("\nSAMPLE FAILED QUESTIONS")

    failures = df[~correct]

    for _, row in failures.head(5).iterrows():

        print("\n" + "-" * 50)

        print("Question:", row["question"])

        print(
            "Prediction:",
            row["predicted_answer"]
        )

        print(
            "Reference:",
            row["reference_answer"]
        )

        print(
            "Retrieved titles:",
            row["retrieved_titles"]
        )

        print(
            "Required titles:",
            row["gold_titles"]
        )

        print(
            "Category:",
            row["failure_category"]
        )

    df.to_csv(
        OUTPUT / "vanilla_rag_failure_analysis.csv",
        index=False
    )

    type_summary.to_csv(
        OUTPUT / "performance_by_question_type.csv"
    )

    evidence_summary.to_csv(
        OUTPUT / "performance_by_evidence.csv"
    )

    summary = {
        "total_questions": total,
        "exact_matches": int(correct.sum()),
        "non_exact_matches": int((~correct).sum()),
        "complete_evidence": int(complete.sum()),
        "incomplete_evidence": int((~complete).sum()),
        "failure_categories": {
            key: int(value)
            for key, value in counts.items()
        }
    }

    with open(
        OUTPUT / "failure_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nFailure analysis completed successfully!")


if __name__ == "__main__":
    main()
