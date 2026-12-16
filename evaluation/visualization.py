
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

FIGURES = RESULTS / "figures"

FIGURES.mkdir(exist_ok=True)


def baseline_metrics():

    with open(
        RESULTS / "vanilla_rag_pilot_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    labels = [
        "Exact Match",
        "Answer F1",
        "Recall@3",
        "Complete Evidence"
    ]

    values = [
        summary["exact_match_percent"],
        summary["answer_f1_percent"],
        summary["retrieval_recall_percent"],
        summary["complete_evidence_percent"]
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bars = ax.bar(
        labels,
        values,
        color="#426B9A",
        edgecolor="black",
        linewidth=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_ylabel("Performance (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Vanilla RAG: HotpotQA Pilot (n=50)"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.xticks(rotation=15)

    plt.tight_layout()

    fig.savefig(
        FIGURES / "baseline_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / "baseline_metrics.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def failure_distribution():

    df = pd.read_csv(
        RESULTS / "vanilla_rag_failure_analysis.csv"
    )

    counts = df["failure_category"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    bars = ax.barh(
        counts.index,
        counts.values,
        color="#64748B",
        edgecolor="black",
        linewidth=0.6
    )

    ax.bar_label(bars, padding=4)

    ax.set_xlabel("Number of questions")

    ax.set_title(
        "Baseline Outcome Distribution"
    )

    ax.set_xlim(0, max(counts.values) * 1.25)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    fig.savefig(
        FIGURES / "failure_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / "failure_distribution.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":

    baseline_metrics()

    failure_distribution()

    print("Research figures generated successfully!")

    print("Output directory:", FIGURES)
