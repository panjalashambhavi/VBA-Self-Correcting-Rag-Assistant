
import json
import random
import hashlib

from pathlib import Path
from collections import Counter
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]

SEED = 42
DEV_SIZE = 500


def save_json(records, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved {len(records)} records: {path}")


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def describe(records):

    return {
        "questions": len(records),
        "question_types": dict(
            Counter(
                item["type"]
                for item in records
            )
        ),
        "difficulty_levels": dict(
            Counter(
                item.get("level", "unknown")
                for item in records
            )
        )
    }


def main():

    print("Loading full HotpotQA dataset...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "distractor",
        split="validation"
    )

    records = [dict(item) for item in dataset]

    print("Total questions:", len(records))

    pilot_path = (
        ROOT / "data/raw/pilot_50.json"
    )

    with open(
        pilot_path, encoding="utf-8"
    ) as file:

        pilot = json.load(file)

    pilot_ids = {
        item["id"] for item in pilot
    }

    # Preserve previously selected development data
    old_dev_path = (
        ROOT / "data/development/dev_200.json"
    )

    with open(
        old_dev_path, encoding="utf-8"
    ) as file:

        old_dev = json.load(file)

    old_dev_ids = {
        item["id"] for item in old_dev
    }

    assert pilot_ids.isdisjoint(old_dev_ids)

    remaining = [
        item for item in records
        if item["id"] not in pilot_ids
        and item["id"] not in old_dev_ids
    ]

    random.Random(SEED).shuffle(remaining)

    additional_dev = DEV_SIZE - len(old_dev)

    assert additional_dev >= 0

    development = (
        old_dev + remaining[:additional_dev]
    )

    evaluation = remaining[additional_dev:]

    dev_ids = {
        item["id"] for item in development
    }

    eval_ids = {
        item["id"] for item in evaluation
    }

    assert pilot_ids.isdisjoint(dev_ids)
    assert pilot_ids.isdisjoint(eval_ids)
    assert dev_ids.isdisjoint(eval_ids)

    assert (
        len(pilot)
        + len(development)
        + len(evaluation)
        == len(records)
    )

    dev_path = (
        ROOT / "data/development/dev_500.json"
    )

    eval_path = (
        ROOT / "data/test/eval_6855.json"
    )

    save_json(development, dev_path)
    save_json(evaluation, eval_path)

    manifest = {
        "dataset": "HotpotQA",
        "configuration": "distractor",
        "source_split": "validation",
        "dataset_fingerprint": dataset._fingerprint,
        "random_seed": SEED,
        "total_questions": len(records),
        "pilot": describe(pilot),
        "development": describe(development),
        "evaluation": describe(evaluation),
        "sha256": {
            "pilot": file_hash(pilot_path),
            "development": file_hash(dev_path),
            "evaluation": file_hash(eval_path)
        },
        "split_overlap": False
    }

    manifest_path = (
        ROOT / "data/dataset_manifest.json"
    )

    with open(
        manifest_path, "w", encoding="utf-8"
    ) as file:

        json.dump(manifest, file, indent=4)

    print("\nDATASET DISTRIBUTION")

    print(
        json.dumps(manifest, indent=4)
    )

    print("\nFull dataset preparation completed!")


if __name__ == "__main__":
    main()
