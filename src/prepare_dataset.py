
import json
import random
from pathlib import Path
from datasets import load_dataset

# Project configuration
SEED = 42
PILOT_SIZE = 50
DEV_SIZE = 200
TEST_SIZE = 500

ROOT = Path(__file__).resolve().parents[1]


def save_dataset(records, file_path):
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    print(f"Saved {len(records)} questions to {file_path}")


def main():
    print("Loading HotpotQA dataset...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "distractor",
        split="validation"
    )

    print("Total available questions:", len(dataset))

    # Preserve the first 50 questions for the pilot
    pilot = [dict(dataset[i]) for i in range(PILOT_SIZE)]

    # Randomly select separate development and test sets
    indices = list(range(PILOT_SIZE, len(dataset)))

    random.Random(SEED).shuffle(indices)

    dev_indices = indices[:DEV_SIZE]

    test_indices = indices[
        DEV_SIZE:DEV_SIZE + TEST_SIZE
    ]

    development = [dict(dataset[i]) for i in dev_indices]
    test = [dict(dataset[i]) for i in test_indices]

    # Verify that no question appears in multiple subsets
    pilot_ids = {item["id"] for item in pilot}
    dev_ids = {item["id"] for item in development}
    test_ids = {item["id"] for item in test}

    assert pilot_ids.isdisjoint(dev_ids)
    assert pilot_ids.isdisjoint(test_ids)
    assert dev_ids.isdisjoint(test_ids)

    save_dataset(
        pilot,
        ROOT / "data/raw/pilot_50.json"
    )

    save_dataset(
        development,
        ROOT / "data/development/dev_200.json"
    )

    save_dataset(
        test,
        ROOT / "data/test/test_500.json"
    )

    print("\nDataset preparation completed!")

    print("\nSample pilot question:")
    print("Question:", pilot[0]["question"])
    print("Reference answer:", pilot[0]["answer"])
    print("Question type:", pilot[0]["type"])

    print("\nNo overlap between dataset subsets.")


if __name__ == "__main__":
    main()
