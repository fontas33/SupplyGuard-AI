"""Create or update the LangSmith dataset from support-data/evaluation/eval_cases.jsonl.

    uv run python -m evals.upload_dataset

Safe to run again: examples are matched by case_id, so old experiments stay comparable.
"""

from __future__ import annotations

from langsmith import Client

from evals.dataset import load_cases, to_example

DATASET_NAME = "supplyguard-eval"


def main() -> None:
    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(
            DATASET_NAME, description="SupplyGuard AI: the 105 cases of eval_cases.jsonl"
        )
    existing = {
        (ex.metadata or {}).get("case_id"): ex for ex in client.list_examples(dataset_id=dataset.id)
    }
    new = []
    for case in load_cases():
        example = to_example(case)
        if case.id in existing:
            client.update_example(
                existing[case.id].id,
                inputs=example["inputs"],
                outputs=example["outputs"],
                metadata=example["metadata"],
            )
        else:
            new.append(example)
    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    print(f"Dataset '{DATASET_NAME}': {len(new)} created, {len(existing)} updated.")


if __name__ == "__main__":
    main()
