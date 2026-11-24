"""Create or update the LangSmith dataset from support-data/evaluation/eval_cases.jsonl.

    uv run python -m evals.upload_dataset

Safe to run again: examples are matched by case_id, so old experiments stay comparable.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from app.guardrails.data import REPO_ROOT
from evals.dataset import load_cases, to_example

DATASET_NAME = "supplyguard-eval"


def load_langsmith_env(env_file: Path | None = None) -> None:
    """Read .env (LANGSMITH_API_KEY, LANGSMITH_ENDPOINT, ...) before any LangSmith call.

    Without it the client falls back to the US endpoint, and a key of the EU workspace that the
    project uses (https://eu.api.smith.langchain.com) is answered with 401 "Invalid token".
    """
    load_dotenv(env_file or REPO_ROOT / ".env")  # values already in the environment win
    if not os.getenv("LANGSMITH_API_KEY"):
        raise SystemExit("LANGSMITH_API_KEY is not set: add it to .env (never to the repo).")


def langsmith_client(env_file: Path | None = None) -> Client:
    load_langsmith_env(env_file)
    return Client()


def main() -> None:
    client = langsmith_client()
    print(f"LangSmith endpoint: {client.api_url}")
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
