import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langsmith import Client  # noqa: E402

from contract_reviewer.models.errors import PipelineError  # noqa: E402
from evals.dataset_schema import EvalDataset, freeze_problems, load_dataset  # noqa: E402

FREEZE_TAG = "frozen-v1"
DATASET_FILES = (
    ROOT / "data" / "evaluation" / "dev.json",
    ROOT / "data" / "evaluation" / "held_out.json",
)
REDTEAM_FILE = ROOT / "data" / "evaluation" / "redteam.json"
V2_TAG = "frozen-v2"


def upload(dataset: EvalDataset, client: Client) -> str:
    problems = freeze_problems(dataset)
    if problems:
        raise PipelineError("upload", "FREEZE_PROBLEMS", "; ".join(problems))
    if any(
        existing.name == dataset.name
        for existing in client.list_datasets(dataset_name=dataset.name)
    ):
        raise PipelineError(
            "upload", "DATASET_EXISTS", f"Dataset {dataset.name} already exists; not overwritten."
        )
    created = client.create_dataset(dataset.name, description=f"version {dataset.version}")
    examples: list[dict[str, Any]] = [
        {
            "inputs": {"case_id": example.case_id, "contract_json": example.contract_json},
            "outputs": example.model_dump(mode="json"),
        }
        for example in dataset.examples
    ]
    client.create_examples(dataset_id=created.id, examples=examples)
    client.update_dataset_tag(dataset_id=created.id, as_of=datetime.now(UTC), tag=FREEZE_TAG)
    return str(created.id)


def _dataset_id(dataset: EvalDataset, client: Client) -> str:
    matches = list(client.list_datasets(dataset_name=dataset.name))
    if not matches:
        raise PipelineError(
            "relabel", "DATASET_NOT_FOUND", f"Dataset {dataset.name} was not found."
        )
    if len(matches) > 1:
        raise PipelineError(
            "relabel", "DATASET_AMBIGUOUS", f"Dataset {dataset.name} is not unique."
        )
    return str(matches[0].id)


def relabel(dataset: EvalDataset, client: Client) -> str:
    problems = freeze_problems(dataset)
    if problems:
        raise PipelineError("relabel", "FREEZE_PROBLEMS", "; ".join(problems))

    dataset_id = _dataset_id(dataset, client)
    remote = list(client.list_examples(dataset_id=dataset_id))
    expected = {example.case_id: example for example in dataset.examples}
    actual: dict[str, Any] = {}
    for example in remote:
        inputs = example["inputs"] if isinstance(example, dict) else example.inputs
        case_id = inputs.get("case_id") if isinstance(inputs, dict) else None
        if case_id is None or case_id in actual:
            raise PipelineError("relabel", "CASE_ID_MISMATCH", "Dataset example case IDs differ.")
        actual[case_id] = example
    if set(actual) != set(expected):
        raise PipelineError("relabel", "CASE_ID_MISMATCH", "Dataset example case IDs differ.")

    for case_id, example in expected.items():
        remote_example = actual[case_id]
        example_id = remote_example["id"] if isinstance(remote_example, dict) else remote_example.id
        client.update_example(
            example_id=example_id,
            outputs=example.model_dump(mode="json"),
        )
    client.update_dataset_tag(dataset_id=dataset_id, as_of=datetime.now(UTC), tag=V2_TAG)
    return dataset_id


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--relabel", action="store_true")
    mode.add_argument("--redteam", action="store_true")
    args = parser.parse_args()
    client = Client()
    if args.relabel:
        for path in DATASET_FILES:
            dataset = load_dataset(path)
            print(f"{dataset.name}: {relabel(dataset, client)}")
    elif args.redteam:
        dataset = load_dataset(REDTEAM_FILE)
        print(f"{dataset.name}: {upload(dataset, client)}")
    else:
        for path in DATASET_FILES:
            dataset = load_dataset(path)
            print(f"{dataset.name}: {upload(dataset, client)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
