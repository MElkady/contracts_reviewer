"""Command-line entry point."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter, ValidationError

from contract_reviewer.models.config import load_settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import RedlineProposal, ReviewCommand
from contract_reviewer.runner import RunOutcome, resume_review, run_contract, show_review
from contract_reviewer.services.aws import make_client
from contract_reviewer.storage.dynamodb_playbook import (
    compute_playbook_version,
    load_rules_file,
    seed_playbook,
)

# evals/ and scripts/ live at the repo root (not under src/), so they are not part of
# the installed package. Walk up from this file to find the repo root (the first ancestor
# that contains an evals/ directory) and add it to sys.path before any deferred eval imports.
_here = Path(__file__).resolve()
_repo_root = next((p for p in _here.parents if (p / "evals").is_dir()), None)
if _repo_root is not None:
    _repo_root_str = str(_repo_root)
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)

DEFAULT_RULES_FILE = Path("data/playbook.json")
DEFAULT_LABELS_FILE = Path("data/evaluation/redline_labels.json")
DEFAULT_AGREEMENT_FILE = Path("docs/artifacts/judge-agreement.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="contract_reviewer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    seed = subparsers.add_parser("seed-playbook", help="Validate and write the legal playbook.")
    seed.add_argument(
        "--rules-file",
        type=Path,
        default=DEFAULT_RULES_FILE,
        help="Playbook JSON file to seed (default: data/playbook.json).",
    )
    run = subparsers.add_parser("run", help="Review a contract.")
    run.add_argument("--input", type=Path, required=True, help="Contract metadata JSON file.")
    _add_thread_args(run)
    show = subparsers.add_parser("show-review", help="Show the pending human review.")
    _add_thread_args(show)
    resume = subparsers.add_parser("resume", help="Submit a decision for the pending review.")
    _add_thread_args(resume)
    resume.add_argument("--reviewer-id", required=True)
    resume.add_argument("--action", required=True, choices=["APPROVE", "EDIT", "REJECT"])
    resume.add_argument("--expected-review-version", type=int, required=True)
    resume.add_argument("--approval-target", choices=["CURRENT_TEXT", "PROPOSED_EDITS"])
    resume.add_argument("--notes")
    resume.add_argument(
        "--edited-redline-file", type=Path, help="JSON list of redlines (EDIT only)."
    )
    evaluate = subparsers.add_parser("evaluate", help="Run a live LangSmith experiment.")
    evaluate.add_argument(
        "--dataset", required=True, choices=["dev", "held-out", "baseline", "redteam"]
    )
    evaluate.add_argument("--split", choices=["dev", "held-out"])
    evaluate.add_argument("--repetitions", type=int)
    evaluate.add_argument(
        "--with-judge",
        action="store_true",
        help="Add the advisory redline_judge evaluator (extra Bedrock calls; never gates).",
    )
    agreement = subparsers.add_parser(
        "judge-agreement",
        help="Run the redline judge on the labeled redlines and write the agreement artifact.",
    )
    agreement.add_argument("--labels-file", type=Path, default=DEFAULT_LABELS_FILE)
    agreement.add_argument("--out", type=Path, default=DEFAULT_AGREEMENT_FILE)
    export = subparsers.add_parser("export-results", help="Export an experiment to docs/artifacts.")
    export.add_argument("--experiment", required=True)
    export.add_argument(
        "--against", help="Graph experiment to compare a baseline --experiment against."
    )
    export.add_argument(
        "--from-artifacts",
        action="store_true",
        help="With --against, compare the committed docs/artifacts exports without LangSmith.",
    )
    return parser


def _add_thread_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--thread-id", required=True)
    parser.add_argument("--actor-id", required=True)


def _seed_playbook(args: argparse.Namespace) -> int:
    settings = load_settings()
    report = seed_playbook(
        args.rules_file,
        client=make_client("dynamodb", settings),
        settings=settings,
    )
    print(json.dumps(asdict(report)))
    return 0


def _print_outcome(outcome: RunOutcome) -> int:
    print(outcome.to_json())
    if outcome.failure is not None:
        failure = outcome.failure
        print(f"{failure.stage}:{failure.error_code}: {failure.safe_message}", file=sys.stderr)
    elif outcome.review_error is not None:
        print(f"review:{outcome.review_error}", file=sys.stderr)
    failed = outcome.run_status == "FAILED" or outcome.review_error is not None
    return 2 if failed else 0


def _run(args: argparse.Namespace) -> int:
    outcome = run_contract(
        args.input,
        thread_id=args.thread_id,
        actor_id=args.actor_id,
        settings=load_settings(),
    )
    return _print_outcome(outcome)


def _show_review(args: argparse.Namespace) -> int:
    review = show_review(thread_id=args.thread_id, actor_id=args.actor_id, settings=load_settings())
    print(json.dumps(review))
    return 0


def _read_edits(path: Path) -> list[RedlineProposal]:
    try:
        return TypeAdapter(list[RedlineProposal]).validate_json(path.read_bytes())
    except (OSError, ValueError):
        raise PipelineError(
            "review", "INVALID_EDIT_FILE", "The edited redline file is missing or invalid."
        ) from None


def _build_command(args: argparse.Namespace) -> ReviewCommand:
    edits = _read_edits(args.edited_redline_file) if args.edited_redline_file else None
    try:
        return ReviewCommand(
            action=args.action,
            reviewer_id=args.reviewer_id,
            expected_review_version=args.expected_review_version,
            approval_target=args.approval_target,
            notes=args.notes,
            edited_redlines=edits,
        )
    except ValidationError:
        raise PipelineError(
            "review", "INVALID_COMMAND", "The review options are inconsistent for this action."
        ) from None


def _resume(args: argparse.Namespace) -> int:
    command = _build_command(args)
    outcome = resume_review(
        thread_id=args.thread_id,
        actor_id=args.actor_id,
        command=command,
        settings=load_settings(),
    )
    return _print_outcome(outcome)


_EVAL_SPLITS = {"dev": "dev", "held-out": "held_out", "redteam": "redteam"}


def _evaluate(args: argparse.Namespace) -> int:
    if args.dataset == "baseline" and args.split is None:
        raise PipelineError(
            "evaluate", "SPLIT_REQUIRED", "Baseline runs need --split dev or --split held-out."
        )
    if args.repetitions is not None and args.repetitions < 1:
        raise PipelineError("evaluate", "INVALID_REPETITIONS", "--repetitions must be at least 1.")
    if args.with_judge and args.dataset not in ("dev", "held-out"):
        raise PipelineError(
            "evaluate", "JUDGE_UNSUPPORTED", "--with-judge applies to dev and held-out runs only."
        )
    from langsmith import Client

    from evals.dataset_schema import Split
    from evals.experiment import Kind, run_experiment

    settings = load_settings()
    split = cast(Split, _EVAL_SPLITS[args.split or args.dataset])
    repetitions = settings.eval_repetitions if args.repetitions is None else args.repetitions
    experiment = run_experiment(
        cast(Kind, args.dataset),
        split=split,
        settings=settings,
        repetitions=repetitions,
        client=Client(),
        # Hash of the playbook file that seed-playbook loads, so the run record names the rules.
        playbook_version=compute_playbook_version(load_rules_file(DEFAULT_RULES_FILE)),
        with_judge=args.with_judge,
    )
    print(json.dumps({"experiment": experiment}))
    return 0


def _judge_agreement(args: argparse.Namespace) -> int:
    from evals.judge import RedlineJudge, write_judge_agreement

    settings = load_settings()
    rules = {r.rule_id: r for r in load_rules_file(DEFAULT_RULES_FILE)}
    payload = write_judge_agreement(
        args.labels_file,
        args.out,
        judge=RedlineJudge(settings),
        rules=rules,
        judge_model=settings.bedrock_judge_model_id,
    )
    print(json.dumps({"json": str(args.out), "result": payload["result"]}))
    return 0


def _export_results(args: argparse.Namespace) -> int:
    if args.from_artifacts:
        from evals.export import export_offline_comparison

        if args.against is None:
            print("export:MISSING_AGAINST:--from-artifacts needs --against.", file=sys.stderr)
            return 2
        path = export_offline_comparison(args.experiment, against=args.against)
        print(json.dumps({"json": str(path)}))
        return 0

    from langsmith import Client

    from evals.export import export_comparison, export_results

    if args.against is not None:
        path = export_comparison(
            args.experiment, against=args.against, client=Client(), settings=load_settings()
        )
        print(json.dumps({"json": str(path)}))
        return 0
    json_path, csv_path = export_results(args.experiment, client=Client(), settings=load_settings())
    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        match args.command:
            case "seed-playbook":
                return _seed_playbook(args)
            case "run":
                return _run(args)
            case "show-review":
                return _show_review(args)
            case "resume":
                return _resume(args)
            case "evaluate":
                return _evaluate(args)
            case "export-results":
                return _export_results(args)
            case "judge-agreement":
                return _judge_agreement(args)
            case _:
                parser.error(f"unsupported command: {args.command}")
    except ValidationError as exc:
        print(
            f"config:INVALID_SETTINGS: {exc.error_count()} validation error(s) in settings.",
            file=sys.stderr,
        )
        return 2
    except PipelineError as exc:
        print(f"{exc.stage}:{exc.error_code}: {exc.safe_message}", file=sys.stderr)
        return 2
    return 2
