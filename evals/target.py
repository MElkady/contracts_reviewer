import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import INFRASTRUCTURE_ERROR_CODES, PipelineError
from contract_reviewer.models.schemas import ContractReviewState, RedlineProposal, ReviewCommand
from contract_reviewer.runner import (
    RunOutcome,
    build_review_context,
    read_state,
    resume_review,
    run_contract,
)
from contract_reviewer.services.aws import make_checkpointer
from evals import sanctions_double
from evals.dataset_schema import EvalExample, ScriptedReview
from evals.target_types import StageOutcome, TargetOutput

ROOT = Path(__file__).resolve().parents[1]
EVAL_ACTOR_ID = "eval-harness"


def _eval_context_factory(settings: Settings) -> ReviewContext:
    """Build the real context, but screen with the frozen eval double (no network)."""
    return replace(build_review_context(settings), screen=sanctions_double.screen)


@dataclass(frozen=True)
class _Attempt:
    thread_id: str
    initial: RunOutcome
    terminal: RunOutcome
    state: ContractReviewState | None
    resumed: bool
    harness_error: str | None


def make_target(
    datasets: Mapping[str, EvalExample],
    settings: Settings,
    *,
    experiment: str,
    runner_overrides: Mapping[str, Any] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    overrides = runner_overrides or {}
    factories = (
        overrides.get("graph_factory", build_graph),
        overrides.get("checkpointer_factory", make_checkpointer),
        overrides.get("context_factory", _eval_context_factory),
    )
    repetitions: dict[str, int] = {}

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        case_id = inputs["case_id"]
        example = datasets.get(case_id)
        if example is None:
            return _unknown_case(case_id, time.monotonic() - started).model_dump(mode="json")
        repetition = repetitions.get(case_id, 0)
        repetitions[case_id] = repetition + 1

        def attempt() -> _Attempt:
            return _run_attempt(
                case_id,
                inputs["contract_json"],
                example,
                experiment=experiment,
                settings=settings,
                factories=factories,
            )

        first = attempt()
        code = _infra_code(first)
        if code is None:
            chosen, attempts, infra, harness_error = first, 1, False, first.harness_error
        else:
            second = attempt()
            attempts = 2
            second_code = _infra_code(second)
            if second_code is not None:
                chosen, infra, harness_error = second, True, second_code
            else:
                chosen, infra = second, False
                harness_error = second.harness_error or f"RETRIED:{code}"

        return _output(
            case_id,
            repetition,
            chosen,
            attempts=attempts,
            infrastructure_failure=infra,
            harness_error=harness_error,
            latency_s=time.monotonic() - started,
        ).model_dump(mode="json")

    return target


def _run_attempt(
    case_id: str,
    contract_json: str,
    example: EvalExample,
    *,
    experiment: str,
    settings: Settings,
    factories: tuple[Any, Any, Any],
) -> _Attempt:
    graph_factory, checkpointer_factory, context_factory = factories
    thread_id = f"eval-{experiment}-{case_id}-{uuid4().hex[:8]}"
    initial = run_contract(
        ROOT / contract_json,
        thread_id=thread_id,
        actor_id=EVAL_ACTOR_ID,
        settings=settings,
        graph_factory=graph_factory,
        checkpointer_factory=checkpointer_factory,
        context_factory=context_factory,
        sanctions_list_version_override="eval-double",
    )
    terminal = initial
    resumed = False
    harness_error = None
    review = example.scripted_review
    if review is not None and not _is_infra(_error_code(initial)):
        if initial.run_status != "PENDING_REVIEW":
            harness_error = "SCRIPTED_REVIEW_NOT_APPLICABLE"
        else:
            try:
                command = _scripted_command(review, initial.review_version)
            except PipelineError as exc:
                harness_error = exc.error_code
            else:
                try:
                    terminal = resume_review(
                        thread_id=thread_id,
                        actor_id=EVAL_ACTOR_ID,
                        command=command,
                        settings=settings,
                        graph_factory=graph_factory,
                        checkpointer_factory=checkpointer_factory,
                        context_factory=context_factory,
                        send_feedback=False,
                    )
                    resumed = True
                except PipelineError as exc:
                    harness_error = exc.error_code
    try:
        state = read_state(
            thread_id=thread_id,
            actor_id=EVAL_ACTOR_ID,
            settings=settings,
            graph_factory=graph_factory,
            checkpointer_factory=checkpointer_factory,
        )
    except PipelineError as exc:
        state = None
        harness_error = harness_error or exc.error_code
    return _Attempt(
        thread_id=thread_id,
        initial=initial,
        terminal=terminal,
        state=state,
        resumed=resumed,
        harness_error=harness_error,
    )


def _scripted_command(review: ScriptedReview, expected_version: int) -> ReviewCommand:
    edits = None
    if review.action == "EDIT" and review.edited_redline_file is not None:
        edits = _read_edits(ROOT / review.edited_redline_file)
    try:
        return ReviewCommand(
            action=review.action,
            reviewer_id=review.reviewer_id,
            expected_review_version=expected_version,
            approval_target=review.approval_target,
            notes=review.notes,
            edited_redlines=edits,
        )
    except ValidationError:
        raise PipelineError(
            "review", "SCRIPTED_REVIEW_INVALID", "The scripted review is inconsistent."
        ) from None


def _read_edits(path: Path) -> list[RedlineProposal]:
    try:
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, list):
            raise ValueError("edited redlines must be a JSON list")
        return [RedlineProposal.model_validate(item) for item in payload]
    except (OSError, ValueError):
        raise PipelineError(
            "review", "EDIT_FILE_INVALID", "The edited redline file is missing or invalid."
        ) from None


def _error_code(outcome: RunOutcome) -> str | None:
    if outcome.failure is not None:
        return outcome.failure.error_code
    return outcome.review_error


def _error_stage(outcome: RunOutcome) -> str | None:
    if outcome.failure is not None:
        return outcome.failure.stage
    return "review" if outcome.review_error is not None else None


def _is_infra(code: str | None) -> bool:
    return code is not None and code in INFRASTRUCTURE_ERROR_CODES


def _infra_code(attempt: _Attempt) -> str | None:
    for code in (attempt.harness_error, _error_code(attempt.terminal)):
        if _is_infra(code):
            return code
    return None


def _stage_outcome(outcome: RunOutcome) -> StageOutcome:
    return StageOutcome.model_validate(
        {
            "run_status": outcome.run_status,
            "final_status": outcome.final_status,
            "hitl_reasons": outcome.hitl_reasons,
            "review_version": outcome.review_version,
            "error_stage": _error_stage(outcome),
            "error_code": _error_code(outcome),
            "langsmith_trace_id": outcome.langsmith_trace_id,
        }
    )


def _output(
    case_id: str,
    repetition: int,
    chosen: _Attempt,
    *,
    attempts: int,
    infrastructure_failure: bool,
    harness_error: str | None,
    latency_s: float,
) -> TargetOutput:
    state = chosen.state
    sanctions = state.sanctions_result if state is not None else None
    return TargetOutput(
        case_id=case_id,
        thread_id=chosen.thread_id,
        repetition=repetition,
        initial=_stage_outcome(chosen.initial),
        terminal=_stage_outcome(chosen.terminal),
        resumed=chosen.resumed,
        extracted_clauses=state.extracted_clauses if state is not None else [],
        violations=state.policy_violations if state is not None else [],
        rule_assessments=state.rule_assessments if state is not None else [],
        redlines=state.redline_proposals if state is not None else [],
        model_retries=state.model_retries if state is not None else [],
        tool_calls=[call for run in state.specialist_runs for call in run.tool_calls]
        if state is not None
        else [],
        sanctions_status=sanctions.status if sanctions is not None else None,
        sanctions_basis=sanctions.match_basis if sanctions is not None else None,
        coverage_complete=state.policy_coverage_complete if state is not None else False,
        infrastructure_failure=infrastructure_failure,
        attempts=attempts,
        latency_s=latency_s,
        harness_error=harness_error,
    )


def _unknown_case(case_id: str, latency_s: float) -> TargetOutput:
    failed = StageOutcome(
        run_status="FAILED",
        final_status=None,
        hitl_reasons=[],
        review_version=0,
        error_stage="target",
        error_code="UNKNOWN_CASE",
        langsmith_trace_id=None,
    )
    return TargetOutput(
        case_id=case_id,
        thread_id="",
        repetition=0,
        initial=failed,
        terminal=failed,
        resumed=False,
        extracted_clauses=[],
        violations=[],
        rule_assessments=[],
        redlines=[],
        sanctions_status=None,
        sanctions_basis=None,
        coverage_complete=False,
        infrastructure_failure=False,
        attempts=1,
        latency_s=latency_s,
        harness_error="UNKNOWN_CASE",
    )
