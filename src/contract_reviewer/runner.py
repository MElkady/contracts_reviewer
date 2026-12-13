"""Wires the real dependencies and drives the review graph for the CLI."""

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from langsmith import traceable, tracing_context

from contract_reviewer.agents.specialist import BedrockSpecialist
from contract_reviewer.feedback import send_review_feedback
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.hitl import load_reviewer_registry
from contract_reviewer.graph.packet import current_trace_id
from contract_reviewer.graph.routing import is_hard_block
from contract_reviewer.graph.workflow import ReviewGraph, build_graph
from contract_reviewer.integrations.sanctions_service import (
    sanctions_list_version,
    screen_counterparty,
)
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError, botocore_error, dependency_error_code
from contract_reviewer.models.schemas import (
    CLAUSE_CATEGORIES,
    ClauseExtractionOutput,
    ContractReviewState,
    ContractType,
    CriticReview,
    FinalAuditPacket,
    HITLRequest,
    JurisdictionCode,
    PlaybookRule,
    RedlineDraftOutput,
    ReviewCommand,
    ReviewResume,
    RunFailure,
    RunStatus,
    SanctionsResult,
)
from contract_reviewer.services.aws import make_checkpointer, make_client
from contract_reviewer.services.llm import (
    BedrockStructuredCaller,
    load_prompt,
    load_specialist_prompt,
)
from contract_reviewer.storage.contract_text import ContractTextStore, load_contract_input
from contract_reviewer.storage.dynamodb_audit_feedback import save_audit_packet
from contract_reviewer.storage.dynamodb_playbook import (
    load_applicable_rules,
    read_playbook_version,
)

type GraphFactory = Callable[[BaseCheckpointSaver | None], ReviewGraph]
type CheckpointerFactory = Callable[[Settings], BaseCheckpointSaver]
type ContextFactory = Callable[..., ReviewContext]

TRACE_TAGS = ["vendor-contract-review"]
_UNAVAILABLE = "UNAVAILABLE"
_PROMPTS = ("extractor", "drafter", "critic")


def prompt_versions() -> dict[str, str]:
    versions = {name: load_prompt(name).sha256 for name in _PROMPTS}
    versions.update({f"auditor:{c}": load_specialist_prompt(c).sha256 for c in CLAUSE_CATEGORIES})
    return versions


def trace_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return only safe, scalar review facts for the root trace output."""
    interrupted = "__interrupt__" in result
    state = ContractReviewState.model_validate(
        {key: value for key, value in result.items() if key != "__interrupt__"}
    )
    violations = state.policy_violations
    sanctions_status = state.sanctions_result.status if state.sanctions_result else None
    return {
        "run_status": "PENDING_REVIEW" if interrupted else state.run_status,
        "final_status": None if interrupted else state.final_status,
        "hitl_reasons": list(state.hitl_reasons),
        "violation_count": len(violations),
        "critical_violation_count": sum(v.severity == "CRITICAL" for v in violations),
        "sanctions_status": sanctions_status,
        "hard_block": is_hard_block(state),
        "reviewed": bool(state.reviewer_action_history),
    }


@dataclass(frozen=True)
class RunOutcome:
    thread_id: str
    run_id: str
    run_status: RunStatus
    final_status: str | None
    hitl_reasons: list[str]
    review_version: int
    failure: RunFailure | None
    review_error: str | None
    langsmith_trace_id: str | None

    def to_json(self) -> str:
        data = asdict(self)
        data["failure"] = self.failure.model_dump(mode="json") if self.failure else None
        return json.dumps(data)


def build_review_context(settings: Settings) -> ReviewContext:
    ddb = make_client("dynamodb", settings)

    def load_rules(
        contract_type: ContractType, jurisdiction: JurisdictionCode
    ) -> list[PlaybookRule]:
        return load_applicable_rules(contract_type, jurisdiction, client=ddb, settings=settings)

    def playbook_version() -> str:
        return read_playbook_version(client=ddb, settings=settings)

    def screen(counterparty_name: str, jurisdiction: JurisdictionCode) -> SanctionsResult:
        return screen_counterparty(counterparty_name, jurisdiction, settings=settings)

    def save_packet(packet: FinalAuditPacket) -> None:
        save_audit_packet(packet, client=ddb, settings=settings)

    return ReviewContext(
        settings=settings,
        text_store=ContractTextStore(settings.contract_data_dir, settings.max_contract_chars),
        extractor=BedrockStructuredCaller(
            model_id=settings.bedrock_model_id,
            schema=ClauseExtractionOutput,
            stage="extraction",
            settings=settings,
        ),
        specialist=BedrockSpecialist(settings=settings),
        drafter=BedrockStructuredCaller(
            model_id=settings.bedrock_model_id,
            schema=RedlineDraftOutput,
            stage="redline_drafting",
            settings=settings,
        ),
        critic=BedrockStructuredCaller(
            model_id=settings.bedrock_critic_model_id,
            schema=CriticReview,
            stage="legal_critic",
            settings=settings,
        ),
        load_rules=load_rules,
        read_playbook_version=playbook_version,
        screen=screen,
        save_packet=save_packet,
        reviewers=load_reviewer_registry(settings.reviewer_registry_path),
        model_ids={
            "extractor": settings.bedrock_model_id,
            "specialists": settings.bedrock_model_id,
            "drafter": settings.bedrock_model_id,
            "critic": settings.bedrock_critic_model_id,
        },
        prompt_versions=prompt_versions(),
        now=lambda: datetime.now(UTC),
    )


# Run inputs and outputs carry contract content; keep them off the root trace.
def _root_process_outputs(output: tuple[dict[str, Any], str | None] | None) -> dict[str, Any]:
    return trace_summary(output[0] if output else {})


@traceable(
    name="contract_review",
    process_inputs=lambda _: {},
    process_outputs=_root_process_outputs,
)
def _root_run(call: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], str | None]:
    return call(), current_trace_id()


def _traced(call: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], str | None]:
    # ty cannot bind langsmith's ParamSpec-typed wrapper to the single `call` argument.
    return _root_run(call)  # ty: ignore[invalid-argument-type]


def _invoke_traced(
    graph: ReviewGraph,
    graph_input: Any,
    *,
    config: RunnableConfig,
    ctx: ReviewContext,
    settings: Settings,
    contract_id: str,
    run_id: str,
    thread_id: str,
    sanctions_snapshot_id: str,
) -> tuple[dict[str, Any], str | None]:
    metadata = {
        "contract_id": contract_id,
        "run_id": run_id,
        "thread_id": thread_id,
        "model_ids": dict(ctx.model_ids),
        "prompt_versions": dict(ctx.prompt_versions),
        "sanctions_snapshot_id": sanctions_snapshot_id,
    }
    with tracing_context(
        tags=TRACE_TAGS,
        metadata=metadata,
    ):
        return _traced(lambda: graph.invoke(graph_input, config=config, context=ctx))


def _failure(run_id: str, stage: str, error_code: str, safe_message: str) -> RunFailure:
    return RunFailure(
        run_id=run_id,
        stage=stage,
        error_code=error_code,
        safe_message=safe_message,
        failed_at_utc=datetime.now(UTC),
    )


def _failed_outcome(thread_id: str, run_id: str, failure: RunFailure) -> RunOutcome:
    return RunOutcome(
        thread_id=thread_id,
        run_id=run_id,
        run_status="FAILED",
        final_status=None,
        hitl_reasons=[],
        review_version=0,
        failure=failure,
        review_error=None,
        langsmith_trace_id=None,
    )


def _checkpoint_failure(run_id: str, exc: BaseException) -> RunFailure:
    return _failure(
        run_id, "checkpoint", dependency_error_code(exc), "The checkpoint store call failed."
    )


def _escaped_failure(run_id: str, exc: BaseException) -> RunFailure:
    if botocore_error(exc) is not None:
        return _checkpoint_failure(run_id, exc)
    return _failure(
        run_id,
        "runner",
        "UNEXPECTED_ERROR",
        "The review step failed unexpectedly; the thread may still be pending.",
    )


def _outcome_from(
    graph: ReviewGraph, config: RunnableConfig, result: dict[str, Any], trace_id: str | None
) -> RunOutcome:
    paused = "__interrupt__" in result
    if paused:
        # The persisted checkpoint is the source of truth for a paused run.
        pending = _read_pending(graph, config)
        if pending is None:
            raise PipelineError(
                "checkpoint", "DEPENDENCY_ERROR", "The paused run has no checkpointed interrupt."
            )
        state = pending[1]
    else:
        state = ContractReviewState.model_validate(result)
    return RunOutcome(
        thread_id=state.thread_id,
        run_id=state.run_id,
        run_status="PENDING_REVIEW" if paused else state.run_status,
        final_status=None if paused else state.final_status,
        hitl_reasons=list(state.hitl_reasons),
        review_version=state.review_version,
        failure=state.failure,
        review_error=state.review_error,
        langsmith_trace_id=trace_id,
    )


def _config(thread_id: str, actor_id: str, settings: Settings) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id, "actor_id": actor_id},
        "max_concurrency": settings.max_parallel_audits,
    }


def _new_run_input(state: ContractReviewState) -> dict[str, Any]:
    """Explicitly clear run-scoped fields before invoking a reused thread."""
    values = state.model_dump(mode="json")
    values.update(
        {
            "run_status": "RUNNING",
            "failure": None,
            "policy_failure": None,
            "sanctions_failure": None,
            "specialist_runs": [],
            "specialist_failures": [],
            "node_path": [],
            "dispatched_categories": [],
            "skipped_categories": [],
            "critic_unresolved_rule_ids": [],
            "initial_langsmith_trace_id": None,
            "extracted_clauses": [],
            "detected_contract_type": None,
            "extraction_warnings": [],
            "extraction_coverage_complete": False,
            "playbook_version": None,
            "applicable_rules": [],
            "policy_violations": [],
            "rule_assessments": [],
            "policy_coverage_complete": False,
            "sanctions_result": None,
            "sanctions_snapshot_id": _UNAVAILABLE,
            "redline_proposals": [],
            "critic_approved": None,
            "critic_feedback": None,
            "revision_count": 0,
            "requires_hitl": False,
            "hitl_reasons": [],
            "review_version": 0,
            "review_command": None,
            "reviewer_role": None,
            "review_error": None,
            "reviewer_action_history": [],
            "final_status": None,
            "final_packet": None,
        }
    )
    return values


def _open_graph(
    settings: Settings, graph_factory: GraphFactory, checkpointer_factory: CheckpointerFactory
) -> ReviewGraph:
    try:
        return graph_factory(checkpointer_factory(settings))
    except Exception as exc:
        raise PipelineError(
            "checkpoint", dependency_error_code(exc), "The checkpoint store is unavailable."
        ) from exc


def run_contract(
    input_path: Path,
    *,
    thread_id: str,
    actor_id: str,
    settings: Settings,
    graph_factory: GraphFactory = build_graph,
    checkpointer_factory: CheckpointerFactory = make_checkpointer,
    context_factory: ContextFactory = build_review_context,
    sanctions_list_version_override: str | None = None,
) -> RunOutcome:
    run_id = str(uuid4())
    try:
        loaded = load_contract_input(input_path, settings)
    except PipelineError as exc:
        return _failed_outcome(
            thread_id, run_id, _failure(run_id, exc.stage, exc.error_code, exc.safe_message)
        )
    contract = loaded.contract
    state = ContractReviewState(
        actor_id=actor_id,
        thread_id=thread_id,
        run_id=run_id,
        contract_id=contract.contract_id,
        contract_type=contract.contract_type,
        counterparty_name=contract.counterparty_name,
        deal_value_usd=contract.deal_value_usd,
        jurisdiction=contract.jurisdiction,
        contract_char_count=loaded.char_count,
        input_sha256=loaded.input_sha256,
    )
    config = _config(thread_id, actor_id, settings)
    try:
        graph = graph_factory(checkpointer_factory(settings))
        busy = _read_pending(graph, config) is not None
    except Exception as exc:
        return _failed_outcome(thread_id, run_id, _checkpoint_failure(run_id, exc))
    if busy:
        raise PipelineError(
            "review",
            "THREAD_HAS_PENDING_REVIEW",
            "This thread already has a review waiting for a decision.",
        )
    try:
        ctx = context_factory(settings)
    except PipelineError as exc:
        failure = _failure(run_id, exc.stage, exc.error_code, exc.safe_message)
        return _failed_outcome(thread_id, run_id, failure)
    except Exception:
        failure = _failure(
            run_id,
            "runner",
            "UNEXPECTED_ERROR",
            "Unexpected error while preparing the review run.",
        )
        return _failed_outcome(thread_id, run_id, failure)
    try:
        result, trace_id = _invoke_traced(
            graph,
            _new_run_input(state),
            config=config,
            ctx=ctx,
            settings=settings,
            contract_id=contract.contract_id,
            run_id=run_id,
            thread_id=thread_id,
            sanctions_snapshot_id=(
                sanctions_list_version_override
                if sanctions_list_version_override is not None
                else sanctions_list_version(settings)
            ),
        )
        return _outcome_from(graph, config, result, trace_id)
    except Exception as exc:
        return _failed_outcome(thread_id, run_id, _escaped_failure(run_id, exc))


def _read_pending(
    graph: ReviewGraph, config: RunnableConfig
) -> tuple[HITLRequest, ContractReviewState] | None:
    try:
        snapshot = graph.get_state(config)
    except Exception as exc:
        raise PipelineError(
            "checkpoint", dependency_error_code(exc), "The checkpoint store call failed."
        ) from exc
    for task in snapshot.tasks:
        for interrupt in task.interrupts:
            return (
                HITLRequest.model_validate(interrupt.value),
                ContractReviewState.model_validate(snapshot.values),
            )
    return None


def _pending_state(
    graph: ReviewGraph, config: RunnableConfig
) -> tuple[HITLRequest, ContractReviewState]:
    pending = _read_pending(graph, config)
    if pending is None:
        raise PipelineError(
            "review", "NO_PENDING_REVIEW", "There is no pending review for this thread."
        )
    return pending


def _dump(items: list[Any]) -> list[Any]:
    return [item.model_dump(mode="json") for item in items]


def read_state(
    *,
    thread_id: str,
    actor_id: str,
    settings: Settings,
    graph_factory: GraphFactory = build_graph,
    checkpointer_factory: CheckpointerFactory = make_checkpointer,
) -> ContractReviewState | None:
    graph = _open_graph(settings, graph_factory, checkpointer_factory)
    try:
        snapshot = graph.get_state(_config(thread_id, actor_id, settings))
    except Exception as exc:
        raise PipelineError(
            "checkpoint", dependency_error_code(exc), "The checkpoint store call failed."
        ) from exc
    if not snapshot.values:
        return None
    return ContractReviewState.model_validate(snapshot.values)


def show_review(
    *,
    thread_id: str,
    actor_id: str,
    settings: Settings,
    graph_factory: GraphFactory = build_graph,
    checkpointer_factory: CheckpointerFactory = make_checkpointer,
    context_factory: ContextFactory = build_review_context,
) -> dict[str, Any]:
    del context_factory  # Reading a checkpoint needs no dependencies; kept for signature parity.
    graph = _open_graph(settings, graph_factory, checkpointer_factory)
    request, state = _pending_state(graph, _config(thread_id, actor_id, settings))
    return {
        "request": request.model_dump(mode="json"),
        "extracted_clauses": _dump(state.extracted_clauses),
        "rule_assessments": _dump(state.rule_assessments),
        "sanctions": request.sanctions.model_dump(mode="json"),
        "sanctions_snapshot_id": state.sanctions_snapshot_id,
        "redline_proposals": _dump(state.redline_proposals),
        "hitl_reasons": list(state.hitl_reasons),
        "review_version": state.review_version,
        "review_error": state.review_error,
    }


def resume_review(
    *,
    thread_id: str,
    actor_id: str,
    command: ReviewCommand,
    settings: Settings,
    graph_factory: GraphFactory = build_graph,
    checkpointer_factory: CheckpointerFactory = make_checkpointer,
    context_factory: ContextFactory = build_review_context,
    send_feedback: bool = True,
) -> RunOutcome:
    graph = _open_graph(settings, graph_factory, checkpointer_factory)
    config = _config(thread_id, actor_id, settings)
    request, state = _pending_state(graph, config)
    resume = ReviewResume(
        thread_id=request.thread_id, contract_id=request.contract_id, command=command
    )
    try:
        ctx = context_factory(settings)
    except PipelineError as exc:
        failure = _failure(request.run_id, exc.stage, exc.error_code, exc.safe_message)
        return _failed_outcome(thread_id, request.run_id, failure)
    except Exception:
        failure = _failure(
            request.run_id,
            "runner",
            "UNEXPECTED_ERROR",
            "Unexpected error while preparing the review run.",
        )
        return _failed_outcome(thread_id, request.run_id, failure)
    try:
        result, trace_id = _invoke_traced(
            graph,
            Command(resume=resume.model_dump(mode="json")),
            config=config,
            ctx=ctx,
            settings=settings,
            contract_id=request.contract_id,
            run_id=request.run_id,
            thread_id=request.thread_id,
            sanctions_snapshot_id=state.sanctions_snapshot_id,
        )
        outcome = _outcome_from(graph, config, result, trace_id)
    except Exception as exc:
        return _failed_outcome(thread_id, request.run_id, _escaped_failure(request.run_id, exc))
    if send_feedback and outcome.final_status is not None:
        try:
            terminal_state = read_state(
                thread_id=thread_id,
                actor_id=actor_id,
                settings=settings,
                graph_factory=graph_factory,
                checkpointer_factory=checkpointer_factory,
            )
            if terminal_state is not None:
                send_review_feedback(terminal_state)
        except Exception as exc:
            print(
                f"warning: LangSmith feedback not sent ({type(exc).__name__})",
                file=sys.stderr,
            )
    return outcome
