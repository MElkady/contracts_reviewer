from collections.abc import Callable
from functools import wraps
from typing import Any, Protocol

from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, interrupt
from pydantic import ValidationError

from contract_reviewer.agents.specialist import STAGE as SPECIALIST_STAGE
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.hitl import (
    ReviewRejected,
    build_hitl_request,
    validate_review,
)
from contract_reviewer.graph.packet import build_final_packet, current_trace_id
from contract_reviewer.graph.prompt_inputs import (
    critic_input,
    drafter_input,
    extractor_input,
    specialist_input,
)
from contract_reviewer.graph.retry import run_with_retry
from contract_reviewer.graph.routing import (
    compute_hitl_reasons,
    decide_final_status,
    extraction_coverage_complete,
    hard_block_reasons,
    is_hard_block,
    route_after_critic,
    run_status_for,
)
from contract_reviewer.graph.validation import (
    check_violation_assessment_consistency,
    validate_assessments,
    validate_critic_review,
    validate_extraction,
    validate_redline_draft,
    validate_violations,
)
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    CLAUSE_CATEGORIES,
    ClauseExtractionOutput,
    ContractReviewState,
    CriticReview,
    ModelRetry,
    RedlineProposal,
    ReviewerAction,
    ReviewResume,
    RuleAssessment,
    RunFailure,
    SpecialistRun,
    SpecialistTask,
)
from contract_reviewer.services.llm import load_prompt, load_specialist_prompt

type Update = dict[str, Any]


class Node(Protocol):
    __name__: str

    def __call__(self, state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update: ...


def _guarded(stage: str, failure_key: str = "failure") -> Callable[[Node], Node]:
    """Turn any node exception into a RunFailure written under `failure_key`."""

    def decorate(node: Node) -> Node:
        @wraps(node)
        def run(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
            try:
                return node(state, runtime)
            except GraphBubbleUp:
                raise
            except PipelineError as exc:
                failure = RunFailure(
                    run_id=state.run_id,
                    stage=exc.stage,
                    error_code=exc.error_code,
                    safe_message=exc.safe_message,
                    failed_at_utc=runtime.context.now(),
                )
            except Exception:
                failure = RunFailure(
                    run_id=state.run_id,
                    stage=stage,
                    error_code="UNEXPECTED_ERROR",
                    safe_message=f"Unexpected error in {node.__name__}.",
                    failed_at_utc=runtime.context.now(),
                )
            return {failure_key: failure}

        return run

    return decorate


@_guarded("extraction")
def clause_extractor(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    text = ctx.text_store.load(state.contract_id, state.input_sha256)
    retries: list[ModelRetry] = []

    def attempt() -> ClauseExtractionOutput:
        output = ctx.extractor.invoke(
            system=load_prompt("extractor").text,
            user=extractor_input(text, state.contract_type),
        )
        # Only a retry gate (a cheap string-resolution pass, so it runs twice per run).
        # extraction_validator re-runs it and stores the validated result. Failures keep the
        # validator's own stage (e.g. citation_validation), whichever node raises them.
        validate_extraction(output, text)
        return output

    output = run_with_retry(attempt, stage="extractor", retries=retries)
    # Unvalidated: extraction_validator resolves spans and recomputes coverage.
    return {
        "initial_langsmith_trace_id": current_trace_id(),
        "model_retries": Overwrite(retries),
        "extracted_clauses": output.clauses,
        "detected_contract_type": output.detected_contract_type,
        "extraction_warnings": output.warnings,
        "extraction_coverage_complete": output.coverage_complete,
    }


@_guarded("extraction_validation")
def extraction_validator(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    text = ctx.text_store.load(state.contract_id, state.input_sha256)
    if state.detected_contract_type is None:
        raise PipelineError(
            "extraction_validation", "MISSING_EXTRACTION", "No extraction output to validate."
        )
    raw = ClauseExtractionOutput(
        clauses=state.extracted_clauses,
        detected_contract_type=state.detected_contract_type,
        coverage_complete=state.extraction_coverage_complete,
        warnings=state.extraction_warnings,
    )
    validated = validate_extraction(raw, text)
    return {
        "extracted_clauses": validated.clauses,
        "detected_contract_type": validated.detected_contract_type,
        "extraction_warnings": validated.warnings,
        "extraction_coverage_complete": extraction_coverage_complete(
            validated, state.contract_type
        ),
    }


@_guarded("policy_audit", failure_key="policy_failure")
def audit_dispatcher(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    playbook_version = ctx.read_playbook_version()
    rules = ctx.load_rules(state.contract_type, state.jurisdiction)
    with_rules = {rule.clause_type for rule in rules}
    return {
        "playbook_version": playbook_version,
        "applicable_rules": rules,
        "dispatched_categories": [c for c in CLAUSE_CATEGORIES if c in with_rules],
        "skipped_categories": [c for c in CLAUSE_CATEGORIES if c not in with_rules],
        "specialist_runs": Overwrite([]),
        "specialist_failures": Overwrite([]),
    }


def _validated_run(task: SpecialistTask, ctx: ReviewContext) -> SpecialistRun:
    output, tool_calls = ctx.specialist(
        task,
        system=load_specialist_prompt(task.category).text,
        user=specialist_input(task),
    )
    if output.category != task.category:
        raise PipelineError(
            SPECIALIST_STAGE,
            "CATEGORY_MISMATCH",
            f"Specialist for {task.category} answered for another category.",
        )
    text = ctx.text_store.load(task.contract_id, task.input_sha256)
    catalog = {(rule.rule_id, rule.rule_version): rule for rule in task.rules}
    violations = validate_violations(output.violations, catalog, text)
    assessments = validate_assessments(output.rule_assessments, task.rules, task.clauses)
    check_violation_assessment_consistency(violations, assessments)
    return SpecialistRun(
        category=task.category,
        violations=violations,
        rule_assessments=assessments,
        tool_calls=tool_calls,
    )


# Takes a SpecialistTask, not the state, so it cannot use _guarded; it writes reducer keys only.
def specialist_auditor(task: SpecialistTask, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    path = [f"specialist_auditor:{task.category}"]
    retries: list[ModelRetry] = []
    try:
        run = run_with_retry(
            lambda: _validated_run(task, ctx),
            stage=f"specialist:{task.category}",
            retries=retries,
        )
    except GraphBubbleUp:
        raise
    except PipelineError as exc:
        error_code, safe_message = exc.error_code, exc.safe_message
    except Exception:
        error_code, safe_message = "UNEXPECTED_ERROR", "Unexpected error in specialist_auditor."
    else:
        return {"specialist_runs": [run], "model_retries": retries, "node_path": path}
    failure = RunFailure(
        run_id=task.run_id,
        stage=SPECIALIST_STAGE,
        error_code=error_code,
        safe_message=safe_message,
        failed_at_utc=ctx.now(),
    )
    return {"specialist_failures": [failure], "model_retries": retries, "node_path": path}


def _merge_mismatch(detail: str) -> PipelineError:
    return PipelineError(
        SPECIALIST_STAGE,
        "VIOLATION_ASSESSMENT_MISMATCH",
        f"Specialist assessments do not cover the applicable rules: {detail}.",
    )


@_guarded("policy_audit", failure_key="policy_failure")
def audit_merge(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    """Deterministic merge of the specialist runs into the Phase 1 audit fields."""
    if state.policy_failure is not None:
        return {}
    if state.specialist_failures:
        return {"policy_failure": state.specialist_failures[0]}
    expected = [(rule.rule_id, rule.rule_version) for rule in state.applicable_rules]
    by_key: dict[tuple[str, str], RuleAssessment] = {}
    for run in state.specialist_runs:
        for assessment in run.rule_assessments:
            key = (assessment.rule_id, assessment.rule_version)
            if key in by_key:
                raise _merge_mismatch("duplicate assessment")
            by_key[key] = assessment
    if set(by_key) != set(expected):
        raise _merge_mismatch("missing or unexpected assessment")
    order = {key: index for index, key in enumerate(expected)}
    violations = sorted(
        (v for run in state.specialist_runs for v in run.violations),
        key=lambda v: order[(v.rule_id, v.rule_version)],
    )
    assessments = [by_key[key] for key in expected]
    return {
        "policy_violations": violations,
        "rule_assessments": assessments,
        "policy_coverage_complete": all(a.disposition != "UNCERTAIN" for a in assessments),
    }


@_guarded("sanctions_screening", failure_key="sanctions_failure")
def sanctions_screener(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    result = runtime.context.screen(state.counterparty_name, state.jurisdiction)
    return {
        "sanctions_result": result,
        "sanctions_snapshot_id": result.list_version,
    }


def audit_join(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    """Barrier for the parallel audit branches; a hard block outranks a branch failure."""
    if is_hard_block(state) or state.failure is not None:
        return {}
    branch_failure = state.policy_failure or state.sanctions_failure
    return {"failure": branch_failure} if branch_failure is not None else {}


@_guarded("redline_drafting")
def redline_drafter(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    text = ctx.text_store.load(state.contract_id, state.input_sha256)
    retries: list[ModelRetry] = []

    def attempt() -> list[RedlineProposal]:
        draft = ctx.drafter.invoke(
            system=load_prompt("drafter").text,
            user=drafter_input(
                state.policy_violations,
                state.applicable_rules,
                state.redline_proposals,
                state.critic_feedback,
            ),
        )
        return validate_redline_draft(draft, state.policy_violations, state.applicable_rules, text)

    redlines = run_with_retry(attempt, stage="drafter", retries=retries)
    # The first draft is not a revision (§6).
    revisions = state.revision_count + (1 if state.redline_proposals else 0)
    return {"redline_proposals": redlines, "revision_count": revisions, "model_retries": retries}


@_guarded("legal_critic")
def _review_redlines(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    retries: list[ModelRetry] = []

    def attempt() -> tuple[CriticReview, bool]:
        review = runtime.context.critic.invoke(
            system=load_prompt("critic").text,
            user=critic_input(
                state.policy_violations, state.applicable_rules, state.redline_proposals
            ),
        )
        return review, validate_critic_review(review, state.policy_violations)

    review, approved = run_with_retry(attempt, stage="critic", retries=retries)
    return {
        "critic_approved": approved,
        "critic_feedback": review.feedback,
        "critic_unresolved_rule_ids": review.unresolved_rule_ids,
        "model_retries": retries,
    }


def legal_critic(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Command[str]:
    # A Command is needed: conditional-edge functions only see the state, not the settings.
    update = _review_redlines(state, runtime)
    updated = state.model_copy(update=update)
    goto = route_after_critic(updated, runtime.context.settings.max_redline_revisions)
    return Command[str](update=update, goto=goto)


def risk_gate(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    reasons = compute_hitl_reasons(state, runtime.context.settings)
    return {"requires_hitl": bool(reasons), "hitl_reasons": reasons}


def _pending(error: str) -> Command[str]:
    """Reject the resume without touching any other state; the review stays pending."""
    return Command[str](
        update={"review_error": error, "review_command": None}, goto="human_review_gate"
    )


def _thread_id() -> str:
    try:
        return str(get_config()["configurable"]["thread_id"])
    except (KeyError, RuntimeError):
        raise PipelineError(
            "review", "THREAD_ID_MISSING", "Review thread id is missing from the run config."
        ) from None


# Not guarded: it must raise GraphInterrupt, and a rejected resume must leave the run pending.
def human_review_gate(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Command[str]:
    ctx = runtime.context
    request = build_hitl_request(state, ctx.now())
    raw = interrupt(request.model_dump(mode="json"))
    try:
        resume = ReviewResume.model_validate(raw)
    except ValidationError:
        return _pending("INVALID_COMMAND: Review command is malformed.")
    try:
        validation = validate_review(
            resume,
            state=state,
            thread_id=_thread_id(),
            registry=ctx.reviewers,
            canonical_text=lambda: ctx.text_store.load(state.contract_id, state.input_sha256),
        )
    except ReviewRejected as exc:
        return _pending(str(exc))
    # Unconditional: only validated redlines may reach state; non-EDIT actions carry none.
    command = resume.command.model_copy(update={"edited_redlines": validation.edited_redlines})
    return Command[str](
        update={
            "review_command": command,
            "reviewer_role": validation.role,
            "review_error": None,
        },
        goto="feedback_recorder",
    )


def feedback_recorder(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Command[str]:
    ctx = runtime.context
    command, role = state.review_command, state.reviewer_role
    if command is None or role is None:
        return _pending("NO_REVIEW_COMMAND: No validated review command to record.")
    now = ctx.now()
    action = ReviewerAction(
        action=command.action,
        reviewer_id=command.reviewer_id,
        reviewer_role=role,
        timestamp_utc=now,
        notes=(command.notes or "").strip() or None,
    )
    return Command[str](
        update={
            "reviewer_action_history": [*state.reviewer_action_history, action],
            "review_version": state.review_version + 1,
        },
        goto="packet_assembler",
    )


@_guarded("packet_assembly")
def packet_assembler(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    ctx = runtime.context
    # Recompute the gate: a state that never ran it looks the same as a cleared one.
    if is_hard_block(state):
        reasons = hard_block_reasons(state)
        requires_hitl = False
    else:
        reasons = compute_hitl_reasons(state, ctx.settings)
        requires_hitl = bool(reasons)
    effective = state.model_copy(update={"hitl_reasons": reasons, "requires_hitl": requires_hitl})
    final_status = decide_final_status(effective)
    packet = build_final_packet(
        effective,
        final_status=final_status,
        langsmith_trace_id=current_trace_id(),
        model_ids=ctx.model_ids,
        prompt_versions=ctx.prompt_versions,
        now=ctx.now(),
    )
    ctx.save_packet(packet)
    return {
        "hitl_reasons": reasons,
        "requires_hitl": requires_hitl,
        "final_status": final_status,
        "final_packet": packet,
        "run_status": run_status_for(final_status),
    }


@_guarded("failed")
def failed(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Update:
    update: Update = {"run_status": "FAILED"}
    if state.failure is None:
        update["failure"] = (
            state.policy_failure
            or state.sanctions_failure
            or RunFailure(
                run_id=state.run_id,
                stage="graph",
                error_code="UNKNOWN_FAILURE",
                safe_message="The run failed without a recorded cause.",
                failed_at_utc=runtime.context.now(),
            )
        )
    return update
