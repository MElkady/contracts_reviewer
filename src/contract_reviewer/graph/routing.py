from typing import Literal

from langgraph.types import Send

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    HITL_REASONS,
    ClauseExtractionOutput,
    ContractReviewState,
    ContractType,
    FinalStatus,
    HitlReason,
    RunStatus,
    SpecialistTask,
)


def _non_overridable_present_critical(state: ContractReviewState) -> list[str]:
    rule_ids: list[str] = []
    for violation in state.policy_violations:
        if (
            violation.finding_type == "PRESENT_CLAUSE"
            and violation.severity == "CRITICAL"
            and violation.non_overridable
            and violation.rule_id not in rule_ids
        ):
            rule_ids.append(violation.rule_id)
    return rule_ids


def is_hard_block(state: ContractReviewState) -> bool:
    blocked = state.sanctions_result is not None and state.sanctions_result.status == "BLOCKED"
    return blocked or bool(_non_overridable_present_critical(state))


def hard_block_reasons(state: ContractReviewState) -> list[str]:
    reasons: list[str] = []
    if state.sanctions_result is not None and state.sanctions_result.status == "BLOCKED":
        reasons.append("SANCTIONS_BLOCKED")
    reasons.extend(
        f"NON_OVERRIDABLE:{rule_id}" for rule_id in _non_overridable_present_critical(state)
    )
    return reasons


def extraction_coverage_complete(output: ClauseExtractionOutput, declared: ContractType) -> bool:
    return (
        output.coverage_complete
        and bool(output.clauses)
        and output.detected_contract_type == declared
    )


def _coverage_incomplete(state: ContractReviewState) -> bool:
    missing_non_overridable = any(
        v.finding_type == "MISSING_CLAUSE" and v.non_overridable for v in state.policy_violations
    )
    return (
        not state.extraction_coverage_complete
        or not state.policy_coverage_complete
        or missing_non_overridable
    )


def compute_hitl_reasons(state: ContractReviewState, settings: Settings) -> list[HitlReason]:
    violations = state.policy_violations
    triggered: set[HitlReason] = set()
    if state.sanctions_result is None or state.sanctions_result.status != "CLEAR":
        triggered.add("SANCTIONS_NOT_CLEAR")
    if any(v.severity == "CRITICAL" for v in violations):
        triggered.add("CRITICAL_VIOLATION")
    if _coverage_incomplete(state):
        triggered.add("INCOMPLETE_COVERAGE")
    if violations and state.deal_value_usd >= settings.hitl_deal_value_threshold_usd:
        triggered.add("DEAL_VALUE_THRESHOLD")
    if violations and state.critic_approved is not True:
        triggered.add("CRITIC_NOT_APPROVED")
    if state.deal_value_usd >= settings.auto_approve_max_deal_usd:
        triggered.add("VALUE_CEILING")
    return [reason for reason in HITL_REASONS if reason in triggered]


def route_after_extraction(state: ContractReviewState) -> list[str] | str:
    if state.failure is not None:
        return "failed"
    return ["audit_dispatcher", "sanctions_screener"]


def fan_out_specialists(state: ContractReviewState) -> list[Send] | Literal["audit_merge"]:
    if state.policy_failure is not None or not state.dispatched_categories:
        return "audit_merge"
    return [
        Send(
            "specialist_auditor",
            SpecialistTask(
                category=category,
                rules=[r for r in state.applicable_rules if r.clause_type == category],
                clauses=state.extracted_clauses,
                contract_id=state.contract_id,
                input_sha256=state.input_sha256,
                run_id=state.run_id,
            ),
        )
        for category in state.dispatched_categories
    ]


def route_after_join(
    state: ContractReviewState,
) -> Literal["packet_assembler", "failed", "redline_drafter", "risk_gate"]:
    if is_hard_block(state):
        return "packet_assembler"
    if (
        state.failure is not None
        or state.policy_failure is not None
        or state.sanctions_failure is not None
        or state.sanctions_result is None
    ):
        return "failed"
    if state.policy_violations:
        return "redline_drafter"
    return "risk_gate"


def route_after_drafter(state: ContractReviewState) -> Literal["legal_critic", "failed"]:
    return "failed" if state.failure is not None else "legal_critic"


def route_after_critic(
    state: ContractReviewState, max_revisions: int
) -> Literal["risk_gate", "redline_drafter", "failed"]:
    if state.failure is not None:
        return "failed"
    if state.critic_approved is True:
        return "risk_gate"
    if state.revision_count < max_revisions:
        return "redline_drafter"
    return "risk_gate"


def route_after_risk_gate(
    state: ContractReviewState,
) -> Literal["human_review_gate", "packet_assembler"]:
    if state.requires_hitl or state.hitl_reasons:
        return "human_review_gate"
    return "packet_assembler"


def route_after_packet(state: ContractReviewState) -> Literal["__end__", "failed"]:
    if state.failure is not None or state.final_packet is None:
        return "failed"
    return "__end__"


def _cleared_without_review(state: ContractReviewState) -> bool:
    return (
        not state.requires_hitl
        and not state.hitl_reasons
        and state.sanctions_result is not None
        and state.sanctions_result.status == "CLEAR"
        and state.extraction_coverage_complete
        and state.policy_coverage_complete
    )


def _undecidable() -> PipelineError:
    return PipelineError(
        "finalization",
        "UNDECIDABLE_STATUS",
        "The review state does not map to a final status.",
    )


def decide_final_status(state: ContractReviewState) -> FinalStatus:
    if is_hard_block(state):
        return "REJECTED"
    if state.failure or state.policy_failure or state.sanctions_failure:
        raise _undecidable()
    command = state.review_command
    if command is not None:
        if command.action == "REJECT":
            return "REJECTED"
        if command.action == "EDIT":
            return "NEGOTIATION_READY"
        if command.approval_target == "CURRENT_TEXT":
            return "HITL_APPROVED"
        if command.approval_target == "PROPOSED_EDITS":
            return "NEGOTIATION_READY"
        raise _undecidable()
    if _cleared_without_review(state):
        if not state.policy_violations:
            return "AUTO_APPROVED"
        if state.critic_approved is True:
            return "NEGOTIATION_READY"
    raise _undecidable()


def run_status_for(final: FinalStatus) -> RunStatus:
    return "REJECTED" if final == "REJECTED" else "COMPLETED"
