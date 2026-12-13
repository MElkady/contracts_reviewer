import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import get_args

from contract_reviewer.graph.routing import decide_final_status, is_hard_block
from contract_reviewer.graph.validation import validate_redlines
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ContractReviewState,
    HitlReason,
    HITLRequest,
    PlaybookRule,
    RedlineDiff,
    RedlineProposal,
    ReviewAction,
    ReviewCommand,
    ReviewerRole,
    ReviewResume,
)

_STAGE = "review"
_ALL_ACTIONS: list[ReviewAction] = ["APPROVE", "EDIT", "REJECT"]
_APPROVE_NOTES_REASONS: frozenset[HitlReason] = frozenset(
    {"CRITICAL_VIOLATION", "INCOMPLETE_COVERAGE", "SANCTIONS_NOT_CLEAR", "VALUE_CEILING"}
)
_EDIT_NOTES_REASONS: frozenset[HitlReason] = frozenset(
    {"INCOMPLETE_COVERAGE", "SANCTIONS_NOT_CLEAR"}
)


@dataclass(frozen=True)
class ReviewValidation:
    role: ReviewerRole
    edited_redlines: list[RedlineProposal] | None


class ReviewRejected(Exception):
    def __init__(self, error_code: str, safe_message: str) -> None:
        super().__init__(f"{error_code}: {safe_message}")
        self.error_code = error_code
        self.safe_message = safe_message


def load_reviewer_registry(path: Path) -> dict[str, ReviewerRole]:
    def invalid(message: str) -> PipelineError:
        return PipelineError(_STAGE, "REGISTRY_INVALID", message)

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise invalid("Reviewer registry is missing or not valid JSON.") from None
    roles = set(get_args(ReviewerRole))
    if not isinstance(raw, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and value in roles
        for key, value in raw.items()
    ):
        raise invalid("Reviewer registry must map reviewer ids to known roles.")
    return dict(raw)


def _sanctions_clear(state: ContractReviewState) -> bool:
    return state.sanctions_result is not None and state.sanctions_result.status == "CLEAR"


def build_hitl_request(state: ContractReviewState, now: datetime) -> HITLRequest:
    if state.sanctions_result is None:
        raise PipelineError(_STAGE, "SANCTIONS_UNAVAILABLE", "No sanctions result to review.")
    return HITLRequest(
        thread_id=state.thread_id,
        run_id=state.run_id,
        contract_id=state.contract_id,
        contract_type=state.contract_type,
        counterparty_name=state.counterparty_name,
        deal_value_usd=state.deal_value_usd,
        hitl_reasons=list(state.hitl_reasons),
        sanctions=state.sanctions_result,
        violations=list(state.policy_violations),
        redline_proposals=list(state.redline_proposals),
        critic_feedback=state.critic_feedback,
        allowed_actions=list(_ALL_ACTIONS),
        review_queue="LEGAL" if _sanctions_clear(state) else "COMPLIANCE",
        review_version=state.review_version,
        created_at_utc=now,
    )


def _notes_required(state: ContractReviewState, command: ReviewCommand) -> bool:
    reasons = set(state.hitl_reasons)
    if "SANCTIONS_NOT_CLEAR" in reasons:
        return True
    if command.action == "APPROVE":
        return bool(reasons & _APPROVE_NOTES_REASONS)
    if command.action == "EDIT":
        return bool(reasons & _EDIT_NOTES_REASONS)
    return False


def _violated_catalog(state: ContractReviewState) -> dict[tuple[str, str], PlaybookRule]:
    rules = {(rule.rule_id, rule.rule_version): rule for rule in state.applicable_rules}
    catalog: dict[tuple[str, str], PlaybookRule] = {}
    for violation in state.policy_violations:
        key = (violation.rule_id, violation.rule_version)
        if key in rules:
            catalog[key] = rules[key]
    return catalog


def _validate_edit(
    state: ContractReviewState,
    edits: list[RedlineProposal],
    canonical_text: Callable[[], str],
) -> list[RedlineProposal]:
    if not edits:
        raise ReviewRejected("INVALID_EDIT", "An edit must contain at least one redline.")
    try:
        text = canonical_text()
        return validate_redlines(edits, _violated_catalog(state), text)
    except PipelineError as exc:
        raise ReviewRejected("INVALID_EDIT", f"{exc.error_code}: {exc.safe_message}") from None


def validate_review(
    resume: ReviewResume,
    *,
    state: ContractReviewState,
    thread_id: str,
    registry: Mapping[str, ReviewerRole],
    canonical_text: Callable[[], str],
) -> ReviewValidation:
    command = resume.command
    if resume.thread_id != thread_id or resume.contract_id != state.contract_id:
        raise ReviewRejected(
            "REVIEW_TARGET_MISMATCH", "Resume targets a different thread or contract."
        )
    role = registry.get(command.reviewer_id)
    if role is None:
        raise ReviewRejected("REVIEWER_UNKNOWN", "Reviewer is not in the registry.")
    if role == "REVIEWER_ADMIN":
        raise ReviewRejected("REVIEWER_NOT_AUTHORIZED", "Reviewer role may not decide reviews.")
    if command.expected_review_version != state.review_version:
        raise ReviewRejected("REVIEW_CONFLICT", "Review version is stale.")
    if is_hard_block(state) and command.action != "REJECT":
        raise ReviewRejected("HARD_BLOCK_ACTIVE", "A hard block allows only REJECT.")
    if not _sanctions_clear(state) and role != "COMPLIANCE_OFFICER":
        raise ReviewRejected(
            "SANCTIONS_REQUIRES_COMPLIANCE",
            "Sanctions are not clear; a compliance officer must decide.",
        )
    if _notes_required(state, command) and not (command.notes or "").strip():
        raise ReviewRejected("NOTES_REQUIRED", "Reviewer notes are required for this decision.")
    if (
        command.action == "APPROVE"
        and command.approval_target == "PROPOSED_EDITS"
        and not state.redline_proposals
    ):
        raise ReviewRejected("NO_PROPOSED_EDITS", "There are no proposed edits to approve.")
    edited: list[RedlineProposal] | None = None
    if command.action == "EDIT":
        edited = _validate_edit(state, command.edited_redlines or [], canonical_text)
    return ReviewValidation(role=role, edited_redlines=edited)


def _command_redlines(
    state: ContractReviewState,
    command: ReviewCommand,
    edited_redlines: list[RedlineProposal] | None = None,
) -> list[RedlineProposal]:
    if command.action == "EDIT":
        chosen = edited_redlines if edited_redlines is not None else command.edited_redlines
        return list(chosen or [])
    if command.action == "APPROVE" and command.approval_target == "PROPOSED_EDITS":
        return list(state.redline_proposals)
    return []


def _to_diff(redline: RedlineProposal) -> RedlineDiff:
    return RedlineDiff(
        rule_id=redline.rule_id,
        change_type=redline.change_type,
        section_ref=redline.section_ref,
        original_text=redline.original_text,
        original_span=redline.original_span,
        final_text=redline.proposed_text,
        justification=redline.justification,
    )


def _final_status_or_none(state: ContractReviewState) -> str | None:
    if state.final_status is not None:
        return state.final_status
    try:
        return decide_final_status(state)
    except PipelineError:
        return None


def final_redline_diff(
    state: ContractReviewState, edited_redlines: list[RedlineProposal] | None = None
) -> list[RedlineDiff]:
    command = state.review_command
    if command is None:
        if _final_status_or_none(state) == "NEGOTIATION_READY":
            return [_to_diff(r) for r in state.redline_proposals]
        return []
    return [_to_diff(r) for r in _command_redlines(state, command, edited_redlines)]
