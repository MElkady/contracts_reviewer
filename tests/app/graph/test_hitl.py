from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.hitl import (
    ReviewRejected,
    validate_review,
)
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.schemas import (
    ContractReviewState,
    CriticReview,
    HITLRequest,
    PlaybookRule,
    PolicyViolation,
    RedlineDraftOutput,
    RedlineProposal,
    ReviewCommand,
    ReviewerRole,
    ReviewResume,
    SanctionsResult,
)
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CONTRACT_ID,
    SENTINEL,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    fake_rules,
    initial_state,
    make_context,
    sanctions_result,
    saved_packets,
    stored_blobs,
    violation_for,
)

NOW = datetime(2026, 12, 10, tzinfo=UTC)
TEXT = "The vendor liability is unlimited for all claims. Fees are due in 30 days."
QUOTE = "The vendor liability is unlimited for all claims."
REGISTRY: dict[str, ReviewerRole] = {
    "counsel@company.com": "LEGAL_COUNSEL",
    "compliance@company.com": "COMPLIANCE_OFFICER",
    "admin@company.com": "REVIEWER_ADMIN",
}


def _rule(rule_id: str = "LOL-001") -> PlaybookRule:
    return PlaybookRule(
        rule_id=rule_id,
        rule_version="1",
        clause_type="limitation_of_liability",
        applies_to_contract_types=["MSA"],
        jurisdiction=["GLOBAL"],
        severity="CRITICAL",
        policy_standard="Cap liability.",
        unacceptable_triggers=["unlimited"],
        fallback_redline_template="Liability is capped.",
        negotiation_guidance="Push for a cap.",
    )


def _sanctions(status: str = "CLEAR") -> SanctionsResult:
    return SanctionsResult.model_validate(
        {
            "counterparty_name": "Acme GmbH",
            "status": status,
            "list_version": "v1",
            "list_updated_at_utc": NOW,
            "screened_at_utc": NOW,
            "match_basis": "none",
            "details": "none",
        }
    )


def _violation(rule_id: str = "LOL-001", **kw: Any) -> PolicyViolation:
    data: dict[str, Any] = {
        "rule_id": rule_id,
        "rule_version": "1",
        "clause_type": "limitation_of_liability",
        "section_ref": "9.1",
        "severity": "CRITICAL",
        "verbatim_quote": QUOTE,
        "rationale": "Unlimited liability.",
    }
    return PolicyViolation.model_validate(data | kw)


def _redline(rule_id: str = "LOL-001", proposed: str = "Liability is capped at 12 months.") -> Any:
    return RedlineProposal(
        rule_id=rule_id,
        clause_type="limitation_of_liability",
        section_ref="9.1",
        original_text=QUOTE,
        proposed_text=proposed,
        justification="Policy.",
    )


def _state(**kw: Any) -> ContractReviewState:
    data: dict[str, Any] = {
        "actor_id": "user",
        "thread_id": "thread-1",
        "run_id": "run-1",
        "contract_id": "CONTRACT-A1",
        "contract_type": "MSA",
        "counterparty_name": "Acme GmbH",
        "deal_value_usd": Decimal("100000"),
        "jurisdiction": "DE",
        "contract_char_count": len(TEXT),
        "input_sha256": "a" * 64,
        "sanctions_result": _sanctions(),
        "applicable_rules": [_rule()],
        "policy_violations": [_violation()],
        "redline_proposals": [_redline()],
        "extraction_coverage_complete": True,
        "policy_coverage_complete": True,
        "hitl_reasons": ["DEAL_VALUE_THRESHOLD"],
        "requires_hitl": True,
        "review_version": 2,
    }
    return ContractReviewState.model_validate(data | kw)


def _cmd(action: str = "REJECT", **kw: Any) -> ReviewCommand:
    data: dict[str, Any] = {
        "action": action,
        "reviewer_id": "counsel@company.com",
        "expected_review_version": 2,
    }
    if action == "APPROVE":
        data["approval_target"] = "CURRENT_TEXT"
    if action == "EDIT":
        data["edited_redlines"] = [_redline()]
    return ReviewCommand.model_validate(data | kw)


def _resume(
    action: str = "REJECT",
    *,
    thread: str = "thread-1",
    contract: str = "CONTRACT-A1",
    version: int = 2,
    reviewer: str = "counsel@company.com",
    **kw: Any,
) -> ReviewResume:
    cmd = _cmd(action, reviewer_id=reviewer, expected_review_version=version, **kw)
    return ReviewResume(thread_id=thread, contract_id=contract, command=cmd)


def _check(resume: ReviewResume, state: ContractReviewState | None = None, canonical_text=None):
    return validate_review(
        resume,
        state=state or _state(),
        thread_id="thread-1",
        registry=REGISTRY,
        canonical_text=canonical_text or (lambda: TEXT),
    )


def _rejects(resume: ReviewResume, code: str, state: ContractReviewState | None = None, **kw: Any):
    with pytest.raises(ReviewRejected) as info:
        _check(resume, state, **kw)
    assert info.value.error_code == code
    assert str(info.value).startswith(f"{code}: ")
    return info.value


def test_admin_cannot_decide():
    _rejects(_resume("APPROVE", reviewer="admin@company.com"), "REVIEWER_NOT_AUTHORIZED")


def test_unknown_reviewer():
    _rejects(_resume("REJECT", reviewer="eve@example.com"), "REVIEWER_UNKNOWN")


def test_stale_version_is_conflict():
    _rejects(_resume("REJECT", version=1), "REVIEW_CONFLICT")


def test_thread_or_contract_mismatch():
    _rejects(_resume("REJECT", thread="thread-2"), "REVIEW_TARGET_MISMATCH")
    _rejects(_resume("REJECT", contract="CONTRACT-B2"), "REVIEW_TARGET_MISMATCH")
    state = _state(contract_id="CONTRACT-Z9")
    _rejects(_resume("REJECT"), "REVIEW_TARGET_MISMATCH", state)


def test_flagged_sanctions_needs_compliance_officer_with_notes():
    state = _state(sanctions_result=_sanctions("FLAGGED"), hitl_reasons=["SANCTIONS_NOT_CLEAR"])
    _rejects(_resume("REJECT", notes="no"), "SANCTIONS_REQUIRES_COMPLIANCE", state)
    officer: dict[str, Any] = {"reviewer": "compliance@company.com"}
    _rejects(_resume("REJECT", **officer), "NOTES_REQUIRED", state)
    _rejects(_resume("REJECT", notes="  ", **officer), "NOTES_REQUIRED", state)
    role = _check(_resume("REJECT", notes="Confirmed false positive.", **officer), state).role
    assert role == "COMPLIANCE_OFFICER"


@pytest.mark.parametrize(
    "reason", ["CRITICAL_VIOLATION", "INCOMPLETE_COVERAGE", "SANCTIONS_NOT_CLEAR", "VALUE_CEILING"]
)
def test_approve_needs_notes(reason):
    status = "FLAGGED" if reason == "SANCTIONS_NOT_CLEAR" else "CLEAR"
    state = _state(hitl_reasons=[reason], sanctions_result=_sanctions(status))
    reviewer = "compliance@company.com" if status == "FLAGGED" else "counsel@company.com"
    _rejects(_resume("APPROVE", reviewer=reviewer), "NOTES_REQUIRED", state)
    assert _check(_resume("APPROVE", reviewer=reviewer, notes="Accepted risk."), state)


def test_edit_alone_does_not_clear_coverage_or_sanctions():
    for reason, status in [("INCOMPLETE_COVERAGE", "CLEAR"), ("SANCTIONS_NOT_CLEAR", "FLAGGED")]:
        state = _state(hitl_reasons=[reason], sanctions_result=_sanctions(status))
        reviewer = "compliance@company.com"
        _rejects(_resume("EDIT", reviewer=reviewer), "NOTES_REQUIRED", state)
        assert _check(_resume("EDIT", reviewer=reviewer, notes="Edited."), state)


def test_invalid_edit_quote_rejected():
    bad = _redline().model_copy(update={"original_text": "not in the contract"})
    err = _rejects(_resume("EDIT", edited_redlines=[bad]), "INVALID_EDIT")
    assert "CITATION_NOT_FOUND" in err.safe_message
    assert "not in the contract" not in str(err)


def test_hard_block_allows_only_reject():
    state = _state(sanctions_result=_sanctions("BLOCKED"))
    reviewer: dict[str, Any] = {"reviewer": "compliance@company.com", "notes": "Blocked."}
    _rejects(_resume("APPROVE", **reviewer), "HARD_BLOCK_ACTIVE", state)
    _rejects(_resume("EDIT", **reviewer), "HARD_BLOCK_ACTIVE", state)
    assert _check(_resume("REJECT", **reviewer), state).role == "COMPLIANCE_OFFICER"

    non_overridable = _state(policy_violations=[_violation(non_overridable=True)])
    _rejects(_resume("APPROVE"), "HARD_BLOCK_ACTIVE", non_overridable)
    assert _check(_resume("REJECT"), non_overridable)


def test_validate_review_returns_validated_edit_redlines():
    result = _check(_resume("EDIT"))
    assert result.role == "LEGAL_COUNSEL"
    assert result.edited_redlines is not None
    start = TEXT.find(QUOTE)
    assert result.edited_redlines[0].original_span is not None
    assert result.edited_redlines[0].original_span.start == start
    assert _check(_resume("REJECT")).edited_redlines is None
    assert _check(_resume("APPROVE")).edited_redlines is None


_ORDER_CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], str]] = [
    # (earlier code, later code, state kwargs, resume kwargs, expected)
    (
        "REVIEW_CONFLICT",
        "HARD_BLOCK_ACTIVE",
        {"sanctions_result": _sanctions("BLOCKED")},
        {"action": "APPROVE", "version": 1, "reviewer": "compliance@company.com"},
        "REVIEW_CONFLICT",
    ),
    (
        "HARD_BLOCK_ACTIVE",
        "SANCTIONS_REQUIRES_COMPLIANCE",
        {"sanctions_result": _sanctions("BLOCKED")},
        {"action": "APPROVE", "reviewer": "counsel@company.com"},
        "HARD_BLOCK_ACTIVE",
    ),
    (
        "SANCTIONS_REQUIRES_COMPLIANCE",
        "NOTES_REQUIRED",
        {"sanctions_result": _sanctions("FLAGGED"), "hitl_reasons": ["SANCTIONS_NOT_CLEAR"]},
        {"action": "REJECT", "reviewer": "counsel@company.com"},
        "SANCTIONS_REQUIRES_COMPLIANCE",
    ),
    (
        "NOTES_REQUIRED",
        "NO_PROPOSED_EDITS",
        {"hitl_reasons": ["CRITICAL_VIOLATION"], "redline_proposals": []},
        {"action": "APPROVE", "approval_target": "PROPOSED_EDITS"},
        "NOTES_REQUIRED",
    ),
    (
        "NOTES_REQUIRED",
        "INVALID_EDIT",
        {"hitl_reasons": ["INCOMPLETE_COVERAGE"]},
        {"action": "EDIT", "edited_redlines": []},
        "NOTES_REQUIRED",
    ),
]


# --- Graph: interrupt, resume and feedback --------------------------------------------------

_G_THREAD = "thread-1"
_G_CONFIG: Any = {"configurable": {"thread_id": _G_THREAD, "actor_id": "tester"}}
_G_TRM_RULE = next(r for r in fake_rules("MSA", "EU") if r.rule_id == "RULE-TRM-004")
_G_QUOTE = CLAUSE_QUOTES["termination_and_renewal"]
_G_COUNSEL = "counsel@company.com"
_G_COMPLIANCE = "compliance@company.com"


def _g_redline(
    proposed: str = "This agreement renews annually unless a party gives 90 days notice.",
) -> RedlineProposal:
    return RedlineProposal(
        rule_id=_G_TRM_RULE.rule_id,
        clause_type=_G_TRM_RULE.clause_type,
        section_ref="Section 4",
        original_text=_G_QUOTE,
        proposed_text=proposed,
        justification="Policy requires longer non-renewal notice.",
    )


def _g_context(tmp_path: Path, **overrides: Any) -> ReviewContext:
    """A medium violation on a 60k deal: drafted, critic-approved, still routed to review."""
    values: dict[str, Any] = {
        "specialist": ScriptedSpecialist.from_audits(audit_with([violation_for(_G_TRM_RULE)])),
        "drafter": ScriptedCaller(RedlineDraftOutput(redlines=[_g_redline()])),
        "critic": ScriptedCaller(CriticReview(approved=True, feedback="Resolves it.")),
    }
    return make_context(tmp_path, **(values | overrides))


def _g_start(ctx: ReviewContext, saver: InMemorySaver, **state_kw: Any) -> dict[str, Any]:
    state = initial_state(**({"deal_value_usd": Decimal("60000")} | state_kw))
    return build_graph(saver).invoke(state, config=_G_CONFIG, context=ctx)


def _g_resume(
    ctx: ReviewContext,
    saver: InMemorySaver,
    action: str = "REJECT",
    *,
    version: int = 0,
    reviewer: str = _G_COUNSEL,
    thread: str = _G_THREAD,
    **kw: Any,
) -> dict[str, Any]:
    """Resume in a freshly built graph, standing in for a new process."""
    command = ReviewCommand.model_validate(
        {"action": action, "reviewer_id": reviewer, "expected_review_version": version} | kw
    )
    resume = ReviewResume(thread_id=thread, contract_id=CONTRACT_ID, command=command)
    return build_graph(saver).invoke(
        Command(resume=resume.model_dump(mode="json")), config=_G_CONFIG, context=ctx
    )


def _g_values(saver: InMemorySaver) -> ContractReviewState:
    snapshot = build_graph(saver).get_state(_G_CONFIG)
    return ContractReviewState.model_validate(snapshot.values)


def _g_request(result: dict[str, Any]) -> HITLRequest:
    (interrupt,) = result["__interrupt__"]
    return HITLRequest.model_validate(interrupt.value)


def _g_saver() -> InMemorySaver:
    return InMemorySaver(serde=checkpoint_serde())


def _g_assert_pending(result: dict[str, Any], saver: InMemorySaver, code: str) -> None:
    assert _g_request(result).review_version == 0
    state = _g_values(saver)
    assert state.review_error is not None
    assert state.review_error.startswith(code)
    assert state.review_command is None
    assert state.review_version == 0
    assert state.final_packet is None
    assert state.run_status == "RUNNING"
    assert state.reviewer_action_history == []


def test_interrupt_then_edit_resume_in_new_graph_instance(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()

    paused = _g_start(ctx, saver)

    request = _g_request(paused)
    assert request.review_version == 0
    assert request.review_queue == "LEGAL"
    assert request.hitl_reasons == ["DEAL_VALUE_THRESHOLD"]
    assert _g_values(saver).run_status == "RUNNING"
    assert saved_packets(ctx) == []

    edited = _g_redline("This agreement renews annually unless a party gives 120 days notice.")
    submitted = edited.model_copy(update={"clause_type": "indemnification"})
    done = _g_resume(ctx, saver, "EDIT", edited_redlines=[submitted], notes="Longer notice.")

    assert "__interrupt__" not in done
    final = ContractReviewState.model_validate(done)
    assert final.final_status == "NEGOTIATION_READY"
    assert final.run_status == "COMPLETED"
    assert final.review_version == 1
    assert final.review_error is None
    assert final.final_packet is not None
    diff = final.final_packet.clause_redline_diff
    assert [(d.rule_id, d.original_text, d.final_text) for d in diff] == [
        (edited.rule_id, edited.original_text, edited.proposed_text)
    ]
    assert diff[0].original_span is not None
    command = _g_values(saver).review_command
    assert command is not None
    (stored,) = command.edited_redlines or []
    assert stored.original_span is not None
    assert stored.original_span == diff[0].original_span
    assert stored.clause_type == "termination_and_renewal"
    assert stored.proposed_text == edited.proposed_text
    assert saved_packets(ctx)[0] == final.final_packet


def test_unauthorized_resume_stays_pending(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()
    _g_start(ctx, saver)

    again = _g_resume(ctx, saver, "REJECT", reviewer="admin@company.com")

    _g_assert_pending(again, saver, "REVIEWER_NOT_AUTHORIZED")
    assert saved_packets(ctx) == []


def test_stale_version_stays_pending(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()
    _g_start(ctx, saver)

    again = _g_resume(ctx, saver, "REJECT", version=3)

    _g_assert_pending(again, saver, "REVIEW_CONFLICT")


def test_retry_after_rejected_resume_succeeds(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()
    _g_start(ctx, saver)
    _g_assert_pending(_g_resume(ctx, saver, "REJECT", version=3), saver, "REVIEW_CONFLICT")

    done = ContractReviewState.model_validate(_g_resume(ctx, saver, "REJECT", version=0))

    assert done.final_status == "REJECTED"
    assert done.run_status == "REJECTED"
    assert done.review_version == 1
    assert done.review_error is None
    assert len(saved_packets(ctx)) == 1


def test_value_ceiling_approve_requires_notes(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    saver = _g_saver()
    paused = _g_start(ctx, saver, deal_value_usd=Decimal("250000"))
    assert _g_request(paused).hitl_reasons == ["VALUE_CEILING"]

    again = _g_resume(ctx, saver, "APPROVE", approval_target="CURRENT_TEXT")

    _g_assert_pending(again, saver, "NOTES_REQUIRED")
    done = ContractReviewState.model_validate(
        _g_resume(ctx, saver, "APPROVE", approval_target="CURRENT_TEXT", notes="Board approved.")
    )
    assert done.final_status == "HITL_APPROVED"
    assert done.final_packet is not None
    assert done.final_packet.clause_redline_diff == []


def test_flagged_sanctions_compliance_reject(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path, screen=lambda name, jurisdiction: sanctions_result("FLAGGED", name)
    )
    saver = _g_saver()
    paused = _g_start(ctx, saver)
    assert _g_request(paused).review_queue == "COMPLIANCE"

    again = _g_resume(ctx, saver, "REJECT", reviewer=_G_COUNSEL, notes="Reject.")

    _g_assert_pending(again, saver, "SANCTIONS_REQUIRES_COMPLIANCE")
    done = ContractReviewState.model_validate(
        _g_resume(ctx, saver, "REJECT", reviewer=_G_COMPLIANCE, notes="True match.")
    )
    assert done.final_status == "REJECTED"
    assert done.run_status == "REJECTED"
    assert done.reviewer_role == "COMPLIANCE_OFFICER"


def test_checkpoint_holds_hash_and_quotes_not_text(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()

    _g_start(ctx, saver)

    state = _g_values(saver)
    joined = b"\n".join(stored_blobs(saver))
    assert state.input_sha256.encode() in joined
    assert _G_QUOTE.encode() in joined
    assert SENTINEL.encode() not in joined


def test_non_edit_resume_with_redlines_is_rejected_and_never_persisted(tmp_path: Path) -> None:
    ctx = _g_context(tmp_path)
    saver = _g_saver()
    _g_start(ctx, saver)
    smuggled = _g_redline().model_copy(update={"original_text": "Smuggled-Quartz-9913"})
    raw = {
        "thread_id": _G_THREAD,
        "contract_id": CONTRACT_ID,
        "command": {
            "action": "APPROVE",
            "reviewer_id": _G_COUNSEL,
            "expected_review_version": 0,
            "approval_target": "CURRENT_TEXT",
            "edited_redlines": [smuggled.model_dump(mode="json")],
        },
    }

    again = build_graph(saver).invoke(Command(resume=raw), config=_G_CONFIG, context=ctx)

    _g_assert_pending(again, saver, "INVALID_COMMAND")
    assert "Smuggled-Quartz-9913" not in _g_values(saver).model_dump_json()
