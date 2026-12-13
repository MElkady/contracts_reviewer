from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from contract_reviewer.graph.packet import (
    build_final_packet,
    render_executive_brief,
)
from contract_reviewer.models.schemas import (
    ContractReviewState,
    PolicyViolation,
    ReviewerAction,
    RunFailure,
    SanctionsResult,
)

NOW = datetime(2026, 12, 10, tzinfo=UTC)
QUOTE = "The vendor liability is unlimited for all claims."
SENTINEL = "ZZZ-SENTINEL sentence that never appears in any quote."


def _sanctions(status: str = "CLEAR", basis: str = "no match") -> SanctionsResult:
    return SanctionsResult.model_validate(
        {
            "counterparty_name": "Acme GmbH",
            "status": status,
            "list_version": "v1",
            "list_updated_at_utc": NOW,
            "screened_at_utc": NOW,
            "match_basis": basis,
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


def _state(**kw: Any) -> ContractReviewState:
    data: dict[str, Any] = {
        "actor_id": "actor",
        "thread_id": "t-1",
        "run_id": "run-1",
        "contract_id": "CONTRACT-1",
        "contract_type": "MSA",
        "counterparty_name": "Acme GmbH",
        "deal_value_usd": Decimal("120000.00"),
        "jurisdiction": "DE",
        "contract_char_count": 1000,
        "input_sha256": "abc123",
        "playbook_version": "pb-7",
        "sanctions_result": _sanctions(),
        "sanctions_snapshot_id": "snap-42",
        "policy_violations": [_violation()],
    }
    return ContractReviewState.model_validate(data | kw)


def _build(state: ContractReviewState, status: str = "HITL_APPROVED", **kw: Any):
    args: dict[str, Any] = {
        "final_status": status,
        "langsmith_trace_id": None,
        "model_ids": {"extractor": "m1"},
        "prompt_versions": {"extractor": "v1"},
        "now": NOW,
    }
    return build_final_packet(state, **(args | kw))


def _action(notes: str | None = "SECRET-NOTE") -> ReviewerAction:
    return ReviewerAction(
        action="APPROVE",
        reviewer_id="counsel@company.com",
        reviewer_role="LEGAL_COUNSEL",
        timestamp_utc=NOW,
        notes=notes,
    )


def test_brief_is_deterministic_and_field_only() -> None:
    packet = _build(_state(hitl_reasons=["CRITICAL_VIOLATION"]))
    assert render_executive_brief(packet) == render_executive_brief(packet)
    assert packet.executive_brief == render_executive_brief(packet)
    brief = packet.executive_brief
    for expected in ("HITL_APPROVED", "Acme GmbH", "MSA", "DE", "120000", "snap-42", "LOL-001"):
        assert expected in brief
    assert "CRITICAL_VIOLATION" in brief


def test_hard_block_packet_keeps_branch_failure() -> None:
    failure = RunFailure(
        run_id="run-1",
        stage="sanctions_screening",
        error_code="SNAPSHOT_EMPTY",
        safe_message="Snapshot is empty.",
        failed_at_utc=NOW,
    )
    state = _state(
        sanctions_result=None,
        sanctions_failure=failure,
        policy_violations=[_violation(non_overridable=True)],
        hitl_reasons=["CRITICAL_VIOLATION"],
    )
    packet = _build(state, "REJECTED")
    assert packet.sanctions is None
    assert packet.audit_branch_failures == ["sanctions_screening:SNAPSHOT_EMPTY"]
    assert packet.hitl_reasons == ["NON_OVERRIDABLE:LOL-001"]


def test_packet_has_no_full_contract_text() -> None:
    packet = _build(_state(reviewer_action_history=[_action(None)]))
    dumped = packet.model_dump_json()
    assert SENTINEL not in dumped
    assert QUOTE in dumped
