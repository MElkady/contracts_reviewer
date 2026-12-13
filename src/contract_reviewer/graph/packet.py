from collections.abc import Mapping
from datetime import datetime
from typing import Any

from langsmith.run_helpers import get_current_run_tree

from contract_reviewer.graph.hitl import final_redline_diff
from contract_reviewer.graph.routing import hard_block_reasons, is_hard_block
from contract_reviewer.models.schemas import (
    ContractReviewState,
    FinalAuditPacket,
    FinalStatus,
)

_SEVERITIES = ("CRITICAL", "MEDIUM", "LOW")


def render_executive_brief(packet: FinalAuditPacket) -> str:
    data: dict[str, Any] = packet.model_dump(exclude={"executive_brief"})
    lines = [
        f"# Contract review: {data['final_status']}",
        "",
        f"- Counterparty: {data['counterparty_name']}",
        f"- Contract type: {data['contract_type']}",
        f"- Jurisdiction: {data['jurisdiction']}",
        f"- Deal value (USD): {data['deal_value_usd']}",
        _sanctions_line(data),
        f"- Sanctions snapshot: {data['sanctions_snapshot_id']}",
    ]
    sanctions = data["sanctions"]
    if sanctions is not None and sanctions["status"] != "CLEAR":
        lines.append(f"- Sanctions match basis: {sanctions['match_basis']}")
    violations = data["violations"]
    counts = ", ".join(
        f"{severity}: {sum(1 for v in violations if v['severity'] == severity)}"
        for severity in _SEVERITIES
    )
    rule_ids = sorted({v["rule_id"] for v in violations})
    lines.append(f"- Violations: {counts}")
    lines.append(f"- Violated rules: {', '.join(rule_ids) or 'none'}")
    lines.append(f"- Human review reasons: {', '.join(data['hitl_reasons']) or 'none'}")
    if data["audit_branch_failures"]:
        lines.append(f"- Branch failures: {', '.join(data['audit_branch_failures'])}")
    lines.append(f"- Redlines: {len(data['clause_redline_diff'])}")
    lines.append("")
    lines.append("## Reviewer actions")
    history = data["reviewer_action_history"]
    if history:
        lines.extend(
            f"- {a['action']} by {a['reviewer_id']} ({a['reviewer_role']}) "
            f"at {a['timestamp_utc'].isoformat()}"
            for a in history
        )
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def _sanctions_line(data: dict[str, Any]) -> str:
    sanctions = data["sanctions"]
    status = sanctions["status"] if sanctions is not None else "UNAVAILABLE"
    return f"- Sanctions status: {status}"


def current_trace_id() -> str | None:
    run_tree = get_current_run_tree()
    return str(run_tree.trace_id) if run_tree is not None else None


def build_final_packet(
    state: ContractReviewState,
    *,
    final_status: FinalStatus,
    langsmith_trace_id: str | None,
    model_ids: Mapping[str, str],
    prompt_versions: Mapping[str, str],
    now: datetime,
) -> FinalAuditPacket:
    hitl_reasons: list[str] = (
        hard_block_reasons(state) if is_hard_block(state) else list(state.hitl_reasons)
    )
    failures = [
        f"{failure.stage}:{failure.error_code}"
        for failure in (state.policy_failure, state.sanctions_failure)
        if failure is not None
    ]
    command = state.review_command
    edited = command.edited_redlines if command and command.action == "EDIT" else None
    packet = FinalAuditPacket(
        contract_id=state.contract_id,
        run_id=state.run_id,
        langsmith_trace_id=langsmith_trace_id,
        sanctions_snapshot_id=state.sanctions_snapshot_id,
        input_sha256=state.input_sha256,
        counterparty_name=state.counterparty_name,
        contract_type=state.contract_type,
        jurisdiction=state.jurisdiction,
        deal_value_usd=state.deal_value_usd,
        final_status=final_status,
        sanctions=state.sanctions_result,
        audit_branch_failures=failures,
        rule_assessments=list(state.rule_assessments),
        violations=list(state.policy_violations),
        hitl_reasons=hitl_reasons,
        reviewer_action_history=list(state.reviewer_action_history),
        clause_redline_diff=final_redline_diff(state, edited_redlines=edited),
        model_ids=dict(model_ids),
        prompt_versions=dict(prompt_versions),
        playbook_version=state.playbook_version or "UNAVAILABLE",
        executive_brief="",
        audit_timestamp_utc=now,
    )
    packet.executive_brief = render_executive_brief(packet)
    return packet
