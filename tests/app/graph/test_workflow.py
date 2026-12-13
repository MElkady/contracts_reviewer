from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.schemas import (
    ContractReviewState,
    CriticReview,
    ExtractedClause,
    FinalAuditPacket,
    ModelRetry,
    PlaybookRule,
    PolicyViolation,
    RedlineDiff,
    RedlineDraftOutput,
    RedlineProposal,
    ReviewCommand,
    ReviewerAction,
    RuleAssessment,
    RunFailure,
    SourceSpan,
    SpecialistRun,
    ToolCallRecord,
)
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CONTRACT_ID,
    SENTINEL,
    TINY_CONTRACT,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    clean_extraction,
    fake_rules,
    initial_state,
    make_context,
    sanctions_result,
    saved_packets,
    scripted,
    stored_blobs,
    violation_for,
)


def run_graph(
    ctx: ReviewContext,
    state: ContractReviewState | None = None,
    *,
    checkpointer: InMemorySaver | None = None,
) -> ContractReviewState:
    state = state or initial_state()
    graph = build_graph(checkpointer)
    config: Any = {"configurable": {"thread_id": state.thread_id, "actor_id": state.actor_id}}
    result = graph.invoke(state, config=config, context=ctx)
    return ContractReviewState.model_validate(result)


def test_clean_contract_auto_approves(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    final = run_graph(ctx)

    assert final.final_status == "AUTO_APPROVED"
    assert final.run_status == "COMPLETED"
    assert final.requires_hitl is False
    assert final.hitl_reasons == []
    assert final.failure is None
    assert final.final_packet is not None
    assert final.final_packet.final_status == "AUTO_APPROVED"
    assert final.final_packet.sanctions_snapshot_id == "test-snapshot"
    assert final.final_packet.playbook_version == "playbook-test-version"
    assert len(saved_packets(ctx)) == 1
    assert saved_packets(ctx)[0] == final.final_packet
    assert scripted(ctx.drafter).calls == []
    assert scripted(ctx.critic).calls == []
    assert [c.clause_id for c in final.extracted_clauses] == [f"CL-00{i}" for i in range(1, 6)]
    assert all(c.quote_span is not None for c in final.extracted_clauses)


def test_hard_rejection_skips_drafting_and_review(tmp_path: Path) -> None:
    rules = fake_rules("MSA_DPA", "EU")
    dpa = next(rule for rule in rules if rule.rule_id == "RULE-DPA-002")
    ctx = make_context(
        tmp_path,
        extractor=ScriptedCaller(clean_extraction("MSA_DPA")),
        specialist=ScriptedSpecialist.from_audits(audit_with([violation_for(dpa)], rules)),
    )

    final = run_graph(ctx, initial_state(contract_type="MSA_DPA"))

    assert final.final_status == "REJECTED"
    assert final.run_status == "REJECTED"
    assert final.final_packet is not None
    assert final.final_packet.hitl_reasons == ["NON_OVERRIDABLE:RULE-DPA-002"]
    assert len(saved_packets(ctx)) == 1
    assert scripted(ctx.drafter).calls == []
    assert scripted(ctx.critic).calls == []


def test_hard_block_state_reports_only_block_reasons(tmp_path: Path) -> None:
    rules = fake_rules("MSA_DPA", "EU")
    dpa = next(rule for rule in rules if rule.rule_id == "RULE-DPA-002")
    ctx = make_context(
        tmp_path,
        extractor=ScriptedCaller(clean_extraction("MSA_DPA")),
        specialist=ScriptedSpecialist.from_audits(audit_with([violation_for(dpa)], rules)),
    )

    final = run_graph(ctx, initial_state(contract_type="MSA_DPA"))

    assert final.final_status == "REJECTED"
    assert final.hitl_reasons == ["NON_OVERRIDABLE:RULE-DPA-002"]
    assert final.requires_hitl is False
    assert scripted(ctx.critic).calls == []


def _fully_populated_state() -> ContractReviewState:
    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    span = SourceSpan(start=3, end=9)
    clause = ExtractedClause(
        clause_id="CL-001",
        clause_type="limitation_of_liability",
        section_ref="Section 1",
        verbatim_quote=CLAUSE_QUOTES["limitation_of_liability"],
        quote_span=span,
        summary="Cap.",
        liability_cap_months=12,
        liability_cap_amount_usd=Decimal("1000.50"),
        uncapped_liability=False,
        auto_renewal_notice_days=30,
        data_regions=["EU"],
    )
    rule: PlaybookRule = fake_rules("MSA", "EU")[0]
    violation = PolicyViolation(
        rule_id=rule.rule_id,
        rule_version=rule.rule_version,
        clause_type=rule.clause_type,
        section_ref="Section 1",
        severity="CRITICAL",
        non_overridable=True,
        verbatim_quote=clause.verbatim_quote,
        quote_span=span,
        rationale="Why.",
    )
    assessment = RuleAssessment(
        rule_id=rule.rule_id,
        rule_version=rule.rule_version,
        disposition="VIOLATION",
        evidence=[clause],
        rationale="Because.",
    )
    redline = RedlineProposal(
        rule_id=rule.rule_id,
        clause_type=rule.clause_type,
        section_ref="Section 1",
        original_text=clause.verbatim_quote,
        original_span=span,
        proposed_text="Better.",
        justification="Policy.",
    )
    failure = RunFailure(
        run_id="run-1", stage="s", error_code="E", safe_message="m", failed_at_utc=now
    )
    command = ReviewCommand(
        action="EDIT",
        reviewer_id="counsel@company.com",
        expected_review_version=0,
        notes="n",
        edited_redlines=[redline],
    )
    action = ReviewerAction(
        action="EDIT",
        reviewer_id="counsel@company.com",
        reviewer_role="LEGAL_COUNSEL",
        timestamp_utc=now,
        notes="n",
    )
    sanctions = sanctions_result("FLAGGED")
    packet = FinalAuditPacket(
        contract_id=CONTRACT_ID,
        run_id="run-1",
        langsmith_trace_id="trace-1",
        sanctions_snapshot_id="test-snapshot",
        input_sha256="a" * 64,
        counterparty_name="Acme Cloud Ltd",
        contract_type="MSA",
        jurisdiction="EU",
        deal_value_usd=Decimal("30000"),
        final_status="NEGOTIATION_READY",
        sanctions=sanctions,
        audit_branch_failures=["x:y"],
        rule_assessments=[assessment],
        violations=[violation],
        hitl_reasons=["CRITICAL_VIOLATION"],
        reviewer_action_history=[action],
        clause_redline_diff=[
            RedlineDiff(
                rule_id=rule.rule_id,
                change_type="REPLACE",
                section_ref="Section 1",
                original_text="o",
                original_span=span,
                final_text="f",
                justification="j",
            )
        ],
        model_ids={"extractor": "m"},
        prompt_versions={"extractor": "p"},
        playbook_version="v1",
        executive_brief="brief",
        audit_timestamp_utc=now,
    )
    return ContractReviewState(
        actor_id="tester",
        thread_id="thread-1",
        run_id="run-1",
        contract_id=CONTRACT_ID,
        contract_type="MSA",
        counterparty_name="Acme Cloud Ltd",
        deal_value_usd=Decimal("30000.25"),
        jurisdiction="EU",
        contract_char_count=1234,
        input_sha256="a" * 64,
        run_status="PENDING_REVIEW",
        failure=failure,
        policy_failure=failure,
        sanctions_failure=failure,
        extracted_clauses=[clause],
        detected_contract_type="MSA_DPA",
        extraction_warnings=["warn"],
        extraction_coverage_complete=True,
        playbook_version="v1",
        applicable_rules=[rule],
        policy_violations=[violation],
        rule_assessments=[assessment],
        policy_coverage_complete=True,
        sanctions_result=sanctions,
        sanctions_snapshot_id="test-snapshot",
        redline_proposals=[redline],
        critic_approved=False,
        critic_feedback="no",
        revision_count=2,
        requires_hitl=True,
        hitl_reasons=["CRITICAL_VIOLATION", "CRITIC_NOT_APPROVED"],
        review_version=1,
        review_command=command,
        reviewer_role="LEGAL_COUNSEL",
        review_error="E: m",
        reviewer_action_history=[action],
        final_status="NEGOTIATION_READY",
        final_packet=packet,
        specialist_runs=[
            SpecialistRun(
                category="limitation_of_liability",
                violations=[violation],
                rule_assessments=[assessment],
                tool_calls=[ToolCallRecord(name="get_rule", argument="cap", refused=False)],
            )
        ],
        specialist_failures=[failure],
        model_retries=[ModelRetry(stage="extractor", error_code="MALFORMED_MODEL_OUTPUT")],
        node_path=["specialist_audit"],
        dispatched_categories=["limitation_of_liability"],
        skipped_categories=["sla_and_remedies"],
        critic_unresolved_rule_ids=[rule.rule_id],
        initial_langsmith_trace_id="trace-1",
    )


def test_checkpoint_round_trips_fully_populated_state() -> None:
    state = _fully_populated_state()
    for name, field in ContractReviewState.model_fields.items():
        assert getattr(state, name) != field.get_default(call_default_factory=True), name

    serde = checkpoint_serde()
    restored = serde.loads_typed(serde.dumps_typed(state))

    assert isinstance(restored, ContractReviewState)
    assert restored == state


def test_checkpoint_has_no_full_contract_text(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    saver = InMemorySaver(serde=checkpoint_serde())

    final = run_graph(ctx, checkpointer=saver)

    assert final.final_status == "AUTO_APPROVED"
    joined = b"\n".join(stored_blobs(saver))
    assert CLAUSE_QUOTES["limitation_of_liability"].encode() in joined
    assert SENTINEL.encode() not in joined
    assert TINY_CONTRACT.encode() not in joined


def _medium_rule() -> PlaybookRule:
    return next(r for r in fake_rules("MSA", "EU") if r.rule_id == "RULE-TRM-004")


def _medium_audit() -> Any:
    return audit_with([violation_for(_medium_rule())])


def _valid_draft() -> RedlineDraftOutput:
    rule = _medium_rule()
    return RedlineDraftOutput(
        redlines=[
            RedlineProposal(
                rule_id=rule.rule_id,
                clause_type=rule.clause_type,
                section_ref="Section 4",
                original_text=CLAUSE_QUOTES[rule.clause_type],
                proposed_text="This agreement renews annually unless a party gives 90 days notice.",
                justification="Policy requires longer non-renewal notice.",
            )
        ]
    )


def _approved() -> CriticReview:
    return CriticReview(approved=True, feedback="Resolves the violation.")


def _rejected() -> CriticReview:
    return CriticReview(approved=False, feedback="Notice period still too short.")


def run_to_gate(ctx: ReviewContext, state: ContractReviewState) -> ContractReviewState:
    """Run until the review gate interrupts; return the state saved before it."""
    saver = InMemorySaver(serde=checkpoint_serde())
    graph = build_graph(saver)
    config: Any = {"configurable": {"thread_id": state.thread_id, "actor_id": state.actor_id}}
    result = graph.invoke(state, config=config, context=ctx)
    assert len(result["__interrupt__"]) == 1
    return ContractReviewState.model_validate(graph.get_state(config).values)


def test_critic_rejects_twice_then_limit_routes_to_review(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(_valid_draft(), _valid_draft(), _valid_draft()),
        critic=ScriptedCaller(_rejected(), _rejected(), _rejected()),
    )

    saved = run_to_gate(ctx, initial_state())

    assert len(scripted(ctx.drafter).calls) == 3
    assert len(scripted(ctx.critic).calls) == 3
    assert saved.revision_count == 2
    assert saved.critic_approved is False
    assert saved.requires_hitl is True
    assert saved.hitl_reasons == ["CRITIC_NOT_APPROVED"]
    assert "Notice period still too short." in scripted(ctx.drafter).calls[1]
    assert "Notice period still too short." not in scripted(ctx.drafter).calls[0]


def test_drafter_retries_once_on_invalid_redline(tmp_path: Path) -> None:
    bad = RedlineDraftOutput(
        redlines=[_valid_draft().redlines[0].model_copy(update={"original_text": "Not in text."})]
    )
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(bad, _valid_draft()),
        critic=ScriptedCaller(_approved()),
    )

    final = run_graph(ctx)

    assert final.final_status == "NEGOTIATION_READY"
    assert len(scripted(ctx.drafter).calls) == 2
    assert final.model_retries == [ModelRetry(stage="drafter", error_code="CITATION_NOT_FOUND")]


def test_critic_retries_once_on_invalid_review(tmp_path: Path) -> None:
    bad = CriticReview(approved=True, feedback="x", unresolved_rule_ids=["NOPE"])
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(_valid_draft()),
        critic=ScriptedCaller(bad, _approved()),
    )

    final = run_graph(ctx)

    assert final.final_status == "NEGOTIATION_READY"
    assert len(scripted(ctx.critic).calls) == 2
    assert final.model_retries == [ModelRetry(stage="critic", error_code="UNKNOWN_RULE")]


def test_critic_receives_no_full_contract_text(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(_valid_draft()),
        critic=ScriptedCaller(_approved()),
    )

    run_graph(ctx)

    assert len(scripted(ctx.critic).calls) == 1
    for call in (*scripted(ctx.critic).calls, *scripted(ctx.drafter).calls):
        assert SENTINEL not in call
        assert TINY_CONTRACT not in call


def test_invalid_redline_fails_run(tmp_path: Path) -> None:
    bad = RedlineDraftOutput(
        redlines=[
            _valid_draft()
            .redlines[0]
            .model_copy(update={"original_text": "This sentence is not in the contract."})
        ]
    )
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(bad, bad),
        critic=ScriptedCaller(_approved()),
    )

    final = run_graph(ctx)

    assert final.run_status == "FAILED"
    assert final.final_packet is None
    assert final.failure is not None
    assert final.failure.stage == "citation_validation"
    assert scripted(ctx.critic).calls == []
    assert saved_packets(ctx) == []


def test_critic_failure_fails_run(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(_medium_audit()),
        drafter=ScriptedCaller(_valid_draft()),
        critic=ScriptedCaller(
            *[CriticReview(approved=True, feedback="x", unresolved_rule_ids=["NOPE"])] * 2
        ),
    )

    final = run_graph(ctx)

    assert final.run_status == "FAILED"
    assert final.final_packet is None
    assert final.failure is not None
    assert final.failure.error_code == "UNKNOWN_RULE"
    assert saved_packets(ctx) == []


def test_value_ceiling_clean_contract_pauses(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    saved = run_to_gate(ctx, initial_state(deal_value_usd=Decimal("250000")))

    assert saved.requires_hitl is True
    assert saved.hitl_reasons == ["VALUE_CEILING"]
    assert scripted(ctx.drafter).calls == []
    assert saved_packets(ctx) == []
