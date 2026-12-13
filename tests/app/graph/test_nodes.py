from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Send

from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.nodes import (
    audit_dispatcher,
    audit_join,
    audit_merge,
    clause_extractor,
    extraction_validator,
    failed,
)
from contract_reviewer.graph.routing import fan_out_specialists
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.schemas import (
    CLAUSE_CATEGORIES,
    ClauseCategory,
    ContractReviewState,
    PlaybookRule,
    SpecialistRun,
    ToolCallRecord,
)
from tests.testing_utils import (
    ScriptedSpecialist,
    blocked_screen,
    clean_audit,
    fake_rules,
    initial_state,
    make_context,
    saved_packets,
    specialist_calls,
    split_audit,
)

NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)


def _run(category: ClauseCategory = "indemnification") -> SpecialistRun:
    return SpecialistRun(
        category=category,
        violations=[],
        rule_assessments=[],
        tool_calls=[ToolCallRecord(name="get_rule", argument="cap", refused=False)],
    )


def _run_graph(ctx: ReviewContext, state: ContractReviewState | None = None) -> ContractReviewState:
    state = state or initial_state()
    graph = build_graph(InMemorySaver(serde=checkpoint_serde()))
    config: Any = {"configurable": {"thread_id": state.thread_id, "actor_id": state.actor_id}}
    return ContractReviewState.model_validate(graph.invoke(state, config=config, context=ctx))


def _dispatched_state(ctx: ReviewContext) -> ContractReviewState:
    runtime = Runtime(context=ctx)
    state = initial_state()
    for node in (clause_extractor, extraction_validator, audit_dispatcher):
        update = node(state, runtime)
        if node is audit_dispatcher:
            update = {**update, "specialist_runs": [], "specialist_failures": []}
        state = state.model_copy(update=update)
    return state


def _rule_categories(rules: list[PlaybookRule]) -> list[ClauseCategory]:
    present = {rule.clause_type for rule in rules}
    return [c for c in CLAUSE_CATEGORIES if c in present]


def _assert_policy_failed(final: ContractReviewState) -> None:
    assert final.run_status == "FAILED"
    assert final.failure is not None
    assert final.failure.stage == "policy_audit"
    assert final.final_packet is None


def test_one_send_per_category_with_rules(tmp_path: Path) -> None:
    rules = fake_rules("MSA", "EU")
    state = _dispatched_state(make_context(tmp_path))

    sends = fan_out_specialists(state)

    assert isinstance(sends, list)
    assert all(isinstance(s, Send) and s.node == "specialist_auditor" for s in sends)
    tasks = [s.arg for s in sends]
    assert [t.category for t in tasks] == _rule_categories(rules)
    for task in tasks:
        assert task.rules == [r for r in rules if r.clause_type == task.category]
        assert task.clauses == state.extracted_clauses
        assert (task.contract_id, task.input_sha256, task.run_id) == (
            state.contract_id,
            state.input_sha256,
            state.run_id,
        )


def test_categories_without_rules_are_skipped_and_recorded(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    final = _run_graph(ctx)

    expected = _rule_categories(fake_rules("MSA", "EU"))
    assert final.dispatched_categories == expected
    assert final.skipped_categories == ["data_residency_and_privacy"]
    assert sorted(c for c, _ in specialist_calls(ctx)) == sorted(expected)


def test_no_applicable_rules_skips_fanout(tmp_path: Path) -> None:
    def no_rules(contract_type: object, jurisdiction: object) -> list[PlaybookRule]:
        return []

    state = _dispatched_state(make_context(tmp_path, load_rules=no_rules))
    assert fan_out_specialists(state) == "audit_merge"

    ctx = make_context(tmp_path, load_rules=no_rules)
    final = _run_graph(ctx)
    assert final.run_status == "COMPLETED"
    assert final.rule_assessments == []
    assert final.policy_coverage_complete is True
    assert specialist_calls(ctx) == []


def test_merge_rejects_missing_assessment(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    runtime = Runtime(context=ctx)
    state = _dispatched_state(ctx)
    runs = [
        SpecialistRun(
            category=category,
            violations=output.violations,
            rule_assessments=output.rule_assessments,
        )
        for category, output in split_audit(clean_audit()).items()
        if category in state.dispatched_categories
    ]
    state = state.model_copy(update={"specialist_runs": runs[1:]})

    for node in (audit_merge, audit_join, failed):
        state = state.model_copy(update=node(state, runtime))

    _assert_policy_failed(state)
    assert state.failure is not None
    assert state.failure.error_code == "VIOLATION_ASSESSMENT_MISMATCH"


def test_specialist_rejects_foreign_category_rule(tmp_path: Path) -> None:
    outputs = split_audit(clean_audit())
    foreign = outputs["indemnification"].model_copy(
        update={
            "rule_assessments": [
                *outputs["indemnification"].rule_assessments,
                *outputs["limitation_of_liability"].rule_assessments,
            ]
        }
    )
    ctx = make_context(tmp_path)
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    ctx.specialist.script("indemnification", foreign, foreign)

    final = _run_graph(ctx)

    _assert_policy_failed(final)
    assert final.failure is not None
    assert final.failure.error_code == "ASSESSMENT_COVERAGE_MISMATCH"


def test_specialist_rejects_wrong_category_echo(tmp_path: Path) -> None:
    outputs = split_audit(clean_audit())
    ctx = make_context(tmp_path)
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    ctx.specialist.script(
        "indemnification",
        *[outputs["indemnification"].model_copy(update={"category": "sla_and_remedies"})] * 2,
    )

    final = _run_graph(ctx)

    _assert_policy_failed(final)
    assert final.failure is not None
    assert final.failure.error_code == "CATEGORY_MISMATCH"


def test_specialist_unexpected_error_fails_closed(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    ctx.specialist.script("sla_and_remedies", RuntimeError("secret internal detail"))

    final = _run_graph(ctx)

    _assert_policy_failed(final)
    assert final.failure is not None
    assert final.failure.error_code == "UNEXPECTED_ERROR"
    assert "secret" not in final.failure.safe_message
    assert saved_packets(ctx) == []


def test_hard_block_precedence_with_fanout(tmp_path: Path) -> None:
    ctx = make_context(tmp_path, screen=blocked_screen)

    final = _run_graph(ctx)

    assert final.final_status == "REJECTED"
    assert final.run_status == "REJECTED"
    assert "redline_drafter" not in final.node_path
    assert "human_review_gate" not in final.node_path
