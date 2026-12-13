from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from contract_reviewer import feedback, runner
from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ContractReviewState,
    ExtractedClause,
    PolicyViolation,
    RedlineProposal,
    ReviewAction,
    ReviewCommand,
    ReviewerAction,
)
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CriticReview,
    RedlineDraftOutput,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    fake_rules,
    initial_state,
    make_context,
    violation_for,
)

NOW = datetime(2026, 12, 11, tzinfo=UTC)


class RecordingClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def read_project(self, *, project_name: str) -> Any:
        return SimpleNamespace(id="project-1")

    def create_feedback(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class RaisingClient:
    def read_project(self, *, project_name: str) -> Any:
        return SimpleNamespace(id="project-1")

    def create_feedback(self, **kwargs: Any) -> None:
        raise RuntimeError("feedback unavailable")


def _redline(text: str) -> RedlineProposal:
    return RedlineProposal(
        rule_id="RULE-1",
        clause_type="limitation_of_liability",
        section_ref="4.1",
        original_text="Original clause.",
        proposed_text=text,
        justification="Use the approved cap.",
    )


def _state(
    *,
    action: str,
    approval_target: str | None = None,
    redlines: list[RedlineProposal] | None = None,
    edited_redlines: list[RedlineProposal] | None = None,
    notes: str | None = None,
    trace_id: str | None = "trace-root",
) -> ContractReviewState:
    command = ReviewCommand(
        action=cast(ReviewAction, action),
        reviewer_id="counsel@company.com",
        expected_review_version=0,
        approval_target=cast(Literal["CURRENT_TEXT", "PROPOSED_EDITS"] | None, approval_target),
        edited_redlines=edited_redlines,
        notes=notes,
    )
    return initial_state(
        initial_langsmith_trace_id=trace_id,
        final_status="HITL_APPROVED" if action != "REJECT" else "REJECTED",
        hitl_reasons=["CRITICAL_VIOLATION"],
        redline_proposals=redlines or [],
        review_command=command,
        reviewer_action_history=[
            ReviewerAction(
                action=cast(ReviewAction, action),
                reviewer_id=command.reviewer_id,
                reviewer_role="LEGAL_COUNSEL",
                timestamp_utc=NOW,
                notes=notes,
            )
        ],
    )


def test_feedback_keys_for_reject() -> None:
    state = _state(action="REJECT", redlines=[_redline("Proposed text.")])

    assert feedback.review_feedback(state) == [
        ("reviewer_decision", None, "REJECT"),
        ("hitl_reasons", None, "CRITICAL_VIOLATION"),
    ]


def test_feedback_never_contains_contract_text(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = "SENTINEL"
    proposed = _redline("Proposed text.").model_copy(
        update={"original_text": sentinel, "justification": sentinel}
    )
    edited = proposed.model_copy(update={"proposed_text": sentinel})
    clause = ExtractedClause(
        clause_type="limitation_of_liability",
        section_ref="4.1",
        verbatim_quote=sentinel,
        summary=sentinel,
    )
    violation = PolicyViolation(
        rule_id="RULE-1",
        rule_version="1.0",
        clause_type="limitation_of_liability",
        section_ref="4.1",
        severity="CRITICAL",
        verbatim_quote=sentinel,
        rationale=sentinel,
    )
    state = _state(
        action="EDIT",
        redlines=[proposed],
        edited_redlines=[edited],
        notes=sentinel,
    ).model_copy(
        update={
            "extracted_clauses": [clause],
            "policy_violations": [violation],
            "critic_feedback": sentinel,
        }
    )
    client = RecordingClient()
    monkeypatch.setattr("langsmith.utils.tracing_is_enabled", lambda: True)

    feedback.send_review_feedback(state, client_factory=cast(Any, lambda: client))

    assert client.calls
    assert all(call["session_id"] == "project-1" for call in client.calls)
    assert sentinel not in repr(client.calls)
    assert sentinel not in repr(runner.trace_summary(state.model_dump(mode="json")))


def test_feedback_send_failure_does_not_raise(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("langsmith.utils.tracing_is_enabled", lambda: True)

    assert (
        feedback.send_review_feedback(
            _state(action="REJECT"), client_factory=cast(Any, RaisingClient)
        )
        is None
    )

    assert capsys.readouterr().err == "warning: LangSmith feedback not sent (RuntimeError)\n"


def test_resume_feedback_failure_does_not_fail_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saver = InMemorySaver(serde=checkpoint_serde())
    rule = next(
        rule for rule in fake_rules("MSA", "EU") if rule.clause_type == "termination_and_renewal"
    )
    redline = RedlineProposal(
        rule_id=rule.rule_id,
        clause_type=rule.clause_type,
        section_ref="Section 4",
        original_text=CLAUSE_QUOTES[rule.clause_type],
        proposed_text="The contract renews with 90 days notice.",
        justification="Longer notice.",
    )
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(audit_with([violation_for(rule)])),
        drafter=ScriptedCaller(RedlineDraftOutput(redlines=[redline])),
        critic=ScriptedCaller(CriticReview(approved=True, feedback="OK")),
    )
    config = cast(RunnableConfig, {"configurable": {"thread_id": "thread-1", "actor_id": "tester"}})
    build_graph(saver).invoke(initial_state(deal_value_usd=60000), config=config, context=ctx)
    original_invoke = runner._invoke_traced

    def invoke_then_break(*args: Any, **kwargs: Any) -> Any:
        result = original_invoke(*args, **kwargs)
        monkeypatch.setattr(
            runner,
            "read_state",
            lambda **_: (_ for _ in ()).throw(
                PipelineError("checkpoint", "DEPENDENCY_ERROR", "checkpoint failed")
            ),
        )
        return result

    monkeypatch.setattr(runner, "_invoke_traced", invoke_then_break)

    outcome = runner.resume_review(
        thread_id="thread-1",
        actor_id="tester",
        command=ReviewCommand(
            action="REJECT", reviewer_id="counsel@company.com", expected_review_version=0
        ),
        settings=ctx.settings,
        graph_factory=build_graph,
        checkpointer_factory=lambda _settings: saver,
        context_factory=lambda settings: ctx,
    )

    assert outcome.final_status == "REJECTED"
    assert outcome.run_status != "FAILED"
    assert capsys.readouterr().err == "warning: LangSmith feedback not sent (PipelineError)\n"


def test_feedback_still_sent_when_project_lookup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoProjectClient(RecordingClient):
        def read_project(self, *, project_name: str) -> Any:
            raise RuntimeError("project not found")

    client = NoProjectClient()
    monkeypatch.setattr("langsmith.utils.tracing_is_enabled", lambda: True)

    feedback.send_review_feedback(_state(action="REJECT"), client_factory=cast(Any, lambda: client))

    assert [call["key"] for call in client.calls] == ["reviewer_decision", "hitl_reasons"]
    assert all("session_id" not in call for call in client.calls)
