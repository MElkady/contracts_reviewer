import json
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import TypeAdapter

from contract_reviewer import cli, runner
from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    CLAUSE_CATEGORIES,
    CriticReview,
    RedlineDraftOutput,
    RedlineProposal,
)
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CONTRACT_ID,
    SENTINEL,
    TINY_CONTRACT,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    fake_rules,
    make_context,
    make_settings,
    violation_for,
)

# --- run / show-review / resume ---------------------------------------------------------------

NOTE = "SECRET-NOTE keep out of traces"
COUNSEL = "counsel@company.com"
TRM_RULE = next(r for r in fake_rules("MSA", "EU") if r.rule_id == "RULE-TRM-004")


class Harness:
    """Shared checkpoint store and doubles behind the CLI's runner factories."""

    def __init__(self, tmp_path: Path, settings: Settings) -> None:
        self.tmp_path = tmp_path
        self.settings = settings
        self.saver = InMemorySaver(serde=checkpoint_serde())
        self.context_calls: list[Settings] = []
        self.context_error: Exception | None = None
        self.graph_builds = 0
        self.ctx_overrides: dict[str, Any] = {}
        self.ctx: ReviewContext | None = None
        self.input_path = tmp_path / "contract.json"
        (tmp_path / f"{CONTRACT_ID}.txt").write_bytes(TINY_CONTRACT.encode("utf-8"))
        self.write_input()

    def write_input(self, **overrides: Any) -> None:
        payload = {
            "contract_id": CONTRACT_ID,
            "contract_type": "MSA",
            "counterparty_name": "Acme Cloud Ltd",
            "jurisdiction": "EU",
            "deal_value_usd": 30000,
            "requested_by": "tester",
            "contract_text_file": f"{CONTRACT_ID}.txt",
        } | overrides
        self.input_path.write_text(json.dumps(payload), encoding="utf-8")

    def pending_setup(self) -> None:
        redline = RedlineProposal(
            rule_id=TRM_RULE.rule_id,
            clause_type=TRM_RULE.clause_type,
            section_ref="Section 4",
            original_text=CLAUSE_QUOTES["termination_and_renewal"],
            proposed_text="This agreement renews annually unless a party gives 90 days notice.",
            justification="Policy requires longer non-renewal notice.",
        )
        self.write_input(deal_value_usd=60000)
        self.ctx_overrides = {
            "specialist": ScriptedSpecialist.from_audits(audit_with([violation_for(TRM_RULE)])),
            "drafter": ScriptedCaller(RedlineDraftOutput(redlines=[redline])),
            "critic": ScriptedCaller(CriticReview(approved=True, feedback="Resolves it.")),
        }

    def context_factory(self, settings: Settings) -> ReviewContext:
        if self.context_error is not None:
            raise self.context_error
        self.context_calls.append(settings)
        if self.ctx is None:
            self.ctx = make_context(self.tmp_path, settings=settings, **self.ctx_overrides)
        return self.ctx

    def graph_factory(self, checkpointer: Any) -> Any:
        self.graph_builds += 1
        return build_graph(checkpointer)

    def checkpointer_factory(self, settings: Settings) -> InMemorySaver:
        return self.saver


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Harness:
    settings = make_settings(contract_data_dir=tmp_path)
    h = Harness(tmp_path, settings)
    factories: dict[str, Any] = {
        "graph_factory": h.graph_factory,
        "checkpointer_factory": h.checkpointer_factory,
        "context_factory": h.context_factory,
    }
    monkeypatch.setattr(cli, "load_settings", lambda *_a, **_k: settings)
    for name in ("run_contract", "show_review", "resume_review"):
        monkeypatch.setattr(cli, name, partial(getattr(runner, name), **factories))
    return h


def _run(h: Harness, *extra: str, thread: str = "thread-1") -> int:
    return cli.main(
        ["run", "--input", str(h.input_path), "--thread-id", thread, "--actor-id", "tester", *extra]
    )


def _show(thread: str = "thread-1") -> int:
    return cli.main(["show-review", "--thread-id", thread, "--actor-id", "tester"])


def _resume(*extra: str, action: str = "REJECT", version: str = "0", thread: str = "thread-1"):
    return cli.main(
        [
            "resume",
            "--thread-id",
            thread,
            "--actor-id",
            "tester",
            "--reviewer-id",
            COUNSEL,
            "--action",
            action,
            "--expected-review-version",
            version,
            *extra,
        ]
    )


def _out(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)


def _edit_file(tmp_path: Path, proposed: str = "Renews unless 120 days notice is given.") -> Path:
    redline = RedlineProposal(
        rule_id=TRM_RULE.rule_id,
        clause_type=TRM_RULE.clause_type,
        section_ref="Section 4",
        original_text=CLAUSE_QUOTES["termination_and_renewal"],
        proposed_text=proposed,
        justification="Longer notice.",
    )
    path = tmp_path / "edit.json"
    path.write_text(TypeAdapter(list[RedlineProposal]).dump_json([redline]).decode())
    return path


def test_run_clean_prints_completed_and_exits_0(harness: Harness, capsys) -> None:
    assert _run(harness) == 0
    out = _out(capsys)
    assert out["run_status"] == "COMPLETED"
    assert out["final_status"] == "AUTO_APPROVED"
    assert out["thread_id"] == "thread-1"
    assert out["failure"] is None
    assert CLAUSE_QUOTES["termination_and_renewal"] not in json.dumps(out)


def test_run_input_error_exits_2_without_graph(harness: Harness, capsys) -> None:
    harness.input_path.write_text("{not json", encoding="utf-8")
    assert _run(harness) == 2
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["run_status"] == "FAILED"
    assert out["failure"]["stage"] == "input_validation"
    assert out["failure"]["error_code"] == "INVALID_METADATA"
    assert captured.err.startswith("input_validation:INVALID_METADATA: ")
    assert harness.graph_builds == 0
    assert harness.ctx is None
    assert harness.context_calls == []


def test_show_review_then_resume_edit(harness: Harness, capsys) -> None:
    harness.pending_setup()
    assert _run(harness) == 0
    paused = _out(capsys)
    assert paused["run_status"] == "PENDING_REVIEW"
    assert paused["final_status"] is None
    assert paused["hitl_reasons"] == ["DEAL_VALUE_THRESHOLD"]
    assert paused["review_version"] == 0

    assert _show() == 0
    shown = _out(capsys)
    assert shown["request"]["contract_id"] == CONTRACT_ID
    assert shown["review_version"] == 0
    assert shown["hitl_reasons"] == ["DEAL_VALUE_THRESHOLD"]
    assert len(shown["extracted_clauses"]) == len(CLAUSE_CATEGORIES)
    assert shown["extracted_clauses"][0]["quote_span"] is not None
    assert shown["rule_assessments"]
    assert all(a["rule_version"] for a in shown["rule_assessments"])
    assert shown["sanctions"]["status"] == "CLEAR"
    assert shown["sanctions_snapshot_id"] == "test-snapshot"
    assert len(shown["redline_proposals"]) == 1
    assert SENTINEL not in json.dumps(shown)

    edit = _edit_file(harness.tmp_path)
    code = _resume("--edited-redline-file", str(edit), "--notes", NOTE, action="EDIT")
    assert code == 0
    done = _out(capsys)
    assert done["run_status"] == "COMPLETED"
    assert done["final_status"] == "NEGOTIATION_READY"
    assert done["review_version"] == 1
    assert done["review_error"] is None


def test_run_on_thread_with_pending_review_is_refused(harness: Harness, capsys) -> None:
    harness.pending_setup()
    assert _run(harness) == 0
    first = _out(capsys)
    builds = len(harness.context_calls)

    assert _run(harness) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("review:THREAD_HAS_PENDING_REVIEW: ")
    assert len(harness.context_calls) == builds

    assert _show() == 0
    shown = _out(capsys)
    assert shown["request"]["run_id"] == first["run_id"]
    assert shown["review_version"] == 0


def test_resume_without_pending_review_exits_2(harness: Harness, capsys) -> None:
    assert _run(harness) == 0
    capsys.readouterr()
    assert _resume() == 2
    err = capsys.readouterr().err
    assert err.startswith("review:NO_PENDING_REVIEW: ")
    assert _show() == 2
    assert capsys.readouterr().err.startswith("review:NO_PENDING_REVIEW: ")


def test_failed_run_exits_2_and_prints_stage_code(harness: Harness, capsys) -> None:
    harness.ctx_overrides = {
        "extractor": ScriptedCaller(
            PipelineError("extraction", "DEPENDENCY_ERROR", "Model failed.")
        )
    }
    assert _run(harness) == 2
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["run_status"] == "FAILED"
    assert (out["failure"]["stage"], out["failure"]["error_code"]) == (
        "extraction",
        "DEPENDENCY_ERROR",
    )
    assert captured.err.startswith("extraction:DEPENDENCY_ERROR: ")
