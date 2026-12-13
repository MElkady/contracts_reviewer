import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from contract_reviewer import runner
from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.nodes import packet_assembler
from contract_reviewer.graph.workflow import build_graph
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ClauseExtractionOutput,
    ContractReviewState,
    CriticReview,
    JurisdictionCode,
    ModelRetry,
    RedlineDraftOutput,
    RedlineProposal,
    ReviewCommand,
    SanctionsResult,
)
from tests.app.graph.test_workflow import run_graph
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CONTRACT_ID,
    TINY_CONTRACT,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    blocked_screen,
    clean_audit,
    clean_extraction,
    fake_rules,
    initial_state,
    make_context,
    make_settings,
    sanctions_result,
    saved_packets,
    specialist_calls,
    split_audit,
    violation_for,
)


def _dependency_error(stage: str) -> PipelineError:
    return PipelineError(stage, "DEPENDENCY_ERROR", "A dependency failed.")


def _raising_catalog(*args: object) -> None:
    raise _dependency_error("policy_catalog")


def _raising_screen(
    error_code: str, message: str
) -> Callable[[str, JurisdictionCode], SanctionsResult]:
    def screen(_name: str, _jurisdiction: JurisdictionCode) -> SanctionsResult:
        raise PipelineError("sanctions_screening", error_code, message)

    return screen


def _overrides(where: str) -> dict[str, Any]:
    match where:
        case "extractor":
            return {"extractor": ScriptedCaller(_dependency_error("extraction"))}
        case "auditor":
            return {"specialist": ScriptedSpecialist.from_audits(_dependency_error("policy_audit"))}
        case "catalog":
            return {"load_rules": _raising_catalog}
        case "sanctions_api_timeout":
            return {"screen": _raising_screen("API_TIMEOUT", "OpenSanctions request timed out.")}
        case "sanctions_invalid_response":
            return {
                "screen": _raising_screen(
                    "API_INVALID_RESPONSE", "OpenSanctions returned an invalid response."
                )
            }
    raise AssertionError(where)


def _assert_failed_closed(final: ContractReviewState, ctx: ReviewContext) -> None:
    assert final.run_status == "FAILED"
    assert final.failure is not None
    assert final.final_packet is None
    assert final.final_status is None
    assert saved_packets(ctx) == []


@pytest.mark.parametrize(
    ("where", "error_code"),
    [
        ("extractor", "DEPENDENCY_ERROR"),
        ("auditor", "DEPENDENCY_ERROR"),
        ("catalog", "DEPENDENCY_ERROR"),
        ("sanctions_api_timeout", "API_TIMEOUT"),
        ("sanctions_invalid_response", "API_INVALID_RESPONSE"),
    ],
)
def test_dependency_failure_fails_closed(tmp_path: Path, where: str, error_code: str) -> None:
    ctx = make_context(tmp_path, **_overrides(where))

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.failure is not None
    assert final.failure.error_code == error_code


def test_extractor_retries_once_on_malformed_output(tmp_path: Path) -> None:
    malformed = PipelineError(
        "extraction", "MALFORMED_MODEL_OUTPUT", "Model output did not match the schema."
    )
    extractor = ScriptedCaller[ClauseExtractionOutput](malformed, clean_extraction())
    ctx = make_context(tmp_path, extractor=extractor)

    final = run_graph(ctx)

    assert final.failure is None
    assert final.run_status != "FAILED"
    assert len(extractor.calls) == 2
    assert final.model_retries == [
        ModelRetry(stage="extractor", error_code="MALFORMED_MODEL_OUTPUT")
    ]


def test_extractor_retries_once_on_citation_failure(tmp_path: Path) -> None:
    extraction = clean_extraction()
    bad = extraction.clauses[0].model_copy(update={"verbatim_quote": "Text the contract lacks."})
    bad_extraction = extraction.model_copy(update={"clauses": [bad, *extraction.clauses[1:]]})
    extractor = ScriptedCaller(bad_extraction, extraction)
    ctx = make_context(tmp_path, extractor=extractor)

    final = run_graph(ctx)

    assert final.failure is None
    assert len(extractor.calls) == 2
    assert final.model_retries == [ModelRetry(stage="extractor", error_code="CITATION_NOT_FOUND")]


def test_dependency_error_is_not_retried(tmp_path: Path) -> None:
    extractor = ScriptedCaller[ClauseExtractionOutput](
        _dependency_error("extraction"), clean_extraction()
    )
    ctx = make_context(tmp_path, extractor=extractor)

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.failure is not None
    assert final.failure.error_code == "DEPENDENCY_ERROR"
    assert len(extractor.calls) == 1
    assert final.model_retries == []


def test_specialist_retries_once_on_invalid_output(tmp_path: Path) -> None:
    outputs = split_audit(clean_audit())
    bad = outputs["indemnification"].model_copy(
        update={
            "rule_assessments": [
                *outputs["indemnification"].rule_assessments,
                *outputs["limitation_of_liability"].rule_assessments,
            ]
        }
    )
    ctx = make_context(tmp_path)
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    ctx.specialist.script("indemnification", bad, outputs["indemnification"])

    final = run_graph(ctx)

    assert final.failure is None
    categories = [category for category, _ in specialist_calls(ctx)]
    assert categories.count("indemnification") == 2
    assert final.model_retries == [
        ModelRetry(stage="specialist:indemnification", error_code="ASSESSMENT_COVERAGE_MISMATCH")
    ]


def test_specialist_dependency_error_is_not_retried(tmp_path: Path) -> None:
    outputs = split_audit(clean_audit())
    ctx = make_context(tmp_path)
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    ctx.specialist.script(
        "indemnification", _dependency_error("policy_audit"), outputs["indemnification"]
    )

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.failure is not None
    assert final.failure.error_code == "DEPENDENCY_ERROR"
    categories = [category for category, _ in specialist_calls(ctx)]
    assert categories.count("indemnification") == 1
    assert final.model_retries == []


def test_citation_failure_fails(tmp_path: Path) -> None:
    extraction = clean_extraction()
    bad = extraction.clauses[0].model_copy(update={"verbatim_quote": "Text the contract lacks."})
    extraction = extraction.model_copy(update={"clauses": [bad, *extraction.clauses[1:]]})
    ctx = make_context(tmp_path, extractor=ScriptedCaller(extraction, extraction))

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.failure is not None
    assert (final.failure.stage, final.failure.error_code) == (
        "citation_validation",
        "CITATION_NOT_FOUND",
    )
    assert specialist_calls(ctx) == []


def test_unexpected_exception_fails_closed(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path, specialist=ScriptedSpecialist.from_audits(RuntimeError("secret internal detail"))
    )

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.failure is not None
    assert final.failure.error_code == "UNEXPECTED_ERROR"
    assert "secret" not in final.failure.safe_message
    assert final.failure.safe_message == "Unexpected error in specialist_auditor."


def test_blocked_sanctions_survives_policy_failure(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path,
        screen=blocked_screen,
        specialist=ScriptedSpecialist.from_audits(_dependency_error("policy_audit")),
    )

    final = run_graph(ctx)

    assert final.final_status == "REJECTED"
    assert final.run_status == "REJECTED"
    assert final.failure is None
    assert final.policy_failure is not None
    assert final.final_packet is not None
    assert final.final_packet.hitl_reasons == ["SANCTIONS_BLOCKED"]
    assert final.final_packet.audit_branch_failures == ["policy_audit:DEPENDENCY_ERROR"]
    assert len(saved_packets(ctx)) == 1


def test_sanctions_failure_with_clean_audit_fails(tmp_path: Path) -> None:
    ctx = make_context(
        tmp_path,
        screen=_raising_screen("API_TIMEOUT", "OpenSanctions request timed out."),
        specialist=ScriptedSpecialist.from_audits(clean_audit()),
    )

    final = run_graph(ctx)

    _assert_failed_closed(final, ctx)
    assert final.sanctions_failure is not None
    assert final.failure == final.sanctions_failure


def test_packet_storage_failure_fails(tmp_path: Path) -> None:
    def failing_save(*args: object) -> None:
        raise PipelineError("audit_storage", "DEPENDENCY_ERROR", "Writing the audit packet failed.")

    ctx = make_context(tmp_path, save_packet=failing_save)

    final = run_graph(ctx, initial_state())

    assert final.run_status == "FAILED"
    assert final.final_packet is None
    assert final.final_status is None
    assert final.failure is not None
    assert (final.failure.stage, final.failure.error_code) == ("audit_storage", "DEPENDENCY_ERROR")


def test_packet_assembler_recomputes_the_gate(tmp_path: Path) -> None:
    # Stale flags say "cleared", but the deal value requires review: nothing may be approved.
    ctx = make_context(tmp_path)
    state = initial_state(
        deal_value_usd=Decimal("250000"),
        sanctions_result=sanctions_result("CLEAR"),
        extraction_coverage_complete=True,
        policy_coverage_complete=True,
        requires_hitl=False,
        hitl_reasons=[],
    )

    update = packet_assembler(state, Runtime(context=ctx))

    assert set(update) == {"failure"}
    assert update["failure"].error_code == "UNDECIDABLE_STATUS"
    assert saved_packets(ctx) == []


class _FaultyGraph:
    """Delegates reads to a real graph; `invoke` raises `error`."""

    def __init__(self, graph: Any, error: Exception) -> None:
        self._graph = graph
        self._error = error

    def get_state(self, config: Any) -> Any:
        return self._graph.get_state(config)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        raise self._error


def _faulty_factory(error: Exception):
    def factory(checkpointer: Any) -> _FaultyGraph:
        return _FaultyGraph(build_graph(checkpointer), error)

    return factory


def _paused_saver(tmp_path: Path, settings: Settings) -> InMemorySaver:
    saver = InMemorySaver(serde=checkpoint_serde())
    (tmp_path / f"{CONTRACT_ID}.txt").write_bytes(TINY_CONTRACT.encode("utf-8"))
    (tmp_path / "contract.json").write_text(
        json.dumps(
            {
                "contract_id": CONTRACT_ID,
                "contract_type": "MSA",
                "counterparty_name": "Acme Cloud Ltd",
                "jurisdiction": "EU",
                "deal_value_usd": 60000,
                "requested_by": "tester",
                "contract_text_file": f"{CONTRACT_ID}.txt",
            }
        ),
        encoding="utf-8",
    )
    rule = next(r for r in fake_rules("MSA", "EU") if r.rule_id == "RULE-TRM-004")
    redline = RedlineProposal(
        rule_id=rule.rule_id,
        clause_type=rule.clause_type,
        section_ref="Section 4",
        original_text=CLAUSE_QUOTES["termination_and_renewal"],
        proposed_text="This agreement renews annually unless a party gives 90 days notice.",
        justification="Policy requires longer non-renewal notice.",
    )
    overrides = {
        "specialist": ScriptedSpecialist.from_audits(audit_with([violation_for(rule)])),
        "drafter": ScriptedCaller(RedlineDraftOutput(redlines=[redline])),
        "critic": ScriptedCaller(CriticReview(approved=True, feedback="Resolves it.")),
    }
    outcome = runner.run_contract(
        tmp_path / "contract.json",
        thread_id="thread-1",
        actor_id="tester",
        settings=settings,
        graph_factory=build_graph,
        checkpointer_factory=lambda _s: saver,
        context_factory=lambda s: make_context(tmp_path, settings=s, **overrides),
    )
    assert outcome.run_status == "PENDING_REVIEW"
    return saver


@pytest.mark.parametrize(
    ("error", "stage", "code"),
    [
        (KeyError("boom"), "runner", "UNEXPECTED_ERROR"),
        (
            ClientError({"Error": {"Code": "AccessDeniedException"}}, "PutItem"),
            "checkpoint",
            "DEPENDENCY_ERROR",
        ),
    ],
    ids=["graph-error", "checkpointer-client-error"],
)
def test_resume_graph_failure_is_classified(tmp_path: Path, error: Exception, stage, code) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    saver = _paused_saver(tmp_path, settings)

    outcome = runner.resume_review(
        thread_id="thread-1",
        actor_id="tester",
        command=ReviewCommand(
            action="REJECT", reviewer_id="counsel@company.com", expected_review_version=0
        ),
        settings=settings,
        graph_factory=_faulty_factory(error),
        checkpointer_factory=lambda _s: saver,
        context_factory=lambda s: make_context(tmp_path, settings=s),
    )

    assert outcome.failure is not None
    assert (outcome.failure.stage, outcome.failure.error_code) == (stage, code)
    if code == "UNEXPECTED_ERROR":
        assert "may still be pending" in outcome.failure.safe_message


@pytest.mark.parametrize(
    ("error", "stage", "code"),
    [
        (KeyError("boom"), "runner", "UNEXPECTED_ERROR"),
        (
            ClientError({"Error": {"Code": "AccessDeniedException"}}, "PutItem"),
            "checkpoint",
            "DEPENDENCY_ERROR",
        ),
    ],
    ids=["graph-error", "checkpointer-client-error"],
)
def test_run_graph_failure_is_classified(tmp_path: Path, error: Exception, stage, code) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    (tmp_path / f"{CONTRACT_ID}.txt").write_bytes(TINY_CONTRACT.encode("utf-8"))
    (tmp_path / "contract.json").write_text(
        json.dumps(
            {
                "contract_id": CONTRACT_ID,
                "contract_type": "MSA",
                "counterparty_name": "Acme Cloud Ltd",
                "jurisdiction": "EU",
                "deal_value_usd": 30000,
                "requested_by": "tester",
                "contract_text_file": f"{CONTRACT_ID}.txt",
            }
        ),
        encoding="utf-8",
    )

    outcome = runner.run_contract(
        tmp_path / "contract.json",
        thread_id="thread-1",
        actor_id="tester",
        settings=settings,
        graph_factory=_faulty_factory(error),
        checkpointer_factory=lambda _s: InMemorySaver(serde=checkpoint_serde()),
        context_factory=lambda s: make_context(tmp_path, settings=s),
    )

    assert outcome.failure is not None
    assert (outcome.failure.stage, outcome.failure.error_code) == (stage, code)
