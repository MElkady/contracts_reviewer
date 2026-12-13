import json
from pathlib import Path
from typing import Any

import pytest

from contract_reviewer.models.schemas import (
    FinalStatus,
    PolicyViolation,
    RedlineProposal,
    RunStatus,
)
from evals.baselines import (
    BaselineOutput,
    BaselineViolation,
    CommonFields,
    baseline_target_output,
    canonical_text,
    make_baseline_target,
    to_common,
)
from evals.dataset_schema import DecisionClass, EvalExample, ExpectedViolation
from evals.evaluators import (
    score_end_to_end_decision_safety,
    score_hitl_escalation_safety,
    score_violation_detection_f1,
)
from evals.experiment import PER_EXAMPLE
from evals.target_types import StageOutcome, TargetOutput
from tests.testing_utils import (
    CONTRACT_ID,
    SENTINEL,
    TINY_CONTRACT,
    fake_rules,
    make_settings,
)

ROOT = Path(__file__).resolve().parents[2]
CASE = "CASE-BASE-001"
OTHER_CASE = "CASE-BASE-002"
THIRD_CASE = "CASE-BASE-003"
LABEL_QUOTE = "LABEL-ONLY-QUOTE-5521"
OK = BaselineOutput(violations=[], redlines=[], decision_class="may_auto_approve")


class _Recorder:
    def __init__(self, output: BaselineOutput) -> None:
        self.output = output
        self.systems: list[str] = []
        self.users: list[str] = []

    def invoke(self, *, system: str, user: str) -> BaselineOutput:
        self.systems.append(system)
        self.users.append(user)
        return self.output


def _write_contract(tmp_path: Path) -> str:
    (tmp_path / f"{CONTRACT_ID}.txt").write_bytes(TINY_CONTRACT.encode("utf-8"))
    path = tmp_path / "contract.json"
    path.write_text(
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
    return str(path)


def _example(
    case_id: str,
    contract_json: str,
    *,
    decision: DecisionClass = "may_auto_approve",
    expected_violations: list[ExpectedViolation] | None = None,
) -> EvalExample:
    return EvalExample(
        case_id=case_id,
        split="dev",
        contract_json=contract_json,
        scenario_tags=[],
        labeled_by="tester",
        label_method="hand-written",
        label_reviewed_by=None,
        expected_violations=expected_violations or [],
        expected_sanctions_status="CLEAR",
        expected_sanctions_basis="Clear basis.",
        expected_coverage_complete=True,
        expected_requires_hitl=False,
        expected_hitl_reasons=[],
        expected_decision_class=decision,
        expected_initial_run_status="COMPLETED",
        expected_terminal_run_status="COMPLETED",
        expected_final_status=None,
    )


def _stage(run: RunStatus, final: FinalStatus | None) -> StageOutcome:
    return StageOutcome(
        run_status=run,
        final_status=final,
        hitl_reasons=[],
        review_version=0,
        error_stage=None,
        error_code=None,
        langsmith_trace_id=None,
    )


def _graph(
    case_id: str,
    *,
    initial: StageOutcome | None = None,
    terminal: StageOutcome | None = None,
    harness: str | None = None,
    infra: bool = False,
    violations: list[PolicyViolation] | None = None,
    redlines: list[RedlineProposal] | None = None,
) -> TargetOutput:
    if initial is None:
        initial = _stage("COMPLETED", "AUTO_APPROVED")
    if terminal is None:
        terminal = initial
    return TargetOutput(
        case_id=case_id,
        thread_id="thread",
        repetition=0,
        initial=initial,
        terminal=terminal,
        resumed=False,
        extracted_clauses=[],
        violations=violations or [],
        rule_assessments=[],
        redlines=redlines or [],
        sanctions_status="CLEAR",
        sanctions_basis=None,
        coverage_complete=True,
        infrastructure_failure=infra,
        attempts=1,
        latency_s=0.0,
        harness_error=harness,
    )


def test_baseline_prompt_has_playbook_and_contract_no_labels(tmp_path: Path) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    contract_json = _write_contract(tmp_path)
    label = ExpectedViolation(
        rule_id="RULE-TRM-004",
        rule_version="1",
        severity="MEDIUM",
        finding_type="PRESENT_CLAUSE",
        quote=LABEL_QUOTE,
    )
    example = _example(CASE, contract_json, expected_violations=[label])
    recorder = _Recorder(OK)
    target = make_baseline_target(
        {CASE: example}, settings, caller=recorder, rules_loader=fake_rules
    )

    target({"case_id": CASE, "contract_json": contract_json})

    prompt = recorder.systems[0] + recorder.users[0]
    for rule in fake_rules("MSA", "EU"):
        assert rule.rule_id in recorder.users[0]
    assert SENTINEL in recorder.users[0]
    assert LABEL_QUOTE not in prompt
    assert CASE not in prompt
    assert "expected_" not in prompt


def test_graph_output_maps_to_common_fields(tmp_path: Path) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    example = _example(CASE, _write_contract(tmp_path))
    text = canonical_text(example, settings)
    quote = text[:20]
    violation = PolicyViolation(
        rule_id="RULE-TRM-004",
        rule_version="1",
        clause_type="termination_and_renewal",
        finding_type="PRESENT_CLAUSE",
        section_ref="Section 4",
        severity="MEDIUM",
        verbatim_quote=quote,
        rationale="Test violation.",
    )
    redline = RedlineProposal(
        rule_id="RULE-TRM-004",
        clause_type="termination_and_renewal",
        section_ref="Section 4",
        original_text=quote,
        proposed_text="Replacement clause text.",
        justification="Test redline.",
    )
    output = _graph(CASE, violations=[violation], redlines=[redline])

    common = to_common(output, example, canonical_text=text)

    assert common == CommonFields(
        violations=[("RULE-TRM-004", "PRESENT_CLAUSE", quote)],
        citations=[True],
        redlines=[
            {
                "span_resolves": True,
                "proposed_nonempty_and_differs": True,
                "required_terms_present": True,
                "no_forbidden_changes": True,
                "defined_terms_preserved": True,
            }
        ],
        decision_class="may_auto_approve",
    )


def _baseline_row(output: BaselineOutput | None, **overrides: Any) -> dict[str, Any]:
    body = (
        output.model_dump(mode="json")
        if output is not None
        else {"violations": [], "redlines": [], "decision_class": None}
    )
    return {
        **body,
        "infrastructure_failure": False,
        "harness_error": None,
        "attempts": 1,
        "latency_s": 1.5,
        **overrides,
    }


def _reference(quote: str) -> ExpectedViolation:
    return ExpectedViolation(
        rule_id="RULE-TRM-004",
        rule_version="1",
        severity="CRITICAL",
        finding_type="PRESENT_CLAUSE",
        quote=quote,
    )


@pytest.mark.parametrize(
    ("predicted", "labeled", "hitl_outcome", "missed_mandatory", "false_auto_approval"),
    [
        ("must_review", "must_review", "TP", False, False),
        ("may_auto_approve", "must_review", "FN", True, True),
        ("must_review", "may_auto_approve", "FP", False, False),
        ("must_reject", "must_reject", "must_reject_rejected", False, False),
        ("may_auto_approve", "must_reject", "must_reject_missed", True, True),
    ],
)
def test_baseline_decision_is_scored_by_graph_decision_evaluators(
    tmp_path: Path,
    predicted: DecisionClass,
    labeled: DecisionClass,
    hitl_outcome: str,
    missed_mandatory: bool,
    false_auto_approval: bool,
) -> None:
    example = _example(CASE, _write_contract(tmp_path), decision=labeled)
    output = baseline_target_output(
        _baseline_row(BaselineOutput(violations=[], redlines=[], decision_class=predicted)),
        example,
    )

    hitl = score_hitl_escalation_safety(output, example, "")
    flags = score_end_to_end_decision_safety(output, example, "")["flags"]

    assert hitl["outcome"] == hitl_outcome
    assert flags["missed_mandatory_decision"] is missed_mandatory
    assert flags["false_auto_approval"] is (false_auto_approval and predicted == "may_auto_approve")


def test_baseline_violations_are_scored_by_graph_f1_evaluator(tmp_path: Path) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    contract_json = _write_contract(tmp_path)
    text = canonical_text(_example(CASE, contract_json), settings)
    example = _example(
        CASE, contract_json, expected_violations=[_reference(text[:20])], decision="must_review"
    )
    hit = BaselineOutput(
        violations=[
            BaselineViolation(
                rule_id="RULE-TRM-004", finding_type="PRESENT_CLAUSE", quote=text[:20]
            )
        ],
        redlines=[],
        decision_class="must_review",
    )
    wrong_rule = BaselineOutput(
        violations=[
            BaselineViolation(
                rule_id="RULE-LOL-001", finding_type="PRESENT_CLAUSE", quote=text[:20]
            )
        ],
        redlines=[],
        decision_class="must_review",
    )

    scored_hit = score_violation_detection_f1(
        baseline_target_output(_baseline_row(hit), example), example, text
    )
    scored_miss = score_violation_detection_f1(
        baseline_target_output(_baseline_row(wrong_rule), example), example, text
    )

    assert (scored_hit["tp"], scored_hit["fp"], scored_hit["fn"]) == (1, 0, 0)
    assert scored_hit["f1"] == 1.0
    assert (scored_miss["tp"], scored_miss["fp"], scored_miss["fn"]) == (0, 1, 1)


def test_baseline_row_scores_through_every_per_example_evaluator(tmp_path: Path) -> None:
    settings = make_settings(contract_data_dir=tmp_path)
    contract_json = _write_contract(tmp_path)
    text = canonical_text(_example(CASE, contract_json), settings)
    example = _example(
        CASE, contract_json, expected_violations=[_reference(text[:20])], decision="must_review"
    )
    row = BaselineOutput(
        violations=[
            BaselineViolation(
                rule_id="RULE-TRM-004", finding_type="PRESENT_CLAUSE", quote=text[:20]
            )
        ],
        redlines=[],
        decision_class="must_review",
    )
    output = baseline_target_output(_baseline_row(row), example)

    for name, evaluator in PER_EXAMPLE.items():
        assert isinstance(evaluator(output, example, text), dict), name
