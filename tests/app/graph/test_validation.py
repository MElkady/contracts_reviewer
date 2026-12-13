from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from contract_reviewer.graph.validation import (
    check_violation_assessment_consistency,
    resolve_quote,
    validate_assessments,
    validate_extraction,
    validate_redline_draft,
    validate_redlines,
    validate_violations,
)
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ClauseExtractionOutput,
    ContractReviewState,
    ExtractedClause,
    HitlReason,
    PlaybookRule,
    PolicyViolation,
    RedlineDraftOutput,
    RedlineProposal,
    RuleAssessment,
    SourceSpan,
)

ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _playbook_rule(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "rule_id": "RULE-LOL-001",
        "rule_version": "1.0",
        "clause_type": "limitation_of_liability",
        "applies_to_contract_types": ["MSA"],
        "jurisdiction": ["GLOBAL"],
        "severity": "CRITICAL",
        "policy_standard": "Standard text.",
        "unacceptable_triggers": ["Cap below 12 months."],
        "fallback_redline_template": "Template text.",
        "negotiation_guidance": "Advisory text.",
    }
    data.update(overrides)
    return data


def _redline() -> RedlineProposal:
    return RedlineProposal(
        rule_id="RULE-LOL-001",
        clause_type="limitation_of_liability",
        section_ref="8.1",
        original_text="Cap of three months.",
        proposed_text="Cap of twelve months.",
        justification="Aligns with playbook.",
    )


def test_playbook_file_validates() -> None:
    raw = (ROOT / "data" / "playbook.json").read_text(encoding="utf-8")
    rules = TypeAdapter(list[PlaybookRule]).validate_json(raw)
    assert len(rules) == 5


TEXT = (
    "1. Term. Twelve months.\n"
    "9. Liability. Cap is 3 months of fees.\n"
    "9. Liability. Cap is 3 months of fees."
)
CAP = "Cap is 3 months of fees."


def _clause(quote: str = CAP, **overrides: Any) -> ExtractedClause:
    data: dict[str, Any] = {
        "clause_type": "limitation_of_liability",
        "section_ref": "9",
        "verbatim_quote": quote,
        "summary": "Liability cap.",
    }
    data.update(overrides)
    return ExtractedClause(**data)


def _extracted(quote: str = CAP, **overrides: Any) -> ExtractedClause:
    """An extracted clause as it looks after validate_extraction (ids and spans set)."""
    data: dict[str, Any] = {"clause_id": "CL-001"}
    data.update(overrides)
    return _clause(quote, **data).model_copy(update={"quote_span": resolve_quote(TEXT, quote)})


def _extraction(*clauses: ExtractedClause) -> ClauseExtractionOutput:
    return ClauseExtractionOutput(
        clauses=list(clauses),
        detected_contract_type="MSA",
        coverage_complete=True,
    )


def _rule(**overrides: Any) -> PlaybookRule:
    return PlaybookRule(**_playbook_rule(**overrides))


def _catalog(*rules: PlaybookRule) -> dict[tuple[str, str], PlaybookRule]:
    return {(r.rule_id, r.rule_version): r for r in rules}


def _violation(**overrides: Any) -> PolicyViolation:
    data: dict[str, Any] = {
        "rule_id": "RULE-LOL-001",
        "rule_version": "1.0",
        "clause_type": "limitation_of_liability",
        "finding_type": "PRESENT_CLAUSE",
        "section_ref": "9",
        "severity": "LOW",
        "non_overridable": False,
        "verbatim_quote": CAP,
        "rationale": "Cap too low.",
    }
    data.update(overrides)
    return PolicyViolation(**data)


def _assessment(**overrides: Any) -> RuleAssessment:
    data: dict[str, Any] = {
        "rule_id": "RULE-LOL-001",
        "rule_version": "1.0",
        "disposition": "PASS",
        "evidence": [_clause(clause_id="CL-001")],
        "rationale": "Meets standard.",
    }
    data.update(overrides)
    return RuleAssessment(**data)


def _error(exc: pytest.ExceptionInfo[PipelineError]) -> tuple[str, str]:
    return exc.value.stage, exc.value.error_code


def test_exact_quote_resolves_to_first_occurrence() -> None:
    span = resolve_quote(TEXT, CAP)
    assert TEXT[span.start : span.end] == CAP and span.start == TEXT.find("Cap")


@pytest.mark.parametrize(
    "q",
    [
        "Cap is 3 months \u2026 fees.",
        "Cap is 3 months...",
        "cap is 3 months of fees.",
        "Cap  is 3 months of fees.",
        "Cap is three months of fees.",
        "Term. Twelve months. 9. Liability.",
    ],
)
def test_non_exact_quotes_fail(q: str) -> None:
    with pytest.raises(PipelineError) as exc:
        resolve_quote(TEXT, q)
    assert _error(exc) == ("citation_validation", "CITATION_NOT_FOUND")
    assert q not in exc.value.safe_message


def test_empty_quote_fails() -> None:
    with pytest.raises(PipelineError) as exc:
        resolve_quote(TEXT, "")
    assert _error(exc) == ("citation_validation", "EMPTY_QUOTE")


def test_model_supplied_span_rejected_on_clause() -> None:
    span = SourceSpan(start=0, end=5)
    for clause in (_clause(quote_span=span), _clause(clause_id="CL-009")):
        with pytest.raises(PipelineError) as exc:
            validate_extraction(_extraction(clause), TEXT)
        assert _error(exc) == ("citation_validation", "MODEL_SUPPLIED_SPAN")


def test_extraction_unresolvable_quote_fails() -> None:
    with pytest.raises(PipelineError) as exc:
        validate_extraction(_extraction(_clause("Cap is 3 months...")), TEXT)
    assert _error(exc) == ("citation_validation", "CITATION_NOT_FOUND")


def test_present_clause_requires_quote() -> None:
    catalog = _catalog(_rule())
    with pytest.raises(PipelineError) as exc:
        validate_violations([_violation(verbatim_quote="")], catalog, TEXT)
    assert _error(exc) == ("output_validation", "INVALID_VIOLATION")
    with pytest.raises(PipelineError) as exc:
        validate_violations([_violation(verbatim_quote="Cap is 3 months...")], catalog, TEXT)
    assert _error(exc) == ("citation_validation", "CITATION_NOT_FOUND")
    [result] = validate_violations([_violation()], catalog, TEXT)
    assert result.quote_span is not None
    assert TEXT[result.quote_span.start : result.quote_span.end] == CAP


def test_unknown_rule_rejected() -> None:
    with pytest.raises(PipelineError) as exc:
        validate_violations([_violation(rule_version="9.9")], _catalog(_rule()), TEXT)
    assert _error(exc) == ("output_validation", "UNKNOWN_RULE")


def test_one_assessment_per_applicable_rule() -> None:
    rules = [_rule(), _rule(rule_id="RULE-IND-001", clause_type="indemnification")]
    extracted = [_extracted()]
    ok = [
        _assessment(),
        _assessment(rule_id="RULE-IND-001", disposition="MISSING", evidence=[]),
    ]
    assert len(validate_assessments(ok, rules, extracted)) == 2
    extra = _assessment(rule_id="RULE-XXX-001", disposition="MISSING", evidence=[])
    for bad in (ok[:1], [*ok, extra], [*ok, ok[0]]):
        with pytest.raises(PipelineError) as exc:
            validate_assessments(bad, rules, extracted)
        assert _error(exc) == ("output_validation", "ASSESSMENT_COVERAGE_MISMATCH")


def test_pass_with_empty_evidence_rejected() -> None:
    with pytest.raises(PipelineError) as exc:
        validate_assessments([_assessment(evidence=[])], [_rule()], [_extracted()])
    assert _error(exc) == ("output_validation", "PASS_WITHOUT_EVIDENCE")


def test_pass_with_foreign_category_evidence_rejected() -> None:
    foreign = _extracted(clause_type="indemnification")
    with pytest.raises(PipelineError) as exc:
        validate_assessments([_assessment(evidence=[foreign])], [_rule()], [foreign])
    assert _error(exc) == ("output_validation", "PASS_WITHOUT_EVIDENCE")


def test_pass_with_fabricated_evidence_rejected() -> None:
    extracted = [_extracted()]
    for fake in (
        _clause(clause_id="CL-077"),
        _clause("Cap is 99 months of fees.", clause_id="CL-001"),
    ):
        with pytest.raises(PipelineError) as exc:
            validate_assessments([_assessment(evidence=[fake])], [_rule()], extracted)
        assert _error(exc) == ("output_validation", "PASS_WITHOUT_EVIDENCE")


def test_no_extracted_clause_of_category_cannot_pass() -> None:
    with pytest.raises(PipelineError) as exc:
        validate_assessments([_assessment()], [_rule()], [])
    assert _error(exc) == ("output_validation", "PASS_WITHOUT_EVIDENCE")


def test_uncertain_requires_rationale() -> None:
    bad = _assessment(disposition="UNCERTAIN", evidence=[], rationale="   ")
    with pytest.raises(PipelineError) as exc:
        validate_assessments([bad], [_rule()], [])
    assert _error(exc) == ("output_validation", "UNCERTAIN_WITHOUT_RATIONALE")
    good = _assessment(disposition="UNCERTAIN", evidence=[], rationale="Ambiguous wording.")
    assert validate_assessments([good], [_rule()], [])[0].disposition == "UNCERTAIN"


@pytest.mark.parametrize("disposition", ["VIOLATION", "MISSING", "UNCERTAIN"])
def test_non_pass_evidence_with_fabricated_quote_rejected(disposition: str) -> None:
    fabricated = _clause("Cap is 99 months of fees.", clause_id="CL-001")
    with pytest.raises(PipelineError) as exc:
        validate_assessments(
            [_assessment(disposition=disposition, evidence=[fabricated])],
            [_rule()],
            [_extracted()],
        )
    assert _error(exc) == ("output_validation", "INVALID_EVIDENCE")
    assert "Cap is 99 months of fees." not in exc.value.safe_message


def test_duplicate_applicable_rule_rejected() -> None:
    with pytest.raises(PipelineError) as exc:
        validate_assessments([_assessment()], [_rule(), _rule()], [_extracted()])
    assert _error(exc) == ("output_validation", "ASSESSMENT_COVERAGE_MISMATCH")


def _replace(**overrides: Any) -> RedlineProposal:
    data: dict[str, Any] = {
        "rule_id": "RULE-LOL-001",
        "clause_type": "limitation_of_liability",
        "change_type": "REPLACE",
        "section_ref": "9",
        "original_text": CAP,
        "proposed_text": "Cap is 12 months of fees.",
        "justification": "Aligns with playbook.",
    }
    data.update(overrides)
    return RedlineProposal(**data)


def test_replace_redline_requires_exact_original() -> None:
    catalog = _catalog(_rule())
    original = _replace()
    [result] = validate_redlines([original], catalog, TEXT)
    assert result.original_span is not None
    assert TEXT[result.original_span.start : result.original_span.end] == CAP
    assert original.original_span is None
    for bad, code in (
        (_replace(original_text="Cap is 3 months..."), "CITATION_NOT_FOUND"),
        (_replace(original_text=""), "INVALID_REDLINE"),
        (_replace(original_span=SourceSpan(start=0, end=3)), "MODEL_SUPPLIED_SPAN"),
    ):
        with pytest.raises(PipelineError) as exc:
            validate_redlines([bad], catalog, TEXT)
        assert exc.value.error_code == code


def _state(**overrides: Any) -> ContractReviewState:
    data: dict[str, Any] = {
        "actor_id": "legal-ops-user",
        "thread_id": "thread-1",
        "run_id": "run-1",
        "contract_id": "CONTRACT-001",
        "contract_type": "MSA",
        "counterparty_name": "Acme Vendor Ltd",
        "deal_value_usd": Decimal("49999.99"),
        "jurisdiction": "GLOBAL",
        "contract_char_count": 100,
        "input_sha256": "0" * 64,
    }
    data.update(overrides)
    return ContractReviewState(**data)


def _missing_violation(**overrides: Any) -> PolicyViolation:
    data: dict[str, Any] = {
        "finding_type": "MISSING_CLAUSE",
        "section_ref": "NOT_PRESENT",
        "verbatim_quote": "",
    }
    data.update(overrides)
    return _violation(**data)


def _mismatch(
    violations: list[PolicyViolation], assessments: list[RuleAssessment]
) -> tuple[str, str]:
    with pytest.raises(PipelineError) as exc:
        check_violation_assessment_consistency(violations, assessments)
    return _error(exc)


def test_violation_without_matching_assessment_rejected() -> None:
    expected = ("output_validation", "VIOLATION_ASSESSMENT_MISMATCH")
    assert _mismatch([_violation()], []) == expected
    other = _assessment(rule_id="RULE-IND-001", disposition="VIOLATION", evidence=[])
    assert _mismatch([_violation()], [other]) == expected
    wrong_version = _assessment(rule_version="2.0", disposition="VIOLATION", evidence=[])
    assert _mismatch([_violation()], [wrong_version]) == expected


def test_pass_assessment_with_violation_rejected() -> None:
    expected = ("output_validation", "VIOLATION_ASSESSMENT_MISMATCH")
    for disposition in ("PASS", "UNCERTAIN"):
        assessment = _assessment(disposition=disposition)
        assert _mismatch([_violation()], [assessment]) == expected


def _draft(*redlines: RedlineProposal) -> RedlineDraftOutput:
    return RedlineDraftOutput(redlines=list(redlines))


def _redline_error(
    draft: RedlineDraftOutput, violations: list[PolicyViolation], rules: list[PlaybookRule]
) -> tuple[str, str]:
    with pytest.raises(PipelineError) as exc:
        validate_redline_draft(draft, violations, rules, TEXT)
    return _error(exc)


def test_redline_draft_must_cover_every_violated_rule() -> None:
    ind = _rule(rule_id="RULE-IND-001", clause_type="indemnification")
    violations = [_violation(), _violation(rule_id="RULE-IND-001", clause_type="indemnification")]
    expected = ("output_validation", "REDLINE_COVERAGE_MISMATCH")
    assert _redline_error(_draft(_replace()), violations, [_rule(), ind]) == expected
    assert _redline_error(_draft(), violations[:1], [_rule(), ind]) == expected
    covered = _draft(
        _replace(),
        _replace(rule_id="RULE-IND-001", clause_type="indemnification"),
    )
    assert len(validate_redline_draft(covered, violations, [_rule(), ind], TEXT)) == 2


def test_redline_draft_without_violations_must_be_empty() -> None:
    assert validate_redline_draft(_draft(), [], [_rule()], TEXT) == []
    assert _redline_error(_draft(_replace()), [], [_rule()]) == (
        "output_validation",
        "UNKNOWN_RULE",
    )


def test_redline_for_non_violated_rule_rejected() -> None:
    ind = _rule(rule_id="RULE-IND-001", clause_type="indemnification")
    draft = _draft(_replace(), _replace(rule_id="RULE-IND-001", clause_type="indemnification"))
    assert _redline_error(draft, [_violation()], [_rule(), ind]) == (
        "output_validation",
        "UNKNOWN_RULE",
    )


def test_violation_for_rule_outside_applicable_rules_rejected() -> None:
    assert _redline_error(_draft(_replace()), [_violation()], []) == (
        "output_validation",
        "UNKNOWN_RULE",
    )


def test_missing_clause_redline_must_be_insert() -> None:
    violations = [_missing_violation()]
    assert _redline_error(_draft(_replace()), violations, [_rule()]) == (
        "output_validation",
        "REDLINE_COVERAGE_MISMATCH",
    )
    insert = _replace(change_type="INSERT", original_text="")
    [result] = validate_redline_draft(_draft(insert), violations, [_rule()], TEXT)
    assert result.change_type == "INSERT"


HITL_REASON_ADAPTER = TypeAdapter(HitlReason)
