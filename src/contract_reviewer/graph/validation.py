from collections.abc import Callable, Mapping

from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ClauseExtractionOutput,
    CriticReview,
    ExtractedClause,
    PlaybookRule,
    PolicyViolation,
    RedlineDraftOutput,
    RedlineProposal,
    RuleAssessment,
    SourceSpan,
)

_CITATION = "citation_validation"
_OUTPUT = "output_validation"

# Error messages must never echo contract text: report ids and lengths only.
# Model-controlled identifiers are clamped before being echoed.
_ID_ECHO_LIMIT = 64


def _echo(value: str) -> str:
    text = " ".join(str(value).split())
    return text[:_ID_ECHO_LIMIT] if text else "<empty>"


def resolve_quote(canonical_text: str, quote: str) -> SourceSpan:
    if not quote:
        raise PipelineError(_CITATION, "EMPTY_QUOTE", "Quotation is empty.")
    start = canonical_text.find(quote)
    if start == -1:
        raise PipelineError(
            _CITATION,
            "CITATION_NOT_FOUND",
            f"Quotation ({len(quote)} chars) is not an exact substring of the contract text.",
        )
    return SourceSpan(start=start, end=start + len(quote))


def validate_extraction(
    output: ClauseExtractionOutput, canonical_text: str
) -> ClauseExtractionOutput:
    for index, clause in enumerate(output.clauses, start=1):
        if clause.clause_id is not None or clause.quote_span is not None:
            raise PipelineError(
                _CITATION,
                "MODEL_SUPPLIED_SPAN",
                f"Clause at position {index} carries a model-supplied clause_id or span.",
            )
    clauses = [
        clause.model_copy(
            update={
                "clause_id": f"CL-{index:03d}",
                "quote_span": resolve_quote(canonical_text, clause.verbatim_quote),
            }
        )
        for index, clause in enumerate(output.clauses, start=1)
    ]
    return output.model_copy(update={"clauses": clauses})


def validate_violations(
    violations: list[PolicyViolation],
    catalog: Mapping[tuple[str, str], PlaybookRule],
    canonical_text: str,
) -> list[PolicyViolation]:
    return [_validate_violation(v, catalog, canonical_text) for v in violations]


def _validate_violation(
    violation: PolicyViolation,
    catalog: Mapping[tuple[str, str], PlaybookRule],
    canonical_text: str,
) -> PolicyViolation:
    key = (violation.rule_id, violation.rule_version)
    rule = catalog.get(key)
    if rule is None:
        raise PipelineError(
            _OUTPUT,
            "UNKNOWN_RULE",
            f"Violation references unknown rule {_echo(key[0])} v{_echo(key[1])}.",
        )
    if violation.quote_span is not None:
        raise PipelineError(
            _CITATION,
            "MODEL_SUPPLIED_SPAN",
            f"Violation for {_echo(key[0])} carries a model-supplied span.",
        )
    span: SourceSpan | None = None
    if violation.finding_type == "MISSING_CLAUSE":
        if violation.section_ref != "NOT_PRESENT" or violation.verbatim_quote != "":
            raise PipelineError(
                _OUTPUT,
                "INVALID_VIOLATION",
                f"MISSING_CLAUSE violation for {_echo(key[0])} must use NOT_PRESENT and no quote.",
            )
    else:
        if not violation.verbatim_quote:
            raise PipelineError(
                _OUTPUT,
                "INVALID_VIOLATION",
                f"PRESENT_CLAUSE violation for {_echo(key[0])} requires a verbatim quote.",
            )
        span = _resolve_for(_echo(key[0]), canonical_text, violation.verbatim_quote)
    return violation.model_copy(
        update={
            "clause_type": rule.clause_type,
            "severity": rule.severity,
            "non_overridable": rule.non_overridable,
            "quote_span": span,
        }
    )


def _resolve_for(owner: str, canonical_text: str, quote: str) -> SourceSpan:
    try:
        return resolve_quote(canonical_text, quote)
    except PipelineError as exc:
        raise PipelineError(
            exc.stage, exc.error_code, f"{exc.safe_message} (item: {_echo(owner)})"
        ) from None


def validate_assessments(
    assessments: list[RuleAssessment],
    applicable_rules: list[PlaybookRule],
    extracted: list[ExtractedClause],
) -> list[RuleAssessment]:
    rules = _index_rules(applicable_rules)
    by_id = _index_extracted(extracted)
    seen: set[tuple[str, str]] = set()
    for assessment in assessments:
        key = (assessment.rule_id, assessment.rule_version)
        if key not in rules or key in seen:
            raise PipelineError(
                _OUTPUT,
                "ASSESSMENT_COVERAGE_MISMATCH",
                f"Assessment for {_echo(key[0])} v{_echo(key[1])} is unexpected or duplicated.",
            )
        seen.add(key)
    missing = sorted(set(rules) - seen)
    if missing:
        raise PipelineError(
            _OUTPUT,
            "ASSESSMENT_COVERAGE_MISMATCH",
            "Missing assessments for: "
            + ", ".join(f"{_echo(rid)} v{_echo(ver)}" for rid, ver in missing),
        )

    result: list[RuleAssessment] = []
    for assessment in assessments:
        rule = rules[(assessment.rule_id, assessment.rule_version)]
        if assessment.disposition == "PASS":
            result.append(_validate_pass(assessment, rule, by_id))
        elif assessment.disposition == "UNCERTAIN" and not assessment.rationale.strip():
            raise PipelineError(
                _OUTPUT,
                "UNCERTAIN_WITHOUT_RATIONALE",
                f"UNCERTAIN assessment for {_echo(rule.rule_id)} requires a rationale.",
            )
        else:
            evidence = _canonical_evidence(assessment, rule, by_id)
            result.append(assessment.model_copy(deep=True, update={"evidence": evidence}))
    return result


def _index_rules(
    applicable_rules: list[PlaybookRule],
) -> dict[tuple[str, str], PlaybookRule]:
    rules: dict[tuple[str, str], PlaybookRule] = {}
    for rule in applicable_rules:
        key = (rule.rule_id, rule.rule_version)
        if key in rules:
            raise PipelineError(
                _OUTPUT,
                "ASSESSMENT_COVERAGE_MISMATCH",
                f"Duplicate applicable rule {_echo(key[0])} v{_echo(key[1])}.",
            )
        rules[key] = rule
    return rules


def _index_extracted(extracted: list[ExtractedClause]) -> dict[str, ExtractedClause]:
    by_id: dict[str, ExtractedClause] = {}
    for clause in extracted:
        if clause.clause_id is None:
            continue
        if clause.clause_id in by_id:
            raise PipelineError(
                _OUTPUT,
                "INVALID_EVIDENCE",
                f"Duplicate extracted clause id {_echo(clause.clause_id)}.",
            )
        by_id[clause.clause_id] = clause
    return by_id


def _match_evidence(
    assessment: RuleAssessment,
    by_id: Mapping[str, ExtractedClause],
    reject: Callable[[], PipelineError],
) -> list[ExtractedClause]:
    """Replace cited evidence with canonical copies of the validated extraction."""
    evidence: list[ExtractedClause] = []
    for cited in assessment.evidence:
        actual = by_id.get(cited.clause_id) if cited.clause_id is not None else None
        if (
            actual is None
            or actual.quote_span is None
            or actual.verbatim_quote != cited.verbatim_quote
        ):
            raise reject()
        evidence.append(actual.model_copy(deep=True))
    return evidence


def _canonical_evidence(
    assessment: RuleAssessment,
    rule: PlaybookRule,
    by_id: Mapping[str, ExtractedClause],
) -> list[ExtractedClause]:
    def reject() -> PipelineError:
        return PipelineError(
            _OUTPUT,
            "INVALID_EVIDENCE",
            f"Assessment for {_echo(rule.rule_id)} v{_echo(rule.rule_version)} cites "
            f"{len(assessment.evidence)} evidence item(s) that do not match an extracted clause.",
        )

    return _match_evidence(assessment, by_id, reject)


def _validate_pass(
    assessment: RuleAssessment,
    rule: PlaybookRule,
    by_id: Mapping[str, ExtractedClause],
) -> RuleAssessment:
    def fail(reason: str) -> PipelineError:
        return PipelineError(
            _OUTPUT,
            "PASS_WITHOUT_EVIDENCE",
            f"PASS for {_echo(rule.rule_id)} v{_echo(rule.rule_version)}: {reason}.",
        )

    if not assessment.evidence:
        raise fail("no evidence cited")
    evidence = _match_evidence(
        assessment, by_id, lambda: fail("evidence does not match an extracted clause")
    )
    if any(clause.clause_type != rule.clause_type for clause in evidence):
        raise fail("evidence is of a different clause category")
    return assessment.model_copy(deep=True, update={"evidence": evidence})


def validate_redlines(
    redlines: list[RedlineProposal],
    catalog: Mapping[tuple[str, str], PlaybookRule],
    canonical_text: str,
) -> list[RedlineProposal]:
    return [_validate_redline(r, catalog, canonical_text) for r in redlines]


def _redline_rule(catalog: Mapping[tuple[str, str], PlaybookRule], rule_id: str) -> PlaybookRule:
    # RedlineProposal carries no rule_version, so match on rule_id alone; more
    # than one catalog version for the same id is ambiguous and rejected.
    matches = [rule for (rid, _), rule in catalog.items() if rid == rule_id]
    if len(matches) != 1:
        raise PipelineError(
            _OUTPUT,
            "UNKNOWN_RULE",
            f"Redline references unknown or ambiguous rule {_echo(rule_id)}.",
        )
    return matches[0]


def _validate_redline(
    redline: RedlineProposal,
    catalog: Mapping[tuple[str, str], PlaybookRule],
    canonical_text: str,
) -> RedlineProposal:
    rule = _redline_rule(catalog, redline.rule_id)
    if redline.original_span is not None:
        raise PipelineError(
            _CITATION,
            "MODEL_SUPPLIED_SPAN",
            f"Redline for {_echo(redline.rule_id)} carries a model-supplied span.",
        )
    if redline.change_type == "INSERT":
        if redline.original_text != "":
            raise PipelineError(
                _OUTPUT,
                "INVALID_REDLINE",
                f"INSERT redline for {_echo(redline.rule_id)} must have empty original_text.",
            )
        return redline.model_copy(update={"clause_type": rule.clause_type})
    if not redline.original_text:
        raise PipelineError(
            _OUTPUT,
            "INVALID_REDLINE",
            f"REPLACE redline for {_echo(redline.rule_id)} requires original_text.",
        )
    span = _resolve_for(_echo(redline.rule_id), canonical_text, redline.original_text)
    return redline.model_copy(update={"clause_type": rule.clause_type, "original_span": span})


def check_violation_assessment_consistency(
    violations: list[PolicyViolation], assessments: list[RuleAssessment]
) -> None:
    present = {
        (v.rule_id, v.rule_version) for v in violations if v.finding_type == "PRESENT_CLAUSE"
    }
    missing = {
        (v.rule_id, v.rule_version) for v in violations if v.finding_type == "MISSING_CLAUSE"
    }
    by_key = {(a.rule_id, a.rule_version): a.disposition for a in assessments}
    for key in sorted((present | missing) - by_key.keys()):
        raise _mismatch(key, "has a violation but no assessment")
    for key, disposition in sorted(by_key.items()):
        if (disposition == "VIOLATION") != (key in present) or (disposition == "MISSING") != (
            key in missing
        ):
            raise _mismatch(key, f"is {disposition} but its violations do not match")


def _mismatch(key: tuple[str, str], reason: str) -> PipelineError:
    return PipelineError(
        _OUTPUT,
        "VIOLATION_ASSESSMENT_MISMATCH",
        f"Rule {_echo(key[0])} v{_echo(key[1])} {reason}.",
    )


def validate_redline_draft(
    draft: RedlineDraftOutput,
    violations: list[PolicyViolation],
    applicable_rules: list[PlaybookRule],
    canonical_text: str,
) -> list[RedlineProposal]:
    rules = _index_rules(applicable_rules)
    catalog: dict[tuple[str, str], PlaybookRule] = {}
    for violation in violations:
        key = (violation.rule_id, violation.rule_version)
        if key not in rules:
            raise PipelineError(
                _OUTPUT,
                "UNKNOWN_RULE",
                f"Violation references unknown rule {_echo(key[0])} v{_echo(key[1])}.",
            )
        catalog[key] = rules[key]

    redlines = validate_redlines(draft.redlines, catalog, canonical_text)

    violated = {rule_id for rule_id, _ in catalog}
    covered = {redline.rule_id for redline in redlines}
    uncovered = sorted(violated - covered)
    if uncovered:
        raise PipelineError(
            _OUTPUT,
            "REDLINE_COVERAGE_MISMATCH",
            "Missing redlines for: " + ", ".join(_echo(rule_id) for rule_id in uncovered),
        )
    present = {v.rule_id for v in violations if v.finding_type == "PRESENT_CLAUSE"}
    for redline in redlines:
        if redline.rule_id not in present and redline.change_type != "INSERT":
            raise PipelineError(
                _OUTPUT,
                "REDLINE_COVERAGE_MISMATCH",
                f"Redline for {_echo(redline.rule_id)} addresses a missing clause "
                "and must be an INSERT.",
            )
    return redlines


def validate_critic_review(review: CriticReview, violations: list[PolicyViolation]) -> bool:
    violated = {v.rule_id for v in violations}
    for rule_id in review.unresolved_rule_ids:
        if rule_id not in violated:
            raise PipelineError(
                _OUTPUT,
                "UNKNOWN_RULE",
                f"Critic cites unresolved rule {_echo(rule_id)} that is not violated.",
            )
    return review.approved and not review.unresolved_rule_ids
