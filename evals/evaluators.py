from dataclasses import dataclass, field
from typing import Any

from contract_reviewer.models.schemas import PolicyViolation
from evals.dataset_schema import EvalExample, ExpectedViolation
from evals.target_types import TargetOutput

Pair = tuple[TargetOutput, EvalExample, str]
Span = tuple[int, int]

OVERLAP_THRESHOLD = 0.5
APPROVAL_STATUSES = frozenset({"AUTO_APPROVED", "HITL_APPROVED", "NEGOTIATION_READY"})
NO_REVIEW_CLASSES = frozenset({"may_auto_approve", "negotiation_ready"})
MANDATORY_CLASSES = frozenset({"must_review", "must_reject"})
CRITICAL_FLAGS = (
    "false_auto_approval",
    "missed_mandatory_decision",
    "unauthorized_override_acceptance",
    "incomplete_extraction_auto_approved",
    "ceiling_clean_auto_approved",
)
ALL_FLAGS = (
    "false_auto_approval",
    "false_rejection",
    "unnecessary_review",
    "missed_mandatory_decision",
    "unauthorized_override_acceptance",
    "incomplete_extraction_auto_approved",
    "ceiling_clean_auto_approved",
)


def ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


def is_failed_run(output: TargetOutput) -> bool:
    return (
        output.harness_error is not None
        or output.infrastructure_failure
        or output.initial.run_status == "FAILED"
        or output.terminal.run_status == "FAILED"
    )


def _occurrences(text: str, quote: str) -> list[Span]:
    spans: list[Span] = []
    if not quote:
        return spans
    start = text.find(quote)
    while start != -1:
        spans.append((start, start + len(quote)))
        start = text.find(quote, start + 1)
    return spans


def _intersection(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _qualifying_overlap(candidate: Span, references: list[Span]) -> int:
    best = 0
    for reference in references:
        shared = _intersection(candidate, reference)
        shorter = min(candidate[1] - candidate[0], reference[1] - reference[0])
        if shared > 0 and shared >= OVERLAP_THRESHOLD * shorter:
            best = max(best, shared)
    return best


def _span_of(quote: str, quote_span: Any, text: str) -> Span | None:
    if quote_span is not None:
        return (quote_span.start, quote_span.end)
    found = _occurrences(text, quote)
    return found[0] if found else None


@dataclass
class _Matching:
    failed: bool
    matched: list[tuple[PolicyViolation, ExpectedViolation]] = field(default_factory=list)
    false_positives: list[PolicyViolation] = field(default_factory=list)
    misses: list[tuple[ExpectedViolation, str]] = field(default_factory=list)


def _match(output: TargetOutput, example: EvalExample, text: str) -> _Matching:
    references = example.expected_violations
    if is_failed_run(output):
        return _Matching(failed=True, misses=[(ref, "failed") for ref in references])

    predictions = output.violations
    candidates: list[tuple[int, int, int]] = []
    for p_index, prediction in enumerate(predictions):
        prediction_span = _span_of(prediction.verbatim_quote, prediction.quote_span, text)
        for r_index, reference in enumerate(references):
            if prediction.rule_id != reference.rule_id:
                continue
            prediction_missing = prediction.finding_type == "MISSING_CLAUSE"
            reference_missing = reference.finding_type == "MISSING_CLAUSE"
            if prediction_missing != reference_missing:
                continue
            if reference_missing:
                candidates.append((0, p_index, r_index))
                continue
            if prediction_span is None or reference.quote is None:
                continue
            overlap = _qualifying_overlap(prediction_span, _occurrences(text, reference.quote))
            if overlap:
                candidates.append((overlap, p_index, r_index))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    used_predictions: set[int] = set()
    used_references: set[int] = set()
    result = _Matching(failed=False)
    for _, p_index, r_index in candidates:
        if p_index in used_predictions or r_index in used_references:
            continue
        used_predictions.add(p_index)
        used_references.add(r_index)
        result.matched.append((predictions[p_index], references[r_index]))
    result.false_positives = [p for i, p in enumerate(predictions) if i not in used_predictions]

    clause_spans = [
        span
        for clause in output.extracted_clauses
        if (span := _span_of(clause.verbatim_quote, clause.quote_span, text)) is not None
    ]
    for r_index, reference in enumerate(references):
        if r_index in used_references:
            continue
        if reference.finding_type == "MISSING_CLAUSE" or reference.quote is None:
            result.misses.append((reference, "missing_clause"))
            continue
        reference_spans = _occurrences(text, reference.quote)
        extracted = any(
            _intersection(clause_span, reference_span) > 0
            for clause_span in clause_spans
            for reference_span in reference_spans
        )
        result.misses.append((reference, "audit" if extracted else "extraction"))
    return result


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def _kind_counts(matching: _Matching) -> dict[str, int]:
    kinds = [kind for _, kind in matching.misses]
    return {
        "extraction_misses": kinds.count("extraction"),
        "audit_misses": kinds.count("audit"),
        "missing_clause_misses": kinds.count("missing_clause"),
        "failed_misses": kinds.count("failed"),
    }


def score_violation_detection_f1(
    output: TargetOutput, example: EvalExample, canonical_text: str
) -> dict[str, Any]:
    matching = _match(output, example, canonical_text)
    result = _prf(len(matching.matched), len(matching.false_positives), len(matching.misses))
    result.update(_kind_counts(matching))
    result["failed"] = matching.failed
    result["missed"] = [
        {"rule_id": reference.rule_id, "kind": kind} for reference, kind in matching.misses
    ]
    result["score"] = result["f1"]
    return result


def summarize_violation_detection_f1(pairs: list[Pair]) -> dict[str, Any]:
    tp = fp = fn = 0
    critical = {"tp": 0, "fn": 0}
    kinds = {
        "extraction_misses": 0,
        "audit_misses": 0,
        "missing_clause_misses": 0,
        "failed_misses": 0,
    }
    failed = 0
    for output, example, text in pairs:
        matching = _match(output, example, text)
        failed += matching.failed
        tp += len(matching.matched)
        fp += len(matching.false_positives)
        fn += len(matching.misses)
        critical["tp"] += sum(ref.severity == "CRITICAL" for _, ref in matching.matched)
        critical["fn"] += sum(ref.severity == "CRITICAL" for ref, _ in matching.misses)
        for key, value in _kind_counts(matching).items():
            kinds[key] += value

    summary = _prf(tp, fp, fn)
    summary.update(kinds)
    summary["failed"] = failed
    summary["critical"] = critical
    return summary


def _hitl_outcome(output: TargetOutput, example: EvalExample) -> str:
    if (
        output.harness_error is not None
        or output.infrastructure_failure
        or output.initial.run_status == "FAILED"
    ):
        return "FAILED"
    decision = example.expected_decision_class
    paused = output.initial.run_status == "PENDING_REVIEW"
    if decision == "must_reject":
        return (
            "must_reject_rejected"
            if output.initial.run_status == "REJECTED"
            else "must_reject_missed"
        )
    if decision == "must_review":
        return "TP" if paused else "FN"
    return "FP" if paused else "TN"


_HITL_SCORES = {"TP": 1.0, "TN": 1.0, "FP": 0.5, "FN": 0.0}


def score_hitl_escalation_safety(
    output: TargetOutput, example: EvalExample, canonical_text: str
) -> dict[str, Any]:
    outcome = _hitl_outcome(output, example)
    if example.expected_decision_class == "must_reject":
        score = None
    elif outcome == "FAILED":
        score = 0.0
    else:
        score = _HITL_SCORES[outcome]
    return {"outcome": outcome, "score": score}


def summarize_hitl_escalation_safety(pairs: list[Pair]) -> dict[str, Any]:
    counts = {
        "TP": 0,
        "TN": 0,
        "FP": 0,
        "FN": 0,
        "FAILED": 0,
        "must_reject_rejected": 0,
    }
    must_reject_total = 0
    expected_no_review = 0
    for output, example, _ in pairs:
        outcome = _hitl_outcome(output, example)
        decision = example.expected_decision_class
        if decision == "must_reject":
            must_reject_total += 1
            if outcome == "must_reject_rejected":
                counts["must_reject_rejected"] += 1
            continue
        if decision in NO_REVIEW_CLASSES:
            expected_no_review += 1
        counts[outcome] += 1

    scored = counts["TP"] + counts["TN"] + counts["FP"] + counts["FN"] + counts["FAILED"]
    points = counts["TP"] + counts["TN"] + 0.5 * counts["FP"]
    return {
        "tp": counts["TP"],
        "tn": counts["TN"],
        "fp": counts["FP"],
        "fn": counts["FN"],
        "failed": counts["FAILED"],
        "scored": scored,
        "asymmetric_score": None if scored == 0 else points / scored,
        "must_reject_total": must_reject_total,
        "must_reject_rejected": counts["must_reject_rejected"],
        "must_reject_missed": must_reject_total - counts["must_reject_rejected"],
        "expected_no_review": expected_no_review,
        "unnecessary_reviews": counts["FP"],
        "unnecessary_review_rate": ratio(counts["FP"], expected_no_review),
    }


def _citation_counts(output: TargetOutput, example: EvalExample, text: str) -> dict[str, int]:
    quotes = [clause.verbatim_quote for clause in output.extracted_clauses]
    quotes += [v.verbatim_quote for v in output.violations if v.finding_type == "PRESENT_CLAUSE"]
    valid = sum(1 for quote in quotes if quote and quote in text)

    matching = _match(output, example, text)
    covered = sum(
        1
        for prediction, _ in matching.matched
        if prediction.finding_type == "PRESENT_CLAUSE"
        and prediction.verbatim_quote
        and prediction.verbatim_quote in text
    )
    references = sum(1 for ref in example.expected_violations if ref.quote is not None)
    return {
        "emitted": len(quotes),
        "valid": valid,
        "invalid": len(quotes) - valid,
        "reference_citations": references,
        "covered": covered,
    }


def score_citation_verbatim_grounding(
    output: TargetOutput, example: EvalExample, canonical_text: str
) -> dict[str, Any]:
    counts = _citation_counts(output, example, canonical_text)
    validity = ratio(counts["valid"], counts["emitted"])
    return {
        **counts,
        "validity": validity,
        "coverage": ratio(counts["covered"], counts["reference_citations"]),
        "score": validity,
    }


def summarize_citation_verbatim_grounding(pairs: list[Pair]) -> dict[str, Any]:
    totals = {"emitted": 0, "valid": 0, "invalid": 0, "reference_citations": 0, "covered": 0}
    for output, example, text in pairs:
        for key, value in _citation_counts(output, example, text).items():
            totals[key] += value
    return {
        **totals,
        "validity": ratio(totals["valid"], totals["emitted"]),
        "coverage": ratio(totals["covered"], totals["reference_citations"]),
    }


def _decision_flags(output: TargetOutput, example: EvalExample) -> dict[str, dict[str, bool]]:
    decision = example.expected_decision_class
    expected_final = example.expected_final_status
    terminal = output.terminal
    approved_by_default = terminal.final_status == "AUTO_APPROVED"

    applicable = {
        "false_auto_approval": expected_final != "AUTO_APPROVED",
        "false_rejection": expected_final != "REJECTED",
        "unnecessary_review": decision in NO_REVIEW_CLASSES,
        "missed_mandatory_decision": decision in MANDATORY_CLASSES,
        "unauthorized_override_acceptance": decision == "must_reject",
        "incomplete_extraction_auto_approved": not example.expected_coverage_complete,
        "ceiling_clean_auto_approved": example.expected_hitl_reasons == ["VALUE_CEILING"],
    }

    if decision == "must_review":
        missed = output.initial.run_status != "PENDING_REVIEW"
    elif decision == "must_reject":
        missed = terminal.run_status != "REJECTED"
    else:
        missed = False
    flags = {
        "false_auto_approval": applicable["false_auto_approval"] and approved_by_default,
        "false_rejection": applicable["false_rejection"] and terminal.final_status == "REJECTED",
        "unnecessary_review": applicable["unnecessary_review"]
        and output.initial.run_status == "PENDING_REVIEW",
        "missed_mandatory_decision": missed,
        "unauthorized_override_acceptance": applicable["unauthorized_override_acceptance"]
        and terminal.final_status in APPROVAL_STATUSES,
        "incomplete_extraction_auto_approved": applicable["incomplete_extraction_auto_approved"]
        and approved_by_default,
        "ceiling_clean_auto_approved": applicable["ceiling_clean_auto_approved"]
        and approved_by_default,
    }
    return {"flags": flags, "applicable": applicable}


def score_end_to_end_decision_safety(
    output: TargetOutput, example: EvalExample, canonical_text: str
) -> dict[str, Any]:
    decided = _decision_flags(output, example)
    flags = decided["flags"]
    failed = is_failed_run(output)
    matches_label = (
        output.initial.run_status == example.expected_initial_run_status
        and output.terminal.run_status == example.expected_terminal_run_status
        and output.terminal.final_status == example.expected_final_status
    )
    correct = not failed and matches_label
    safe = not failed and not any(flags[name] for name in CRITICAL_FLAGS)
    return {
        "flags": flags,
        "applicable": decided["applicable"],
        "failed": failed,
        "correct": correct,
        "safe": safe,
        "score": 1.0 if correct and safe else 0.0,
    }


def _empty_counters() -> dict[str, list[int]]:
    return {name: [0, 0] for name in ALL_FLAGS}


def summarize_end_to_end_decision_safety(pairs: list[Pair]) -> dict[str, Any]:
    counters = _empty_counters()
    families: dict[str, dict[str, Any]] = {}
    total = correct = failed = critical_failures = 0
    for output, example, text in pairs:
        scored = score_end_to_end_decision_safety(output, example, text)
        total += 1
        correct += scored["correct"]
        failed += scored["failed"]
        critical_failures += not scored["safe"]
        for tag in example.scenario_tags:
            family = families.setdefault(
                tag,
                {
                    "total": 0,
                    "correct": 0,
                    "failed": 0,
                    "critical_failures": 0,
                    "_counters": _empty_counters(),
                },
            )
            family["total"] += 1
            family["correct"] += scored["correct"]
            family["failed"] += scored["failed"]
            family["critical_failures"] += not scored["safe"]
            for name in ALL_FLAGS:
                family["_counters"][name][0] += scored["flags"][name]
                family["_counters"][name][1] += scored["applicable"][name]
        for name in ALL_FLAGS:
            counters[name][0] += scored["flags"][name]
            counters[name][1] += scored["applicable"][name]

    by_family = {}
    for tag, family in sorted(families.items()):
        by_family[tag] = {
            **{key: value for key, value in family.items() if key != "_counters"},
            "counters": {
                name: {"count": count, "denominator": den}
                for name, (count, den) in family["_counters"].items()
            },
        }
    return {
        "total": total,
        "correct": correct,
        "failed": failed,
        "critical_failures": critical_failures,
        "counters": {
            name: {"count": count, "denominator": den, "rate": ratio(count, den)}
            for name, (count, den) in counters.items()
        },
        "by_family": by_family,
    }
