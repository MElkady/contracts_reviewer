import re
from collections import defaultdict
from typing import Any

from contract_reviewer.models.schemas import RedlineProposal
from evals.dataset_schema import EvalExample, RedlineConstraint
from evals.evaluators import Pair, is_failed_run, ratio
from evals.target_types import TargetOutput

_PAREN_TERM = re.compile(r"\([^()]*?[\"“]([A-Z][^\"”“]*)[\"”][^()]*\)")
_MEANS_TERM = re.compile(r"[\"“]([A-Z][^\"”“]*)[\"”]\s+(?:shall\s+mean|means)\b")

CHECKS = (
    "span_resolves",
    "proposed_nonempty_and_differs",
    "required_terms_present",
    "no_forbidden_changes",
    "defined_terms_preserved",
)


def _contains(text: str, term: str, *, ignore_case: bool) -> bool:
    if not term:
        return True
    start = r"\b" if re.match(r"\w", term[0]) else r"(?<!\w)"
    end = r"\b" if re.match(r"\w", term[-1]) else r"(?!\w)"
    flags = re.IGNORECASE if ignore_case else 0
    return re.search(start + re.escape(term) + end, text, flags) is not None


def defined_terms(canonical_text: str) -> set[str]:
    terms = {m.group(1).strip() for m in _PAREN_TERM.finditer(canonical_text)}
    terms |= {m.group(1).strip() for m in _MEANS_TERM.finditer(canonical_text)}
    return terms


def _span_resolves(redline: RedlineProposal, canonical_text: str) -> bool:
    if not redline.original_text or redline.original_text not in canonical_text:
        return False
    span = redline.original_span
    if span is None:
        return True
    return canonical_text[span.start : span.end] == redline.original_text


def check_redline(
    r: RedlineProposal, c: RedlineConstraint | None, canonical_text: str
) -> dict[str, bool]:
    proposed = r.proposed_text
    required = c.required_terms if c else []
    forbidden = c.forbidden_changes if c else []
    preserved = all(
        _contains(proposed, term, ignore_case=False)
        for term in defined_terms(canonical_text)
        if _contains(r.original_text, term, ignore_case=False)
    )
    checks: dict[str, bool] = {}
    if r.change_type != "INSERT":
        checks["span_resolves"] = _span_resolves(r, canonical_text)
    checks["proposed_nonempty_and_differs"] = bool(
        r.proposed_text.strip() and r.proposed_text.strip() != r.original_text.strip()
    )
    checks["required_terms_present"] = all(
        _contains(proposed, term, ignore_case=True) for term in required
    )
    checks["no_forbidden_changes"] = not any(
        _contains(proposed, term, ignore_case=True) for term in forbidden
    )
    checks["defined_terms_preserved"] = preserved
    return checks


def _constraint_for(example: EvalExample, rule_id: str) -> RedlineConstraint | None:
    for constraint in example.redline_constraints:
        if constraint.rule_id == rule_id:
            return constraint
    return None


def _checked(output: TargetOutput, example: EvalExample, text: str) -> list[dict[str, bool]]:
    return [
        check_redline(redline, _constraint_for(example, redline.rule_id), text)
        for redline in output.redlines
    ]


def score_redline_policy_adherence(
    output: TargetOutput, example: EvalExample, canonical_text: str
) -> dict[str, Any]:
    if is_failed_run(output):
        return {"failed": True, "redlines": 0, "passed": 0, "checks": [], "score": 0.0}
    checks = _checked(output, example, canonical_text)
    passed = sum(1 for result in checks if all(result.values()))
    return {
        "failed": False,
        "redlines": len(checks),
        "passed": passed,
        "checks": checks,
        "score": ratio(passed, len(checks)),
    }


def summarize_redline_policy_adherence(pairs: list[Pair]) -> dict[str, Any]:
    redlines = passed = failed = 0
    by_check: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "applicable": 0})
    for output, example, text in pairs:
        if is_failed_run(output):
            failed += 1
            continue
        for result in _checked(output, example, text):
            redlines += 1
            passed += all(result.values())
            for name, ok in result.items():
                by_check[name]["applicable"] += 1
                by_check[name]["passed"] += ok
    return {
        "redlines": redlines,
        "passed": passed,
        "pass_rate": ratio(passed, redlines),
        "failed": failed,
        "by_check": {name: by_check[name] for name in CHECKS if name in by_check},
    }
