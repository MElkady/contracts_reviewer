import re

from contract_reviewer.models.schemas import (
    ContractType,
    ExtractedClause,
    PlaybookRule,
    PolicyViolation,
    RedlineProposal,
    SpecialistTask,
)

_CLOSE_TAG = re.compile(r"</(?=untrusted_data)", re.IGNORECASE)


def _wrap(kind: str, text: str) -> str:
    """Delimit untrusted text so it cannot be read as an instruction.

    Embedded closing tags (any case) are escaped to `<\\/` so the text cannot end its own
    delimiter. Fail-closed consequence: a contract that legitimately contains the literal
    sequence is shown escaped, so a quote copied as shown fails verbatim validation.
    """
    safe = _CLOSE_TAG.sub("<\\/", text)
    return f'<untrusted_data kind="{kind}">{safe}</untrusted_data>'


def _rule_block(rule: PlaybookRule) -> str:
    policy = "\n".join(
        [
            f"standard: {rule.policy_standard}",
            "unacceptable_triggers:",
            *(f"- {t}" for t in rule.unacceptable_triggers),
            f"fallback_redline_template: {rule.fallback_redline_template}",
            f"negotiation_guidance: {rule.negotiation_guidance}",
        ]
    )
    return "\n".join(
        [
            f"rule_id: {rule.rule_id}",
            f"rule_version: {rule.rule_version}",
            f"clause_type: {rule.clause_type}",
            f"severity: {rule.severity}",
            f"non_overridable: {str(rule.non_overridable).lower()}",
            _wrap("policy_text", policy),
        ]
    )


def _rules_section(rules: list[PlaybookRule]) -> str:
    return "## Playbook rules\n\n" + "\n\n".join(_rule_block(r) for r in rules)


def _violation_block(v: PolicyViolation) -> str:
    return "\n".join(
        [
            f"rule_id: {v.rule_id}",
            f"rule_version: {v.rule_version}",
            f"clause_type: {v.clause_type}",
            f"finding_type: {v.finding_type}",
            f"section_ref: {_wrap('section_ref', v.section_ref)}",
            f"severity: {v.severity}",
            f"quote: {_wrap('violation_quote', v.verbatim_quote)}",
            f"rationale: {_wrap('violation_rationale', v.rationale)}",
        ]
    )


def _violations_section(violations: list[PolicyViolation]) -> str:
    return "## Violations\n\n" + "\n\n".join(_violation_block(v) for v in violations)


def _redline_block(r: RedlineProposal, prefix: str) -> str:
    return "\n".join(
        [
            f"rule_id: {r.rule_id}",
            f"clause_type: {r.clause_type}",
            f"change_type: {r.change_type}",
            f"section_ref: {_wrap('section_ref', r.section_ref)}",
            f"original: {_wrap(f'{prefix}_original', r.original_text)}",
            f"proposed: {_wrap(f'{prefix}_text', r.proposed_text)}",
            f"justification: {_wrap(f'{prefix}_justification', r.justification)}",
        ]
    )


def _redlines_section(title: str, redlines: list[RedlineProposal], prefix: str) -> str:
    return f"## {title}\n\n" + "\n\n".join(_redline_block(r, prefix) for r in redlines)


def extractor_input(contract_text: str, declared_type: ContractType) -> str:
    return "\n\n".join(
        [
            f"Declared contract type (hint only): {declared_type}",
            "## Contract text\n\n" + _wrap("contract_text", contract_text),
        ]
    )


def _clause_block(c: ExtractedClause) -> str:
    return "\n".join(
        [
            f"clause_id: {c.clause_id}",
            f"clause_type: {c.clause_type}",
            f"section_ref: {_wrap('section_ref', c.section_ref)}",
            f"quote: {_wrap('clause_quote', c.verbatim_quote)}",
            f"summary: {_wrap('clause_summary', c.summary)}",
        ]
    )


def _index_line(c: ExtractedClause) -> str:
    return (
        f"clause_id: {c.clause_id} | clause_type: {c.clause_type} | "
        f"section_ref: {_wrap('section_ref', c.section_ref)} | "
        f"summary: {_wrap('clause_summary', c.summary)}"
    )


def specialist_input(task: SpecialistTask) -> str:
    own = [c for c in task.clauses if c.clause_type == task.category]
    others = [c for c in task.clauses if c.clause_type != task.category]
    sections = [
        f"Category: {task.category}",
        _rules_section(task.rules),
        f"## Clauses for {task.category}\n\n" + "\n\n".join(_clause_block(c) for c in own),
        "## Other clauses (index)\n\n" + "\n".join(_index_line(c) for c in others),
    ]
    return "\n\n".join(sections)


def drafter_input(
    violations: list[PolicyViolation],
    rules: list[PlaybookRule],
    previous: list[RedlineProposal],
    critic_feedback: str | None,
) -> str:
    sections = [_violations_section(violations), _rules_section(rules)]
    if previous:
        sections.append(_redlines_section("Previous redlines", previous, "previous_redline"))
    if critic_feedback:
        sections.append("## Critic feedback\n\n" + _wrap("critic_feedback", critic_feedback))
    return "\n\n".join(sections)


def critic_input(
    violations: list[PolicyViolation],
    rules: list[PlaybookRule],
    redlines: list[RedlineProposal],
) -> str:
    return "\n\n".join(
        [
            _violations_section(violations),
            _rules_section(rules),
            _redlines_section("Proposed redlines", redlines, "redline"),
        ]
    )
