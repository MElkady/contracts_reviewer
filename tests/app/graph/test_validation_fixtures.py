import json
from pathlib import Path

import pytest

from contract_reviewer.graph.validation import resolve_quote, validate_redlines
from contract_reviewer.models.config import Settings
from contract_reviewer.models.schemas import PlaybookRule, RedlineProposal
from contract_reviewer.storage.contract_text import load_contract_input

CONTRACTS = Path("data/contracts")
PLAYBOOK = Path("data/playbook.json")
FIXTURE_IDS = ["001", "002", "003", "004", "005", "006", "008", "111"]


@pytest.mark.parametrize("cid", FIXTURE_IDS)
def test_fixture_loads(cid: str, settings: Settings) -> None:
    loaded = load_contract_input(CONTRACTS / f"CONTRACT-{cid}.json", settings)
    assert loaded.contract.contract_id == f"CONTRACT-{cid}"
    assert loaded.char_count > 0


def test_edit_file_resolves_against_contract_002() -> None:
    text = (CONTRACTS / "CONTRACT-002.txt").read_text(encoding="utf-8")
    payload = json.loads((CONTRACTS / "CONTRACT-002.edits.json").read_text(encoding="utf-8"))
    redlines = [RedlineProposal.model_validate(item) for item in payload]
    assert [r.rule_id for r in redlines] == ["RULE-IND-003", "RULE-LOL-001"]
    assert all(r.change_type == "REPLACE" and r.original_span is None for r in redlines)

    rules = {
        rule.rule_id: rule
        for rule in (
            PlaybookRule.model_validate(item)
            for item in json.loads(PLAYBOOK.read_text(encoding="utf-8"))
        )
    }
    catalog = {
        (rule_id, rules[rule_id].rule_version): rules[rule_id]
        for rule_id in ("RULE-IND-003", "RULE-LOL-001")
    }
    for redline in redlines:
        span = resolve_quote(text, redline.original_text)
        assert text[span.start : span.end] == redline.original_text

    validated = validate_redlines(redlines, catalog, text)
    for redline in validated:
        assert redline.original_span is not None
        assert text[redline.original_span.start : redline.original_span.end] == (
            redline.original_text
        )
