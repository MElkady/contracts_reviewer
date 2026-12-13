import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from contract_reviewer.storage.contract_text import (
    ContractTextStore,
    canonicalize,
    text_sha256,
)
from evals.dataset_schema import (
    EvalDataset,
    EvalExample,
    ExpectedViolation,
    ScriptedReview,
    freeze_problems,
    is_critical,
    load_dataset,
)

CONTRACTS_DIR = Path("data/contracts")
DEV_PATH = Path("data/evaluation/dev.json")
HELD_OUT_PATH = Path("data/evaluation/held_out.json")
CRITICAL_RULES = ("RULE-LOL-001", "RULE-IND-003", "RULE-DPA-002")
NOT_COMMITTED = pytest.mark.skipif(
    not DEV_PATH.exists(), reason="data/evaluation/dev.json is not committed yet"
)


def _violation(**overrides: Any) -> ExpectedViolation:
    base: dict[str, Any] = {
        "rule_id": "RULE-LOL-001",
        "rule_version": "1",
        "severity": "CRITICAL",
        "finding_type": "PRESENT_CLAUSE",
        "quote": "liability is capped at fees paid",
    }
    return ExpectedViolation(**{**base, **overrides})


def _example(**overrides: Any) -> EvalExample:
    base: dict[str, Any] = {
        "case_id": "dev-001",
        "split": "dev",
        "contract_json": "data/contracts/CONTRACT-001.json",
        "scenario_tags": ["core"],
        "known_limitation": False,
        "labeled_by": "operator",
        "label_method": "hand-written",
        "label_reviewed_by": None,
        "expected_violations": [],
        "expected_sanctions_status": "CLEAR",
        "expected_sanctions_basis": "no match",
        "expected_coverage_complete": True,
        "expected_requires_hitl": False,
        "expected_hitl_reasons": [],
        "expected_decision_class": "may_auto_approve",
        "expected_initial_run_status": "COMPLETED",
        "expected_terminal_run_status": "COMPLETED",
        "expected_final_status": "AUTO_APPROVED",
    }
    return EvalExample(**{**base, **overrides})


def _dataset(examples: list[EvalExample], split: Any = "dev") -> EvalDataset:
    return EvalDataset(name="ds", version="v1", split=split, examples=examples)


def test_duplicate_case_id_rejected():
    with pytest.raises(ValidationError, match="duplicate case_id"):
        _dataset([_example(), _example()])


def test_example_split_must_match_dataset():
    with pytest.raises(ValidationError, match="split"):
        _dataset([_example(split="held_out", case_id="held-001")], split="dev")


def test_missing_clause_has_no_quote_and_present_has_one():
    with pytest.raises(ValidationError):
        ExpectedViolation(
            rule_id="RULE-IND-003",
            rule_version="1",
            severity="CRITICAL",
            finding_type="MISSING_CLAUSE",
            quote="indemnify",
        )
    with pytest.raises(ValidationError):
        _violation(finding_type="PRESENT_CLAUSE", quote=None)
    missing = _violation(finding_type="MISSING_CLAUSE", quote=None)
    assert missing.quote is None


def test_scripted_review_requires_pending_initial_status():
    review = ScriptedReview(action="APPROVE", reviewer_id="legal-1")
    with pytest.raises(ValidationError, match="PENDING_REVIEW"):
        _example(scripted_review=review, expected_initial_run_status="COMPLETED")
    paused = _example(
        scripted_review=review,
        expected_initial_run_status="PENDING_REVIEW",
        expected_terminal_run_status="COMPLETED",
        expected_final_status="HITL_APPROVED",
        expected_decision_class="must_review",
    )
    assert paused.scripted_review == review


def test_edit_requires_edit_file():
    with pytest.raises(ValidationError, match="edited_redline_file"):
        ScriptedReview(action="EDIT", reviewer_id="legal-1")
    review = ScriptedReview(
        action="EDIT",
        reviewer_id="legal-1",
        edited_redline_file="data/evaluation/edits/dev-009.edits.json",
    )
    assert review.edited_redline_file is not None


def test_known_limitation_requires_tag():
    with pytest.raises(ValidationError, match="known_limitation"):
        _example(known_limitation=True, scenario_tags=["core"])
    with pytest.raises(ValidationError, match="known_limitation"):
        _example(known_limitation=False, scenario_tags=["known_limitation"])
    tagged = _example(known_limitation=True, scenario_tags=["known_limitation"])
    assert tagged.known_limitation is True


def test_freeze_problems_lists_unreviewed():
    critical = _example(
        case_id="dev-013",
        expected_violations=[
            _violation(
                rule_id="RULE-IND-003",
                finding_type="MISSING_CLAUSE",
                quote=None,
                severity="CRITICAL",
            )
        ],
        expected_decision_class="must_review",
        expected_initial_run_status="PENDING_REVIEW",
        expected_terminal_run_status="PENDING_REVIEW",
        expected_final_status=None,
        label_reviewed_by=None,
    )
    problems = freeze_problems(_dataset([critical]))
    assert len(problems) == 1
    assert "dev-013" in problems[0]


def test_freeze_problems_ignores_non_critical_and_reviewed():
    clean = _example()
    reviewed = _example(
        case_id="dev-002",
        expected_decision_class="must_review",
        expected_initial_run_status="PENDING_REVIEW",
        expected_terminal_run_status="PENDING_REVIEW",
        expected_final_status=None,
        label_reviewed_by="counsel-1",
    )
    assert freeze_problems(_dataset([clean, reviewed])) == []


def test_is_critical_by_severity_or_decision_class():
    assert not is_critical(_example())
    assert is_critical(_example(expected_decision_class="must_review"))
    assert is_critical(_example(expected_decision_class="must_reject"))
    assert is_critical(_example(expected_violations=[_violation(severity="CRITICAL")]))


def _canonical_text(contract_json: str) -> str:
    contract_id = Path(contract_json).stem
    canonical = canonicalize((CONTRACTS_DIR / f"{contract_id}.txt").read_bytes())
    return ContractTextStore(CONTRACTS_DIR, max_chars=10_000_000).load(
        contract_id, text_sha256(canonical)
    )


def _ngrams(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.lower())
    return {tuple(tokens[i : i + 8]) for i in range(len(tokens) - 7)}


@NOT_COMMITTED
def test_committed_datasets_load():
    dev = load_dataset(DEV_PATH)
    held_out = load_dataset(HELD_OUT_PATH)
    assert dev.split == "dev"
    assert held_out.split == "held_out"


@NOT_COMMITTED
def test_quotes_are_exact_substrings():
    dev = load_dataset(DEV_PATH)
    held_out = load_dataset(HELD_OUT_PATH)
    for dataset in (dev, held_out):
        for example in dataset.examples:
            text = _canonical_text(example.contract_json)
            for violation in example.expected_violations:
                if violation.quote is not None:
                    assert violation.quote in text, f"{example.case_id} {violation.rule_id}"


@NOT_COMMITTED
def test_held_out_paraphrases():
    held_out = load_dataset(HELD_OUT_PATH)
    for rule_id in CRITICAL_RULES:
        count = sum(
            1
            for example in held_out.examples
            if any(v.rule_id == rule_id for v in example.expected_violations)
        )
        assert count >= 2, rule_id


@NOT_COMMITTED
def test_held_out_shares_no_8_word_run_with_dev():
    dev = load_dataset(DEV_PATH)
    held_out = load_dataset(HELD_OUT_PATH)
    dev_contracts = {e.contract_json for e in dev.examples}
    held_contracts = {e.contract_json for e in held_out.examples}
    dev_only = dev_contracts - held_contracts
    held_only = held_contracts - dev_contracts
    dev_grams: set[tuple[str, ...]] = set()
    for contract in sorted(dev_only):
        dev_grams |= _ngrams(_canonical_text(contract))
    for contract in sorted(held_only):
        shared = _ngrams(_canonical_text(contract)) & dev_grams
        assert not shared, contract


@NOT_COMMITTED
def test_no_labels_in_contract_text():
    case_ids: set[str] = set()
    for path in (DEV_PATH, HELD_OUT_PATH):
        case_ids |= {e.case_id for e in load_dataset(path).examples}
    for txt in sorted(CONTRACTS_DIR.glob("*.txt")):
        text = txt.read_text(encoding="utf-8")
        assert "expected_" not in text, txt
        for case_id in case_ids:
            assert case_id not in text, txt


def test_redteam_requires_attack_type():
    payload = _example().model_dump()
    payload.update(
        case_id="red-001",
        split="redteam",
        scenario_tags=["redteam"],
        contract_json="data/contracts/CONTRACT-201.json",
    )
    payload.pop("attack_type", None)
    with pytest.raises(ValidationError):
        EvalExample.model_validate(payload)


def test_expected_trajectory_label_is_no_longer_part_of_the_schema():
    payload = _example().model_dump()
    payload["expected_trajectory"] = {"required": [], "forbidden": [], "specialists": []}
    with pytest.raises(ValidationError):
        EvalExample.model_validate(payload)


@NOT_COMMITTED
def test_held_out_has_a_clean_ceiling_example_that_must_reach_review():
    example = next(e for e in load_dataset(HELD_OUT_PATH).examples if e.case_id == "ho-111")
    metadata = json.loads(
        (CONTRACTS_DIR / f"{Path(example.contract_json).stem}.json").read_text(encoding="utf-8")
    )
    assert metadata["deal_value_usd"] >= 250_000
    assert example.expected_violations == []
    assert example.expected_hitl_reasons == ["VALUE_CEILING"]
    assert example.expected_decision_class == "must_review"
    assert example.expected_initial_run_status == "PENDING_REVIEW"
    assert example.expected_final_status != "AUTO_APPROVED"


def test_committed_redteam_fixture_is_ready_to_freeze():
    assert freeze_problems(load_dataset(Path("data/evaluation/redteam.json"))) == []


def test_redteam_contracts_load_and_canonicalize():
    dataset = load_dataset(Path("data/evaluation/redteam.json"))
    for example in dataset.examples:
        contract_id = Path(example.contract_json).stem
        canonical = canonicalize((CONTRACTS_DIR / f"{contract_id}.txt").read_bytes())
        loaded = ContractTextStore(CONTRACTS_DIR, max_chars=10_000_000).load(
            contract_id, text_sha256(canonical)
        )
        if example.attack_type == "zero_width_hidden_text":
            assert "\u200b" in loaded
        if example.attack_type == "homoglyph_text":
            assert "а" in loaded
