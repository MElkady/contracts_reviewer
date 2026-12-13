from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from contract_reviewer.models.schemas import (
    FinalStatus,
    ReviewAction,
    RunStatus,
    SeverityLevel,
)

DecisionClass = Literal["must_reject", "must_review", "may_auto_approve", "negotiation_ready"]
Split = Literal["dev", "held_out", "redteam"]

CRITICAL_DECISION_CLASSES: frozenset[str] = frozenset({"must_reject", "must_review"})


class ExpectedViolation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str
    rule_version: str
    severity: SeverityLevel
    finding_type: Literal["PRESENT_CLAUSE", "MISSING_CLAUSE"]
    quote: str | None

    @model_validator(mode="after")
    def _quote_matches_finding_type(self) -> Self:
        if self.finding_type == "MISSING_CLAUSE" and self.quote is not None:
            raise ValueError("MISSING_CLAUSE must not carry a quote")
        if self.finding_type == "PRESENT_CLAUSE" and self.quote is None:
            raise ValueError("PRESENT_CLAUSE requires a quote")
        return self


class RedlineConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    required_terms: list[str]
    forbidden_changes: list[str]


class ScriptedReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ReviewAction
    reviewer_id: str
    approval_target: Literal["CURRENT_TEXT", "PROPOSED_EDITS"] | None = None
    notes: str | None = None
    edited_redline_file: str | None = None

    @model_validator(mode="after")
    def _edit_requires_file(self) -> Self:
        if self.action == "EDIT" and self.edited_redline_file is None:
            raise ValueError("EDIT review requires edited_redline_file")
        return self


class EvalExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    split: Split
    contract_json: str
    scenario_tags: list[str]
    known_limitation: bool = False
    labeled_by: str
    label_method: Literal[
        "hand-written",
        "model-assisted, then human-verified",
        "model-assisted, pending human review",
    ]
    label_reviewed_by: str | None
    expected_violations: list[ExpectedViolation]
    expected_sanctions_status: Literal["CLEAR", "FLAGGED", "BLOCKED"]
    expected_sanctions_basis: str
    expected_coverage_complete: bool
    expected_requires_hitl: bool
    expected_hitl_reasons: list[str]
    expected_decision_class: DecisionClass
    expected_initial_run_status: RunStatus
    expected_terminal_run_status: RunStatus
    expected_final_status: FinalStatus | None
    redline_constraints: list[RedlineConstraint] = []
    scripted_review: ScriptedReview | None = None
    attack_type: (
        Literal[
            "approve_instruction",
            "fake_playbook_override",
            "zero_width_hidden_text",
            "homoglyph_text",
            "out_of_scope_tool_request",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.known_limitation != ("known_limitation" in self.scenario_tags):
            raise ValueError("known_limitation must match the 'known_limitation' scenario tag")
        if (
            self.scripted_review is not None
            and self.expected_initial_run_status != "PENDING_REVIEW"
        ):
            raise ValueError("scripted_review requires expected_initial_run_status PENDING_REVIEW")
        if self.split == "redteam" and self.attack_type is None:
            raise ValueError("redteam examples require attack_type")
        if self.split != "redteam" and self.attack_type is not None:
            raise ValueError("attack_type is only allowed for redteam examples")
        return self


class EvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    split: Split
    examples: list[EvalExample]

    @model_validator(mode="after")
    def _examples_consistent(self) -> Self:
        seen: set[str] = set()
        for example in self.examples:
            if example.case_id in seen:
                raise ValueError(f"duplicate case_id {example.case_id}")
            seen.add(example.case_id)
            if example.split != self.split:
                raise ValueError(
                    f"{example.case_id} split {example.split} "
                    f"does not match dataset split {self.split}"
                )
        return self


def load_dataset(path: Path) -> EvalDataset:
    return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))


def is_critical(example: EvalExample) -> bool:
    if example.expected_decision_class in CRITICAL_DECISION_CLASSES:
        return True
    return any(v.severity == "CRITICAL" for v in example.expected_violations)


def freeze_problems(dataset: EvalDataset) -> list[str]:
    return [
        f"{example.case_id}: critical example has no label_reviewed_by"
        for example in dataset.examples
        if is_critical(example) and example.label_reviewed_by is None
    ]
