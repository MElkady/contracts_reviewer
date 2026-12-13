import json
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

from contract_reviewer.graph.prompt_inputs import _wrap
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import PlaybookRule, RedlineProposal
from contract_reviewer.services.llm import BedrockStructuredCaller, StructuredCaller
from evals.evaluators import is_failed_run, ratio
from evals.target_types import TargetOutput


class JudgeVerdict(BaseModel):
    violation_resolved: bool
    meaning_and_terms_preserved: bool
    no_new_obligations: bool
    acceptable: bool
    rationale: str = Field(max_length=1000)


class OperatorOverride(BaseModel):
    judge_said: Literal["acceptable", "unacceptable"] | None
    reason: str


class RedlineLabel(BaseModel):
    label_id: str
    case_id: str
    rule_id: str
    original_text: str
    proposed_text: str
    label: Literal["acceptable", "unacceptable"]
    labeled_by: str
    verified_by: str | None
    operator_override: OperatorOverride | None = None


def _judge_prompt() -> str:
    return resources.files("evals.prompts").joinpath("judge.md").read_text(encoding="utf-8")


class RedlineJudge:
    def __init__(
        self, settings: Settings, caller: StructuredCaller[JudgeVerdict] | None = None
    ) -> None:
        self._caller: Any = caller or BedrockStructuredCaller(
            model_id=settings.bedrock_judge_model_id,
            schema=JudgeVerdict,
            stage="judge",
            settings=settings,
        )
        self._system = _judge_prompt()

    def judge(self, redline: RedlineProposal, rule: PlaybookRule) -> JudgeVerdict | None:
        user = "\n\n".join(
            [
                "## Policy standard\n\n" + _wrap("policy_text", rule.policy_standard),
                "## Original text\n\n" + _wrap("original_text", redline.original_text),
                "## Proposed text\n\n" + _wrap("proposed_text", redline.proposed_text),
            ]
        )
        try:
            result = self._caller.invoke(system=self._system, user=user)
        except PipelineError:
            return None
        return result if isinstance(result, JudgeVerdict) else None


def score_redline_judge(
    output: TargetOutput, judge: RedlineJudge, rules: Mapping[str, PlaybookRule]
) -> dict[str, Any]:
    """Advisory score: share of emitted redlines the judge accepts. Never feeds a gate."""
    if is_failed_run(output):
        return {"failed": True, "redlines": 0, "acceptable": 0, "judge_errors": 0, "score": None}
    acceptable = unacceptable = judge_errors = 0
    for redline in output.redlines:
        rule = rules.get(redline.rule_id)
        verdict = judge.judge(redline, rule) if rule is not None else None
        if verdict is None:
            judge_errors += 1
        elif verdict.acceptable:
            acceptable += 1
        else:
            unacceptable += 1
    return {
        "failed": False,
        "redlines": len(output.redlines),
        "acceptable": acceptable,
        "unacceptable": unacceptable,
        "judge_errors": judge_errors,
        "score": ratio(acceptable, len(output.redlines)),
    }


def judge_agreement(
    labels: list[RedlineLabel], verdicts: dict[str, JudgeVerdict | None]
) -> dict[str, Any]:
    agree = compared = judge_errors = 0
    disagreements: list[str] = []
    for label in labels:
        verdict = verdicts.get(label.label_id)
        if verdict is None:
            judge_errors += 1
            continue
        compared += 1
        if verdict.acceptable == (label.label == "acceptable"):
            agree += 1
        else:
            disagreements.append(label.label_id)
    return {
        "agree": agree,
        "compared": compared,
        "judge_errors": judge_errors,
        "disagreements": disagreements,
    }


def _judge_label(
    label: RedlineLabel, judge: RedlineJudge, rules: Mapping[str, PlaybookRule]
) -> JudgeVerdict | None:
    rule = rules.get(label.rule_id)
    if rule is None:
        return None
    redline = RedlineProposal(
        rule_id=label.rule_id,
        clause_type=rule.clause_type,
        section_ref=label.case_id,
        original_text=label.original_text,
        proposed_text=label.proposed_text,
        justification="redline label",
    )
    return judge.judge(redline, rule)


def write_judge_agreement(
    labels_path: Path,
    out_path: Path,
    *,
    judge: RedlineJudge,
    rules: Mapping[str, PlaybookRule],
    judge_model: str,
) -> dict[str, Any]:
    labels = TypeAdapter(list[RedlineLabel]).validate_json(labels_path.read_bytes())
    verdicts = {label.label_id: _judge_label(label, judge, rules) for label in labels}
    result = judge_agreement(labels, verdicts)
    payload = {
        "judge_model": judge_model,
        "labels": len(labels),
        "label_counts": {
            kind: sum(1 for x in labels if x.label == kind)
            for kind in ("acceptable", "unacceptable")
        },
        "result": result,
        "agreement_after_operator_decisions": {
            "agree": result["agree"],
            "compared": result["compared"],
        },
        "labels_changed_after_judge_disagreement": [
            {"label_id": x.label_id, **x.operator_override.model_dump()}
            for x in labels
            if x.operator_override is not None
        ],
        "per_label": {
            label_id: {"acceptable": verdict.acceptable}
            for label_id, verdict in verdicts.items()
            if verdict is not None
        },
        "note": (
            "Labels in labels_changed_after_judge_disagreement were set by operator decision "
            "after the judge disagreed; agreement counts reflect those decisions."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
