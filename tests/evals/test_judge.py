import contextlib
import json
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from contract_reviewer import cli
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import RedlineProposal
from contract_reviewer.storage.dynamodb_playbook import load_rules_file
from evals.experiment import run_experiment
from evals.judge import JudgeVerdict, RedlineJudge, score_redline_judge, write_judge_agreement
from evals.target_types import StageOutcome, TargetOutput
from tests.testing_utils import ROOT, ScriptedCaller, make_settings

RULES = {r.rule_id: r for r in load_rules_file(ROOT / "data" / "playbook.json")}


def _verdict(acceptable: bool) -> JudgeVerdict:
    return JudgeVerdict(
        violation_resolved=acceptable,
        meaning_and_terms_preserved=True,
        no_new_obligations=True,
        acceptable=acceptable,
        rationale="scripted",
    )


def _redline() -> RedlineProposal:
    return RedlineProposal(
        rule_id="RULE-LOL-001",
        clause_type="limitation_of_liability",
        section_ref="1",
        original_text="old",
        proposed_text="new",
        justification="j",
    )


def _judge(*outputs: JudgeVerdict | Exception) -> RedlineJudge:
    return RedlineJudge(make_settings(), caller=ScriptedCaller(*outputs))


class _FakeRuns:
    """Stands in for client.runs: query() returns an async iterator of the canned runs."""

    def __init__(self, runs: Sequence[Any]) -> None:
        self.runs = runs
        self.calls: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append(kwargs)
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for run in self.runs:
            yield run


class FakeClient:
    def __init__(self, existing: Iterable[str] = (), runs: Sequence[Any] = (), feedback=None):
        self.existing = set(existing)
        self.created: list[str] = []
        self.examples: list[dict[str, Any]] = []
        self.tags: list[tuple[str, str]] = []
        self.updated_example_ids: list[str] = []
        self.updated_outputs: list[dict[str, Any]] = []
        self.updated_dataset_tags: list[str] = []
        self.run_list = list(runs)
        self.runs = _FakeRuns(self.run_list)
        self.feedback: dict[str, list[Any]] = feedback or {}
        self.project_extra: Any = {"metadata": {}}

    def list_datasets(self, *, dataset_name: str | None = None, **_: Any) -> Iterable[Any]:
        return [
            SimpleNamespace(id=f"id-{name}", name=name)
            for name in self.existing
            if name == dataset_name
        ]

    def create_dataset(self, dataset_name: str, **_: Any) -> Any:
        self.created.append(dataset_name)
        return SimpleNamespace(id=f"id-{dataset_name}")

    def create_examples(
        self, *, dataset_id: str, examples: Sequence[dict[str, Any]], **_: Any
    ) -> Any:
        self.examples.extend(examples)
        return {"count": len(examples)}

    def list_examples(self, *, dataset_id: str, **_: Any) -> Iterable[Any]:
        return list(self.examples)

    def update_example(self, *, example_id: str, outputs: dict[str, Any], **_: Any) -> None:
        self.updated_example_ids.append(example_id)
        self.updated_outputs.append(outputs)
        for example in self.examples:
            if example["id"] == example_id:
                example["outputs"] = outputs
                return
        raise AssertionError(f"unknown example {example_id}")

    def update_dataset_tag(self, *, dataset_id: str, as_of: datetime, tag: str) -> None:
        self.tags.append((dataset_id, tag))
        self.updated_dataset_tags.append(tag)

    def list_feedback(self, *, run_ids: Sequence[str], **_: Any) -> Iterable[Any]:
        return iter([f for run_id in run_ids for f in self.feedback.get(run_id, [])])

    def read_project(self, *, project_name: str, **_: Any) -> Any:
        return SimpleNamespace(id=f"id-{project_name}", extra=self.project_extra)


def fake_client(
    existing: Iterable[str] = (),
    runs: Sequence[Any] = (),
    feedback: dict[str, list[Any]] | None = None,
) -> Any:
    return FakeClient(existing=existing, runs=runs, feedback=feedback)


class FakeEvaluate:
    def __init__(self, invoke_summary: tuple[Sequence[Any], Sequence[Any]] | None = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.invoke_summary = invoke_summary

    def __call__(self, target: Any, **kwargs: Any) -> Any:
        self.kwargs = {"target": target, **kwargs}
        if self.invoke_summary is not None:
            with contextlib.suppress(Exception):
                kwargs["summary_evaluators"][-1](*self.invoke_summary)
        return SimpleNamespace(experiment_name="dev-exp-1")


def _output(case_id: str, repetition: int) -> TargetOutput:
    outcome = StageOutcome(
        run_status="COMPLETED",
        final_status="AUTO_APPROVED",
        hitl_reasons=[],
        review_version=0,
        error_stage=None,
        error_code=None,
        langsmith_trace_id=None,
    )
    return TargetOutput(
        case_id=case_id,
        thread_id="t",
        repetition=repetition,
        initial=outcome,
        terminal=outcome,
        resumed=False,
        extracted_clauses=[],
        violations=[],
        rule_assessments=[],
        redlines=[],
        sanctions_status="CLEAR",
        sanctions_basis="NO_MATCH_ABOVE_80",
        coverage_complete=True,
        infrastructure_failure=False,
        attempts=1,
        latency_s=1.0,
        harness_error=None,
    )


def test_judge_error_is_never_counted_as_acceptable() -> None:
    output = _output("dev-001", 0).model_copy(update={"redlines": [_redline(), _redline()]})
    judge = _judge(_verdict(True), PipelineError("judge", "MODEL_FAILED", "failed"))
    result = score_redline_judge(output, judge, RULES)
    assert (result["acceptable"], result["judge_errors"], result["score"]) == (1, 1, 0.5)


def test_judge_evaluator_is_off_by_default_and_opt_in() -> None:
    off, on = FakeEvaluate(), FakeEvaluate()
    for fake, flag in ((off, False), (on, True)):
        run_experiment(
            "dev",
            split="dev",
            settings=make_settings(),
            repetitions=1,
            client=fake_client(),
            evaluate_fn=fake,
            with_judge=flag,
            judge=_judge(_verdict(True)),
        )
    assert len(on.kwargs["evaluators"]) == len(off.kwargs["evaluators"]) + 1
    assert len(on.kwargs["summary_evaluators"]) == len(off.kwargs["summary_evaluators"])
    run = SimpleNamespace(
        outputs=_output("dev-001", 0)
        .model_copy(update={"redlines": [_redline()]})
        .model_dump(mode="json")
    )
    scored = on.kwargs["evaluators"][-1](run, None)
    assert (scored["key"], scored["score"]) == ("redline_judge", 1.0)


def test_write_judge_agreement_records_operator_overrides(tmp_path: Path) -> None:
    def label(label_id: str, verdict: str, override: dict | None = None) -> dict:
        return {
            "label_id": label_id,
            "case_id": "dev-001",
            "rule_id": "RULE-LOL-001",
            "original_text": "old",
            "proposed_text": "new",
            "label": verdict,
            "labeled_by": "model",
            "verified_by": "operator",
            **({"operator_override": override} if override else {}),
        }

    override = {"judge_said": "unacceptable", "reason": "operator decided"}
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps([label("a", "acceptable", override), label("b", "unacceptable")]),
        encoding="utf-8",
    )
    out = tmp_path / "agreement.json"
    payload = write_judge_agreement(
        labels,
        out,
        judge=_judge(_verdict(True), _verdict(True)),
        rules=RULES,
        judge_model="judge-model",
    )
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert payload["result"] == {
        "agree": 1,
        "compared": 2,
        "judge_errors": 0,
        "disagreements": ["b"],
    }
    assert payload["agreement_after_operator_decisions"] == {"agree": 1, "compared": 2}
    assert payload["labels_changed_after_judge_disagreement"] == [{"label_id": "a", **override}]
    assert payload["label_counts"] == {"acceptable": 1, "unacceptable": 1}


def test_cli_exposes_judge_flag_and_command() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["evaluate", "--dataset", "dev"]).with_judge is False
    assert parser.parse_args(["evaluate", "--dataset", "dev", "--with-judge"]).with_judge is True
    assert parser.parse_args(["judge-agreement"]).command == "judge-agreement"
