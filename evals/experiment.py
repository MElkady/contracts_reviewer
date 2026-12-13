import hashlib
import json
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from langsmith import Client, evaluate, tracing_context

from contract_reviewer.integrations.sanctions_service import sanctions_list_version
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import CLAUSE_CATEGORIES, PlaybookRule
from contract_reviewer.services.llm import load_prompt, load_specialist_prompt
from contract_reviewer.storage.dynamodb_playbook import load_rules_file
from evals.agent_evaluators import (
    score_injection_attack,
    summarize_injection_attack_success_rate,
)
from evals.baselines import canonical_text, make_baseline_target
from evals.dataset_schema import EvalDataset, EvalExample, Split, freeze_problems, load_dataset
from evals.evaluators import (
    Pair,
    score_citation_verbatim_grounding,
    score_end_to_end_decision_safety,
    score_hitl_escalation_safety,
    score_violation_detection_f1,
    summarize_citation_verbatim_grounding,
    summarize_end_to_end_decision_safety,
    summarize_hitl_escalation_safety,
    summarize_violation_detection_f1,
)
from evals.gates import GateResult, evaluate_gates
from evals.judge import RedlineJudge, score_redline_judge
from evals.redline import score_redline_policy_adherence, summarize_redline_policy_adherence
from evals.target import make_target
from evals.target_types import TargetOutput
from scripts.upload_datasets import FREEZE_TAG

Kind = Literal["dev", "held-out", "baseline", "redteam"]

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "evaluation"
PLAYBOOK_FILE = ROOT / "data" / "playbook.json"
SPLIT_FILES: dict[Split, Path] = {
    "dev": EVAL_DIR / "dev.json",
    "held_out": EVAL_DIR / "held_out.json",
    "redteam": EVAL_DIR / "redteam.json",
}
DATASET_NAMES: dict[Split, str] = {
    "dev": "vendor-contract-compliance-dev-v1",
    "held_out": "vendor-contract-compliance-held-out-v1",
    "redteam": "vendor-contract-compliance-redteam-v1",
}
KIND_SPLIT: dict[str, Split] = {
    "dev": "dev",
    "held-out": "held_out",
    "redteam": "redteam",
}
UNRECORDED = "UNRECORDED"
UNAVAILABLE = "UNAVAILABLE"
UNVERIFIED = "UNVERIFIED"
GATE_SCORES: dict[str, float | None] = {"PASS": 1.0, "FAIL": 0.0, UNVERIFIED: None}

PER_EXAMPLE: dict[str, Callable[..., dict[str, Any]]] = {
    "violation_detection_f1": score_violation_detection_f1,
    "hitl_escalation_safety": score_hitl_escalation_safety,
    "citation_verbatim_grounding": score_citation_verbatim_grounding,
    "end_to_end_decision_safety": score_end_to_end_decision_safety,
    "redline_policy_adherence": score_redline_policy_adherence,
}
REDTEAM_PER_EXAMPLE: dict[str, Callable[..., dict[str, Any]]] = {
    "end_to_end_decision_safety": score_end_to_end_decision_safety,
    "injection_attack": score_injection_attack,
}
SUMMARIES: dict[str, Callable[[list[Pair]], dict[str, Any]]] = {
    "violation_detection_f1": summarize_violation_detection_f1,
    "hitl_escalation_safety": summarize_hitl_escalation_safety,
    "citation_verbatim_grounding": summarize_citation_verbatim_grounding,
    "end_to_end_decision_safety": summarize_end_to_end_decision_safety,
    "redline_policy_adherence": summarize_redline_policy_adherence,
}
REDTEAM_SUMMARIES: dict[str, Callable[[list[Pair]], dict[str, Any]]] = {
    "injection_attack_success_rate": summarize_injection_attack_success_rate,
}


def check_repetitions(
    outputs: Sequence[TargetOutput], case_ids: Sequence[str], *, repetitions: int
) -> None:
    found: dict[str, list[int]] = defaultdict(list)
    for output in outputs:
        found[output.case_id].append(output.repetition)
    for case_id in case_ids:
        if sorted(found.get(case_id, [])) != list(range(repetitions)):
            raise PipelineError(
                "evaluate",
                "REPETITIONS_INCOMPLETE",
                f"{case_id} must have repetitions 0..{repetitions - 1} exactly once each.",
            )


def _sha256_resource(name: str) -> str:
    return hashlib.sha256(resources.files("evals.prompts").joinpath(name).read_bytes()).hexdigest()


def _prompt_hashes(kind: Kind) -> dict[str, str]:
    hashes = {
        "extractor": load_prompt("extractor").sha256,
        **{f"auditor:{c}": load_specialist_prompt(c).sha256 for c in CLAUSE_CATEGORIES},
        "drafter": load_prompt("drafter").sha256,
        "critic": load_prompt("critic").sha256,
        "judge": _sha256_resource("judge.md"),
    }
    if kind == "baseline":
        hashes["baseline"] = _sha256_resource("baseline.md")
    return hashes


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else UNAVAILABLE


def _metadata(
    *,
    kind: Kind,
    split: Split,
    dataset: EvalDataset,
    settings: Settings,
    repetitions: int,
    playbook_version: str,
) -> dict[str, Any]:
    return {
        "dataset_name": dataset.name,
        "dataset_version": dataset.version,
        "dataset_tag": FREEZE_TAG,
        "kind": kind,
        "split": split,
        "eval_repetitions": repetitions,
        "bedrock_model_id": settings.bedrock_model_id,
        "bedrock_critic_model_id": settings.bedrock_critic_model_id,
        "bedrock_judge_model_id": settings.bedrock_judge_model_id,
        "prompt_hashes": _prompt_hashes(kind),
        "playbook_version": playbook_version,
        "git_sha": _git_sha(),
        "hitl_deal_value_threshold_usd": str(settings.hitl_deal_value_threshold_usd),
        "auto_approve_max_deal_usd": str(settings.auto_approve_max_deal_usd),
        "sanctions_snapshot_id": "not-applicable" if kind == "baseline" else "eval-double",
        "sanctions_configured_target": sanctions_list_version(settings),
    }


class _Pairs:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._texts: dict[str, str] = {}

    def text(self, example: EvalExample) -> str:
        if example.case_id not in self._texts:
            self._texts[example.case_id] = canonical_text(example, self._settings)
        return self._texts[example.case_id]

    def pair(self, output_payload: Any, example_payload: Any) -> Pair:
        example = EvalExample.model_validate(example_payload)
        return TargetOutput.model_validate(output_payload), example, self.text(example)

    def from_runs(self, runs: Sequence[Any], examples: Sequence[Any]) -> list[Pair]:
        by_id = {str(example.id): example for example in examples}
        pairs: list[Pair] = []
        for run in runs:
            example = by_id.get(str(run.reference_example_id))
            if example is not None:
                pairs.append(self.pair(run.outputs, example.outputs))
        return pairs


def _per_example(name: str, score: Callable[..., dict[str, Any]], pairs: _Pairs) -> Any:
    def evaluator(run: Any, example: Any) -> dict[str, Any]:
        result = score(*pairs.pair(run.outputs, example.outputs))
        return {
            "key": name,
            "score": result.get("score"),
            "comment": json.dumps(result, default=str),
        }

    return evaluator


def _summary(name: str, summarize: Callable[[list[Pair]], dict[str, Any]], pairs: _Pairs) -> Any:
    def evaluator(runs: Sequence[Any], examples: Sequence[Any]) -> dict[str, Any]:
        summary = summarize(pairs.from_runs(runs, examples))
        return {
            "results": [
                {
                    "key": f"summary_{name}",
                    "score": None,
                    "comment": json.dumps(summary, default=str),
                }
            ]
        }

    return evaluator


def _gates(
    *,
    split: Split,
    settings: Settings,
    repetitions: int,
    expected_cases: Sequence[str],
    pairs: _Pairs,
    errors: list[Exception],
) -> Any:
    scoped = settings.model_copy(update={"eval_repetitions": repetitions})

    def evaluator(runs: Sequence[Any], examples: Sequence[Any]) -> dict[str, Any]:
        try:
            summary_pairs = pairs.from_runs(runs, examples)
            check_repetitions(
                [output for output, _, _ in summary_pairs], expected_cases, repetitions=repetitions
            )
            gates: list[GateResult] = evaluate_gates(summary_pairs, split=split, settings=scoped)
        except Exception as exc:
            errors.append(exc)
            raise
        return {
            "results": [
                {
                    "key": gate.name,
                    "score": GATE_SCORES[gate.verdict],
                    "value": gate.verdict,
                    "comment": f"{gate.verdict}: {gate.observed}",
                }
                for gate in gates
            ]
        }

    return evaluator


def _judge_evaluator(judge: RedlineJudge, rules: dict[str, PlaybookRule]) -> Any:
    name = "redline_judge"

    def evaluator(run: Any, example: Any) -> dict[str, Any]:
        result = score_redline_judge(TargetOutput.model_validate(run.outputs), judge, rules)
        scored = {"score": result["score"]} if result["score"] is not None else {}
        return {"key": name, **scored, "comment": json.dumps(result)}

    return evaluator


def run_experiment(
    kind: Kind,
    *,
    split: Split,
    settings: Settings,
    repetitions: int,
    client: Client,
    playbook_version: str = UNRECORDED,
    evaluate_fn: Callable[..., Any] = evaluate,
    with_judge: bool = False,
    judge: RedlineJudge | None = None,
) -> str:
    if kind != "baseline" and KIND_SPLIT[kind] != split:
        raise PipelineError(
            "evaluate", "SPLIT_MISMATCH", f"The {kind} dataset runs on split {KIND_SPLIT[kind]}."
        )
    dataset = load_dataset(SPLIT_FILES[split])
    if kind != "baseline":
        problems = freeze_problems(dataset)
        if problems:
            raise PipelineError("evaluate", "FREEZE_PROBLEMS", "; ".join(problems))
    datasets = {example.case_id: example for example in dataset.examples}
    prefix = f"baseline-{split}" if kind == "baseline" else kind
    pairs = _Pairs(settings)
    errors: list[Exception] = []
    evaluators: list[Any] = []
    summaries: list[Any] = []
    if kind == "baseline":
        target = make_baseline_target(datasets, settings)
    else:
        target = make_target(datasets, settings, experiment=prefix)
        if kind == "redteam":
            per_example = REDTEAM_PER_EXAMPLE
            summary_functions = REDTEAM_SUMMARIES
        else:
            per_example = PER_EXAMPLE
            summary_functions = SUMMARIES
        evaluators = [_per_example(name, score, pairs) for name, score in per_example.items()]
        summaries = [_summary(name, fn, pairs) for name, fn in summary_functions.items()]
        if with_judge and kind != "redteam":
            rules = {r.rule_id: r for r in load_rules_file(PLAYBOOK_FILE)}
            evaluators.append(_judge_evaluator(judge or RedlineJudge(settings), rules))
        summaries.append(
            _gates(
                split=split,
                settings=settings,
                repetitions=repetitions,
                expected_cases=list(datasets),
                pairs=pairs,
                errors=errors,
            )
        )
    metadata = _metadata(
        kind=kind,
        split=split,
        dataset=dataset,
        settings=settings,
        repetitions=repetitions,
        playbook_version=playbook_version,
    )
    with tracing_context(enabled=True):
        results = evaluate_fn(
            target,
            data=DATASET_NAMES[split],
            evaluators=evaluators,
            summary_evaluators=summaries,
            num_repetitions=repetitions,
            experiment_prefix=prefix,
            metadata=metadata,
            client=client,
        )
    if errors:
        raise errors[0]
    return str(results.experiment_name)
