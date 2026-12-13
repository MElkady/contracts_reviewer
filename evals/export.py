import asyncio
import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from langsmith import Client
from pydantic import BaseModel, ConfigDict, ValidationError

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from evals.baselines import (
    BaselineRedline,
    BaselineViolation,
    baseline_target_output,
    canonical_text,
    compare,
)
from evals.dataset_schema import DecisionClass, EvalExample, Split, load_dataset
from evals.evaluators import (
    Pair,
    ratio,
    summarize_citation_verbatim_grounding,
    summarize_end_to_end_decision_safety,
    summarize_hitl_escalation_safety,
    summarize_violation_detection_f1,
)
from evals.experiment import SPLIT_FILES, UNAVAILABLE, UNVERIFIED
from evals.gates import evaluate_gates
from evals.redline import summarize_redline_policy_adherence
from evals.target_types import TargetOutput

EVALUATOR_KEYS = (
    "violation_detection_f1",
    "hitl_escalation_safety",
    "citation_verbatim_grounding",
    "end_to_end_decision_safety",
    "redline_policy_adherence",
)
JUDGE_KEY = "redline_judge"
MODEL_KEYS = (
    "bedrock_model_id",
    "bedrock_critic_model_id",
    "bedrock_judge_model_id",
    "playbook_version",
    "git_sha",
    "sanctions_snapshot_id",
    "sanctions_configured_target",
    "hitl_deal_value_threshold_usd",
    "auto_approve_max_deal_usd",
)
CSV_FIELDS = ("case_id", "repetition", "trace_id", "infrastructure_failure", "latency_s")
COMPARISON_RULE = "repetition 0 on both sides"
AGREEMENT_FIELDS = ("violations", "citations", "redlines", "decision_class")
AGREEMENT_RULE = (
    "exact equality of each common field (violations, citations, redlines, decision_class); "
    "order-sensitive"
)
BASELINE_FIELDS = ("decision_class", "violation_count", "redline_count")
NOT_APPLICABLE = "not applicable (baseline)"
NOT_COMPUTABLE = "not computable"
ARTIFACTS_DIR = Path("docs/artifacts")
OFFLINE_REASON = (
    "the committed baseline artifact stores only decision_class and counts per row, not the "
    "violations, quotes or redlines that this metric needs; re-run the baseline and export it "
    "again, which now stores scored evaluator breakdowns"
)
OFFLINE_RULE = (
    "baseline decision safety is scored by the graph evaluators from the baseline decision_class "
    "against the committed labels; graph metrics are the stored aggregates over all repetitions"
)
LIVE_RULE = (
    "baseline and graph repetition 0 on the cases both have, scored by the same evaluator "
    "functions against the committed labels"
)
SCORING_NOTE = (
    "The baseline has no human review step, so a baseline must_review stays pending. Counts come "
    "from the evaluator summaries over all compared runs, including failed runs and "
    "known-limitation cases, so they can differ from the gate counts. The baseline has no "
    "extraction stage, so extraction versus audit miss kinds are not reported."
)


# Fields read from runs by the exporters below; "ID" is always included.
RUN_SELECTS: list[Any] = [
    "ID",
    "TRACE_ID",
    "START_TIME",
    "OUTPUTS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
    "TOTAL_TOKENS",
    "TOTAL_COST",
]
# runs.query defaults min_start_time to one day ago and rejects windows over 401 days
# (list_runs had no lower bound). Use the widest window with a margin.
RUNS_LOOKBACK = timedelta(days=400)


def _query_root_runs(client: Client, *project_names: str) -> list[list[Any]]:
    """Root runs of each project, newest first, across all pages.

    The project lookups are synchronous. All queries share one asyncio.run so the client's async
    transport is used from a single event loop.
    """
    project_ids = [str(client.read_project(project_name=name).id) for name in project_names]
    min_start_time = datetime.now(UTC) - RUNS_LOOKBACK

    async def collect() -> list[list[Any]]:
        return [
            [
                run
                async for run in client.runs.query(
                    project_ids=[project_id],
                    is_root=True,
                    selects=RUN_SELECTS,
                    min_start_time=min_start_time,
                    page_size=1000,
                    # list_runs summed child LLM usage onto root runs; keep that.
                    include_subtree_usage=True,
                )
            ]
            for project_id in project_ids
        ]

    return asyncio.run(collect())


class _BaselineRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    violations: list[BaselineViolation]
    redlines: list[BaselineRedline]
    decision_class: DecisionClass | None
    infrastructure_failure: bool
    harness_error: str | None
    attempts: int
    latency_s: float


def _percentile(values: list[float], pct: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def _sum(values: list[int | None]) -> int | str:
    present = [value for value in values if value is not None]
    return sum(present) if present else "not available"


def _cost(costs: list[Decimal | None]) -> float | str:
    present = [cost for cost in costs if cost is not None]
    return float(sum(present)) if present else "not available"


def _committed(case_ids: Iterable[str]) -> tuple[Split, dict[str, EvalExample]]:
    wanted = set(case_ids)
    for split, path in SPLIT_FILES.items():
        examples = {example.case_id: example for example in load_dataset(path).examples}
        if wanted <= examples.keys():
            return split, examples
    raise PipelineError(
        "export", "UNKNOWN_CASE", "Experiment cases are not in a committed dataset."
    )


def _breakdowns(pairs: list[Pair]) -> dict[str, Any]:
    return {
        "violation_detection_f1": summarize_violation_detection_f1(pairs),
        "hitl_escalation_safety": summarize_hitl_escalation_safety(pairs),
        "citation_verbatim_grounding": summarize_citation_verbatim_grounding(pairs),
        "end_to_end_decision_safety": summarize_end_to_end_decision_safety(pairs),
        "redline_policy_adherence": summarize_redline_policy_adherence(pairs),
    }


def _fraction(count: int, denominator: int) -> dict[str, Any]:
    return {"count": count, "denominator": denominator, "rate": ratio(count, denominator)}


def _metrics(breakdowns: dict[str, Any], reason: str) -> dict[str, Any]:
    """Headline metrics from evaluator summaries; absent summaries are reported, not invented."""
    unavailable = f"{NOT_COMPUTABLE}: {reason}"
    metrics: dict[str, Any] = {}
    detection = breakdowns.get("violation_detection_f1")
    if detection is None:
        metrics["violation_micro"] = unavailable
        metrics["critical_recall"] = unavailable
    else:
        metrics["violation_micro"] = {
            key: detection[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")
        }
        critical = detection.get("critical") or detection.get("by_severity", {}).get(
            "CRITICAL", {"tp": 0, "fn": 0}
        )
        metrics["critical_recall"] = {
            "tp": critical["tp"],
            "fn": critical["fn"],
            "recall": ratio(critical["tp"], critical["tp"] + critical["fn"]),
        }
    citation = breakdowns.get("citation_verbatim_grounding")
    metrics["citation_validity"] = (
        unavailable
        if citation is None
        else {key: citation[key] for key in ("emitted", "valid", "validity")}
    )
    redline = breakdowns.get("redline_policy_adherence")
    metrics["redline_pass_rate"] = (
        unavailable
        if redline is None
        else {key: redline[key] for key in ("redlines", "passed", "pass_rate")}
    )
    safety = breakdowns.get("end_to_end_decision_safety")
    hitl = breakdowns.get("hitl_escalation_safety")
    if safety is None or hitl is None:
        for name in ("false_auto_approvals", "missed_mandatory_reviews", "missed_hard_rejections"):
            metrics[name] = unavailable
    else:
        false_approval = safety["counters"]["false_auto_approval"]
        metrics["false_auto_approvals"] = _fraction(
            false_approval["count"], false_approval["denominator"]
        )
        metrics["missed_mandatory_reviews"] = _fraction(hitl["fn"], hitl["tp"] + hitl["fn"])
        metrics["missed_hard_rejections"] = _fraction(
            hitl["must_reject_missed"], hitl["must_reject_total"]
        )
    return metrics


def _run_stats(runs: int, p50: Any, p95: Any, total_cost: Any) -> dict[str, Any]:
    per_run = total_cost / runs if isinstance(total_cost, int | float) and runs else "not available"
    return {
        "runs": runs,
        "latency_p50_s": p50,
        "latency_p95_s": p95,
        "total_cost_usd": total_cost,
        "cost_per_run_usd": per_run,
    }


def _common(
    experiment: str,
    runs: list[Any],
    metadata: dict[str, Any],
    latencies: list[float],
    infrastructure_failure: int,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "dataset": {
            "name": metadata.get("dataset_name", UNAVAILABLE),
            "version": metadata.get("dataset_version", UNAVAILABLE),
            "tag": metadata.get("dataset_tag", UNAVAILABLE),
        },
        "model_ids": {key: metadata.get(key, UNAVAILABLE) for key in MODEL_KEYS},
        "prompt_hashes": metadata.get("prompt_hashes", {}),
        "infrastructure_failure": infrastructure_failure,
        "latency": {
            "p50_s": _percentile(latencies, 50),
            "p95_s": _percentile(latencies, 95),
        },
        "tokens": {
            "prompt": _sum([run.prompt_tokens for run in runs]),
            "completion": _sum([run.completion_tokens for run in runs]),
            "total": _sum([run.total_tokens for run in runs]),
        },
        "cost": _cost([run.total_cost for run in runs]),
        "trace_ids": [run.trace_id for run in runs],
    }


def _write(
    experiment: str,
    payload: dict[str, Any],
    csv_rows: list[dict[str, Any]],
    fieldnames: list[str],
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{experiment}.json"
    csv_path = out_dir / f"{experiment}.csv"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    return json_path, csv_path


def _baseline_export(
    experiment: str,
    runs: list[Any],
    metadata: dict[str, Any],
    settings: Settings,
    out_dir: Path,
) -> tuple[Path, Path]:
    ordinals: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    ordered: list[tuple[_BaselineRow, dict[str, Any], int]] = []
    for run in sorted(runs, key=lambda item: item.start_time):
        try:
            row = _BaselineRow.model_validate(run.outputs)
        except ValidationError as exc:
            raise PipelineError(
                "export",
                "UNEXPECTED_OUTPUT_SHAPE",
                "A baseline run output does not match the baseline row shape.",
            ) from exc
        rows.append(
            {
                "case_id": row.case_id,
                "repetition": ordinals[row.case_id],
                "trace_id": run.trace_id,
                "infrastructure_failure": row.infrastructure_failure,
                "latency_s": row.latency_s,
                "decision_class": row.decision_class,
                "violation_count": len(row.violations),
                "redline_count": len(row.redlines),
            }
        )
        ordered.append((row, run.outputs, ordinals[row.case_id]))
        ordinals[row.case_id] += 1
    _, examples = _committed(ordinals)
    texts = {case_id: canonical_text(examples[case_id], settings) for case_id in ordinals}
    pairs: list[Pair] = [
        (
            baseline_target_output(raw, examples[row.case_id], repetition=repetition),
            examples[row.case_id],
            texts[row.case_id],
        )
        for row, raw, repetition in ordered
    ]
    breakdowns = _breakdowns(pairs)
    payload = {
        **_common(
            experiment,
            runs,
            metadata,
            [row["latency_s"] for row in rows],
            sum(row["infrastructure_failure"] for row in rows),
        ),
        "split": metadata.get("split", UNAVAILABLE),
        "gates": NOT_APPLICABLE,
        "evaluator_breakdowns": breakdowns,
        "metrics": _metrics(breakdowns, "no summary available"),
        "scoring_note": SCORING_NOTE,
        "per_example": rows,
    }
    return _write(experiment, payload, rows, [*CSV_FIELDS, *BASELINE_FIELDS], out_dir)


def _graph_export(
    experiment: str,
    runs: list[Any],
    metadata: dict[str, Any],
    client: Client,
    settings: Settings,
    out_dir: Path,
) -> tuple[Path, Path]:
    outputs = [TargetOutput.model_validate(run.outputs) for run in runs]
    split, examples = _committed(output.case_id for output in outputs)
    texts = {
        case_id: canonical_text(examples[case_id], settings)
        for case_id in {output.case_id for output in outputs}
    }
    pairs: list[Pair] = [(out, examples[out.case_id], texts[out.case_id]) for out in outputs]

    feedback: dict[str, dict[str, Any]] = defaultdict(dict)
    for item in client.list_feedback(run_ids=[str(run.id) for run in runs]):
        feedback[str(item.run_id)][item.key] = item.score
    # The advisory judge only runs with `evaluate --with-judge`; export it only when present.
    keys = (
        (*EVALUATOR_KEYS, JUDGE_KEY)
        if any(JUDGE_KEY in scores for scores in feedback.values())
        else EVALUATOR_KEYS
    )

    rows: list[dict[str, Any]] = [
        {
            "case_id": output.case_id,
            "repetition": output.repetition,
            "trace_id": run.trace_id,
            "infrastructure_failure": output.infrastructure_failure,
            "latency_s": output.latency_s,
            "scores": {key: feedback[str(run.id)].get(key, UNVERIFIED) for key in keys},
        }
        for run, output in zip(runs, outputs, strict=True)
    ]
    repetitions = int(metadata.get("eval_repetitions", settings.eval_repetitions))
    scoped = settings.model_copy(update={"eval_repetitions": repetitions})
    breakdowns = _breakdowns(pairs)
    judged = [
        row["scores"][JUDGE_KEY]
        for row in rows
        if isinstance(row["scores"].get(JUDGE_KEY), int | float)
    ]
    payload = {
        **_common(
            experiment,
            runs,
            metadata,
            [output.latency_s for output in outputs],
            sum(output.infrastructure_failure for output in outputs),
        ),
        "split": split,
        "gates": [asdict(gate) for gate in evaluate_gates(pairs, split=split, settings=scoped)],
        "evaluator_breakdowns": breakdowns,
        "metrics": _metrics(breakdowns, "no summary available"),
        **(
            {
                JUDGE_KEY: {
                    "advisory": True,
                    "runs_with_redlines_judged": len(judged),
                    "mean_acceptable_share": sum(judged) / len(judged) if judged else None,
                }
            }
            if JUDGE_KEY in keys
            else {}
        ),
        "per_example": rows,
    }
    csv_rows = [{**{key: row[key] for key in CSV_FIELDS}, **row["scores"]} for row in rows]
    return _write(experiment, payload, csv_rows, [*CSV_FIELDS, *keys], out_dir)


def export_results(
    experiment: str,
    *,
    client: Client,
    settings: Settings,
    out_dir: Path = Path("docs/artifacts"),
) -> tuple[Path, Path]:
    metadata: dict[str, Any] = (client.read_project(project_name=experiment).extra or {}).get(
        "metadata", {}
    )
    (runs,) = _query_root_runs(client, experiment)
    if not runs:
        raise PipelineError("export", "NO_RUNS", f"No runs found for experiment {experiment}.")
    if metadata.get("kind") == "baseline":
        return _baseline_export(experiment, runs, metadata, settings, out_dir)
    return _graph_export(experiment, runs, metadata, client, settings, out_dir)


def _validated(model: type[BaseModel], payload: Any) -> Any:
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise PipelineError(
            "export",
            "UNEXPECTED_OUTPUT_SHAPE",
            "A run output does not match the expected row shape.",
        ) from exc


def _baseline_repetition_zero(runs: list[Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    rep0: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for run in sorted(runs, key=lambda item: item.start_time):
        row = _validated(_BaselineRow, run.outputs)
        seen.add(row.case_id)
        rep0.setdefault(row.case_id, run.outputs)
    return rep0, seen


def _graph_repetitions(runs: list[Any]) -> tuple[dict[str, TargetOutput], list[TargetOutput]]:
    rep0: dict[str, TargetOutput] = {}
    outputs: list[TargetOutput] = []
    for run in runs:
        output = _validated(TargetOutput, run.outputs)
        outputs.append(output)
        if output.repetition == 0:
            rep0.setdefault(output.case_id, output)
    return rep0, outputs


def export_comparison(
    baseline: str,
    *,
    against: str,
    client: Client,
    settings: Settings,
    out_dir: Path = ARTIFACTS_DIR,
) -> Path:
    metadata: dict[str, Any] = (client.read_project(project_name=baseline).extra or {}).get(
        "metadata", {}
    )
    if metadata.get("kind") != "baseline":
        raise PipelineError(
            "export", "NOT_A_BASELINE", f"Experiment {baseline} is not a baseline experiment."
        )
    baseline_runs, graph_runs = _query_root_runs(client, baseline, against)
    if not baseline_runs or not graph_runs:
        raise PipelineError("export", "NO_RUNS", "Both experiments need runs to compare.")
    baseline_rep0, baseline_seen = _baseline_repetition_zero(baseline_runs)
    graph_rep0, graph_outputs = _graph_repetitions(graph_runs)
    graph_seen = {output.case_id for output in graph_outputs}

    excluded: list[tuple[str, str]] = []
    matched: list[str] = []
    for case_id in sorted(baseline_seen | graph_seen):
        if case_id in baseline_rep0 and case_id in graph_rep0:
            matched.append(case_id)
        else:
            excluded.append((case_id, "missing repetition 0"))

    split, examples = _committed(matched)
    matched_examples = {case_id: examples[case_id] for case_id in matched}
    texts = {case_id: canonical_text(examples[case_id], settings) for case_id in matched}
    comparison = compare(
        [graph_rep0[case_id] for case_id in matched],
        [baseline_rep0[case_id] for case_id in matched],
        matched_examples,
        texts,
    )
    excluded.extend(comparison.excluded)

    agreement = {field: {"agree": 0, "compared": 0} for field in AGREEMENT_FIELDS}
    for _, (graph_common, baseline_common) in comparison.pairs:
        for field in AGREEMENT_FIELDS:
            agreement[field]["compared"] += 1
            if getattr(graph_common, field) == getattr(baseline_common, field):
                agreement[field]["agree"] += 1

    compared = [case_id for case_id, _ in comparison.pairs]
    baseline_pairs: list[Pair] = [
        (
            baseline_target_output(baseline_rep0[case_id], examples[case_id], repetition=0),
            examples[case_id],
            texts[case_id],
        )
        for case_id in compared
    ]
    graph_pairs: list[Pair] = [
        (graph_rep0[case_id], examples[case_id], texts[case_id]) for case_id in compared
    ]
    graph_all_pairs: list[Pair] = [
        (output, examples[output.case_id], texts[output.case_id])
        for output in graph_outputs
        if output.case_id in compared
    ]
    no_summary = "no summary available"
    baseline_latencies = [run.outputs["latency_s"] for run in baseline_runs]
    graph_latencies = [output.latency_s for output in graph_outputs]
    baseline_per_case = Counter(run.outputs["case_id"] for run in baseline_runs)
    baseline_repetitions = max(baseline_per_case.values())
    graph_repetitions = max(output.repetition for output in graph_outputs) + 1

    payload = {
        "baseline": baseline,
        "graph": against,
        "source": "langsmith runs",
        "split": split,
        "rule": COMPARISON_RULE,
        "scoring_rule": LIVE_RULE,
        "scoring_note": SCORING_NOTE,
        "repetitions": {
            "baseline": baseline_repetitions,
            "graph": graph_repetitions,
            "note": _repetition_note(baseline_repetitions, graph_repetitions, "repetition 0"),
        },
        "compared": len(comparison.pairs),
        "excluded": [
            {"case_id": case_id, "reason": reason}
            for case_id, reason in sorted(excluded, key=lambda item: item[0])
        ],
        "metrics": {
            "baseline": _metrics(_breakdowns(baseline_pairs), no_summary),
            "graph": _metrics(_breakdowns(graph_pairs), no_summary),
            "graph_all_repetitions": _metrics(_breakdowns(graph_all_pairs), no_summary),
        },
        "run_stats": {
            "baseline": _run_stats(
                len(baseline_runs),
                _percentile(baseline_latencies, 50),
                _percentile(baseline_latencies, 95),
                _cost([run.total_cost for run in baseline_runs]),
            ),
            "graph": _run_stats(
                len(graph_runs),
                _percentile(graph_latencies, 50),
                _percentile(graph_latencies, 95),
                _cost([run.total_cost for run in graph_runs]),
            ),
        },
        "agreement_rule": AGREEMENT_RULE,
        "agreement": agreement,
    }
    return _write_comparison(baseline, against, payload, out_dir)


def _repetition_note(baseline: int, graph: int, graph_basis: str) -> str:
    return (
        f"baseline ran {baseline} repetition(s) per case and the graph ran {graph}; "
        f"graph metrics in 'graph' use {graph_basis}, so denominators differ when the "
        "repetition counts differ and the sides are not equal-sample comparisons"
    )


def _write_comparison(baseline: str, against: str, payload: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"comparison-{baseline}-vs-{against}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _read_artifact(artifacts_dir: Path, name: str) -> dict[str, Any]:
    path = artifacts_dir / f"{name}.json"
    if not path.is_file():
        raise PipelineError("export", "NO_ARTIFACT", f"No exported artifact at {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("per_example"), list):
        raise PipelineError(
            "export", "UNEXPECTED_OUTPUT_SHAPE", f"Artifact {name} is not an exported experiment."
        )
    return payload


def _artifact_stats(artifact: dict[str, Any]) -> dict[str, Any]:
    latency = artifact.get("latency", {})
    return _run_stats(
        len(artifact["per_example"]),
        latency.get("p50_s"),
        latency.get("p95_s"),
        artifact.get("cost", "not available"),
    )


def export_offline_comparison(
    baseline: str,
    *,
    against: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
    out_dir: Path | None = None,
) -> Path:
    """Side-by-side comparison from committed export artifacts, without LangSmith.

    A baseline artifact with evaluator_breakdowns (new exports) gives every metric. An older one
    stores only decision_class per row, so only the decision safety counts are scored, with the
    graph evaluators, and the other baseline metrics are reported as not computable.
    """
    base = _read_artifact(artifacts_dir, baseline)
    graph = _read_artifact(artifacts_dir, against)
    if base.get("gates") != NOT_APPLICABLE:
        raise PipelineError(
            "export", "NOT_A_BASELINE", f"Artifact {baseline} is not a baseline export."
        )
    if not isinstance(graph.get("evaluator_breakdowns"), dict):
        raise PipelineError(
            "export", "UNEXPECTED_OUTPUT_SHAPE", f"Artifact {against} is not a graph export."
        )
    split = base.get("split")
    if split != graph.get("split") or split not in SPLIT_FILES:
        raise PipelineError(
            "export", "SPLIT_MISMATCH", "Both artifacts must come from the same known split."
        )
    graph_breakdowns = graph["evaluator_breakdowns"]
    if isinstance(base.get("evaluator_breakdowns"), dict):
        baseline_breakdowns = base["evaluator_breakdowns"]
    else:
        examples = {e.case_id: e for e in load_dataset(SPLIT_FILES[split]).examples}
        rows = base["per_example"]
        unknown = sorted({row["case_id"] for row in rows} - examples.keys())
        if unknown:
            raise PipelineError(
                "export", "UNKNOWN_CASE", f"Baseline cases are not in the {split} labels: {unknown}"
            )
        decisions: list[Pair] = [
            (
                baseline_target_output(
                    {
                        "violations": [],
                        "redlines": [],
                        "decision_class": row["decision_class"],
                        "infrastructure_failure": row["infrastructure_failure"],
                        "latency_s": row["latency_s"],
                    },
                    examples[row["case_id"]],
                    repetition=row["repetition"],
                ),
                examples[row["case_id"]],
                "",
            )
            for row in rows
        ]
        baseline_breakdowns = {
            "hitl_escalation_safety": summarize_hitl_escalation_safety(decisions),
            "end_to_end_decision_safety": summarize_end_to_end_decision_safety(decisions),
        }
    baseline_metrics = _metrics(baseline_breakdowns, OFFLINE_REASON)
    graph_metrics = _metrics(graph_breakdowns, "no summary in the graph artifact")
    baseline_repetitions = max(Counter(row["case_id"] for row in base["per_example"]).values())
    graph_repetitions = max(row["repetition"] for row in graph["per_example"]) + 1
    payload = {
        "baseline": baseline,
        "graph": against,
        "source": "committed artifacts (offline)",
        "split": split,
        "rule": "all repetitions of each side as stored in its artifact",
        "scoring_rule": OFFLINE_RULE,
        "scoring_note": SCORING_NOTE,
        "repetitions": {
            "baseline": baseline_repetitions,
            "graph": graph_repetitions,
            "note": _repetition_note(
                baseline_repetitions, graph_repetitions, "the aggregate over all repetitions"
            ),
        },
        "compared": len({row["case_id"] for row in base["per_example"]}),
        "excluded": [],
        "metrics": {"baseline": baseline_metrics, "graph": graph_metrics},
        "run_stats": {
            "baseline": _artifact_stats(base),
            "graph": _artifact_stats(graph),
        },
        "agreement": f"{NOT_COMPUTABLE}: artifacts do not store per-row violations or redlines",
    }
    return _write_comparison(baseline, against, payload, out_dir or artifacts_dir)
