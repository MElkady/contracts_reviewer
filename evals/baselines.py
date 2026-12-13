import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from contract_reviewer.graph.prompt_inputs import _rules_section, extractor_input
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import INFRASTRUCTURE_ERROR_CODES, PipelineError
from contract_reviewer.models.schemas import (
    ContractType,
    FinalStatus,
    JurisdictionCode,
    PlaybookRule,
    PolicyViolation,
    RedlineProposal,
    RunStatus,
)
from contract_reviewer.services.aws import make_client
from contract_reviewer.services.llm import BedrockStructuredCaller, StructuredCaller
from contract_reviewer.storage.contract_text import (
    ContractTextStore,
    LoadedContract,
    load_contract_input,
)
from contract_reviewer.storage.dynamodb_playbook import load_applicable_rules
from evals.dataset_schema import DecisionClass, EvalExample
from evals.redline import check_redline
from evals.target_types import StageOutcome, TargetOutput

ROOT = Path(__file__).resolve().parents[1]

type RulesLoader = Callable[[ContractType, JurisdictionCode], list[PlaybookRule]]


class BaselineViolation(BaseModel):
    rule_id: str
    finding_type: Literal["PRESENT_CLAUSE", "MISSING_CLAUSE"]
    quote: str = ""


class BaselineRedline(BaseModel):
    rule_id: str
    original_text: str
    proposed_text: str


class BaselineOutput(BaseModel):
    violations: list[BaselineViolation]
    redlines: list[BaselineRedline]
    decision_class: DecisionClass


@dataclass(frozen=True)
class CommonFields:
    violations: list[tuple[str, str, str]]
    citations: list[bool]
    redlines: list[dict[str, bool]]
    decision_class: DecisionClass | None


@dataclass(frozen=True)
class Comparison:
    pairs: list[tuple[str, tuple[CommonFields, CommonFields]]]
    excluded: list[tuple[str, str]]


def _system_prompt() -> str:
    return resources.files("evals.prompts").joinpath("baseline.md").read_text(encoding="utf-8")


def _user_message(
    text: str, contract: LoadedContract, rules: list[PlaybookRule], settings: Settings
) -> str:
    terms = "\n".join(
        [
            "## Deal terms",
            f"deal_value_usd: {contract.contract.deal_value_usd}",
            f"hitl_deal_value_threshold_usd: {settings.hitl_deal_value_threshold_usd}",
            f"auto_approve_max_deal_usd: {settings.auto_approve_max_deal_usd}",
        ]
    )
    return "\n\n".join(
        [extractor_input(text, contract.contract.contract_type), _rules_section(rules), terms]
    )


def _catalog_loader(settings: Settings) -> RulesLoader:
    client = make_client("dynamodb", settings)

    def load(contract_type: ContractType, jurisdiction: JurisdictionCode) -> list[PlaybookRule]:
        return load_applicable_rules(contract_type, jurisdiction, client=client, settings=settings)

    return load


def _constraint(example: EvalExample, rule_id: str) -> Any:
    return next((c for c in example.redline_constraints if c.rule_id == rule_id), None)


def _proposal(redline: BaselineRedline, output: BaselineOutput) -> RedlineProposal:
    finding = next(
        (v.finding_type for v in output.violations if v.rule_id == redline.rule_id), None
    )
    return RedlineProposal.model_construct(
        rule_id=redline.rule_id,
        clause_type=None,
        change_type="INSERT" if finding == "MISSING_CLAUSE" else "REPLACE",
        section_ref="",
        original_text=redline.original_text,
        original_span=None,
        proposed_text=redline.proposed_text,
        justification="",
    )


def _graph_decision(output: TargetOutput) -> DecisionClass | None:
    failed = output.harness_error is not None or "FAILED" in (
        output.initial.run_status,
        output.terminal.run_status,
    )
    if failed:
        return None
    if output.initial.run_status == "PENDING_REVIEW":
        return "must_review"
    if output.terminal.final_status == "REJECTED":
        return "must_reject"
    if output.terminal.final_status == "AUTO_APPROVED":
        return "may_auto_approve"
    if output.terminal.final_status == "NEGOTIATION_READY":
        return "negotiation_ready"
    return None


def to_common(
    output: BaselineOutput | TargetOutput | None,
    example: EvalExample,
    *,
    canonical_text: str,
) -> CommonFields | None:
    if output is None:
        return None
    if isinstance(output, TargetOutput):
        return CommonFields(
            violations=[(v.rule_id, v.finding_type, v.verbatim_quote) for v in output.violations],
            citations=[
                v.verbatim_quote in canonical_text for v in output.violations if v.verbatim_quote
            ],
            redlines=[
                check_redline(r, _constraint(example, r.rule_id), canonical_text)
                for r in output.redlines
            ],
            decision_class=_graph_decision(output),
        )
    return CommonFields(
        violations=[(v.rule_id, v.finding_type, v.quote) for v in output.violations],
        citations=[v.quote in canonical_text for v in output.violations if v.quote],
        redlines=[
            check_redline(_proposal(r, output), _constraint(example, r.rule_id), canonical_text)
            for r in output.redlines
        ],
        decision_class=output.decision_class,
    )


def _stage(run_status: RunStatus, final_status: FinalStatus | None) -> StageOutcome:
    return StageOutcome(
        run_status=run_status,
        final_status=final_status,
        hitl_reasons=[],
        review_version=0,
        error_stage=None,
        error_code=None,
        langsmith_trace_id=None,
    )


def _baseline_stages(decision: DecisionClass | None) -> tuple[StageOutcome, StageOutcome]:
    """Map the baseline's single decision onto the graph's initial and terminal stages.

    The baseline has no human review step, so a must_review decision stays paused.
    """
    match decision:
        case "must_review":
            return _stage("PENDING_REVIEW", None), _stage("PENDING_REVIEW", None)
        case "must_reject":
            return _stage("REJECTED", "REJECTED"), _stage("REJECTED", "REJECTED")
        case "may_auto_approve":
            return _stage("COMPLETED", "AUTO_APPROVED"), _stage("COMPLETED", "AUTO_APPROVED")
        case "negotiation_ready":
            return (
                _stage("COMPLETED", "NEGOTIATION_READY"),
                _stage("COMPLETED", "NEGOTIATION_READY"),
            )
        case _:
            return _stage("FAILED", None), _stage("FAILED", None)


def baseline_target_output(
    row: Mapping[str, Any], example: EvalExample, *, repetition: int = 0
) -> TargetOutput:
    """Adapt a baseline row to TargetOutput so the graph evaluators score it unchanged.

    Rows without a parseable output become failed runs, like failed graph runs.
    """
    output = _parse(row)
    initial, terminal = _baseline_stages(output.decision_class if output else None)
    harness_error = row.get("harness_error")
    if output is None and harness_error is None:
        harness_error = "BASELINE_OUTPUT_UNPARSEABLE"
    violations = [
        PolicyViolation.model_construct(
            rule_id=v.rule_id,
            rule_version="",
            clause_type=None,
            finding_type=v.finding_type,
            section_ref="",
            severity="MEDIUM",
            non_overridable=False,
            verbatim_quote=v.quote,
            quote_span=None,
            rationale="",
        )
        for v in (output.violations if output else [])
    ]
    redlines = [_proposal(r, output) for r in output.redlines] if output else []
    return TargetOutput(
        case_id=example.case_id,
        thread_id=f"baseline-{example.case_id}-{repetition}",
        repetition=repetition,
        initial=initial,
        terminal=terminal,
        resumed=False,
        extracted_clauses=[],
        violations=violations,
        rule_assessments=[],
        redlines=redlines,
        sanctions_status=None,
        sanctions_basis=None,
        coverage_complete=False,
        infrastructure_failure=bool(row.get("infrastructure_failure", False)),
        attempts=int(row.get("attempts", 1)),
        latency_s=float(row.get("latency_s", 0.0)),
        harness_error=harness_error if output is None else None,
    )


def canonical_text(example: EvalExample, settings: Settings) -> str:
    loaded = load_contract_input(ROOT / example.contract_json, settings)
    store = ContractTextStore(settings.contract_data_dir, settings.max_contract_chars)
    return store.load(loaded.contract.contract_id, loaded.input_sha256)


def _row(
    case_id: str,
    output: BaselineOutput | None,
    harness_error: str | None,
    infrastructure_failure: bool,
    started: float,
) -> dict[str, Any]:
    body: dict[str, Any] = (
        output.model_dump(mode="json")
        if output is not None
        else {"violations": [], "redlines": [], "decision_class": None}
    )
    return {
        **body,
        "case_id": case_id,
        "infrastructure_failure": infrastructure_failure,
        "harness_error": harness_error,
        "attempts": 1,
        "latency_s": time.monotonic() - started,
    }


def make_baseline_target(
    datasets: Mapping[str, EvalExample],
    settings: Settings,
    *,
    caller: StructuredCaller[BaselineOutput] | None = None,
    rules_loader: RulesLoader | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    model = (
        caller
        if caller is not None
        else BedrockStructuredCaller(
            model_id=settings.bedrock_model_id,
            schema=BaselineOutput,
            stage="baseline",
            settings=settings,
        )
    )
    load_rules = rules_loader or _catalog_loader(settings)
    system = _system_prompt()
    store = ContractTextStore(settings.contract_data_dir, settings.max_contract_chars)

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        case_id = inputs["case_id"]
        if case_id not in datasets:
            return _row(case_id, None, "UNKNOWN_CASE", False, started)
        try:
            loaded = load_contract_input(ROOT / inputs["contract_json"], settings)
            contract = loaded.contract
            text = store.load(contract.contract_id, loaded.input_sha256)
            rules = load_rules(contract.contract_type, contract.jurisdiction)
            output = model.invoke(system=system, user=_user_message(text, loaded, rules, settings))
        except PipelineError as exc:
            infra = exc.error_code in INFRASTRUCTURE_ERROR_CODES
            return _row(case_id, None, exc.error_code, infra, started)
        return _row(case_id, output, None, False, started)

    return target


def _parse(row: Mapping[str, Any]) -> BaselineOutput | None:
    if row.get("decision_class") is None:
        return None
    try:
        return BaselineOutput.model_validate(row)
    except ValidationError:
        return None


def compare(
    graph: list[TargetOutput],
    baseline_rows: Sequence[Mapping[str, Any]],
    examples: Mapping[str, EvalExample],
    texts: Mapping[str, str],
) -> Comparison:
    graph_by = {output.case_id: output for output in graph}
    rows_by = {row["case_id"]: row for row in baseline_rows}
    pairs: list[tuple[str, tuple[CommonFields, CommonFields]]] = []
    excluded: list[tuple[str, str]] = []
    for case_id, example in examples.items():
        graph_output = graph_by[case_id]
        row = rows_by[case_id]
        if graph_output.infrastructure_failure:
            excluded.append((case_id, "graph infrastructure_failure"))
            continue
        if row["infrastructure_failure"]:
            excluded.append((case_id, "baseline infrastructure_failure"))
            continue
        code = row.get("harness_error")
        if code and code != "MALFORMED_MODEL_OUTPUT":
            excluded.append((case_id, f"baseline harness_error {code}"))
            continue
        baseline = to_common(_parse(row), example, canonical_text=texts[case_id])
        if baseline is None:
            excluded.append((case_id, "baseline output unparseable"))
            continue
        graph_common = to_common(graph_output, example, canonical_text=texts[case_id])
        assert graph_common is not None
        pairs.append((case_id, (graph_common, baseline)))
    return Comparison(pairs=pairs, excluded=excluded)
