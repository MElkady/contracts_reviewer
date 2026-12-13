from pydantic import BaseModel, ConfigDict, Field

from contract_reviewer.models.schemas import (
    ExtractedClause,
    FinalStatus,
    ModelRetry,
    PolicyViolation,
    RedlineProposal,
    RuleAssessment,
    RunStatus,
    ToolCallRecord,
)


class StageOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_status: RunStatus
    final_status: FinalStatus | None
    hitl_reasons: list[str]
    review_version: int
    error_stage: str | None
    error_code: str | None
    langsmith_trace_id: str | None


class TargetOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    thread_id: str
    repetition: int
    initial: StageOutcome
    terminal: StageOutcome
    resumed: bool
    extracted_clauses: list[ExtractedClause]
    violations: list[PolicyViolation]
    rule_assessments: list[RuleAssessment]
    redlines: list[RedlineProposal]
    sanctions_status: str | None
    sanctions_basis: str | None
    coverage_complete: bool
    infrastructure_failure: bool
    attempts: int
    latency_s: float
    harness_error: str | None
    model_retries: list[ModelRetry] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
