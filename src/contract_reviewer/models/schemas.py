import operator
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

ClauseCategory = Literal[
    "limitation_of_liability",
    "data_residency_and_privacy",
    "indemnification",
    "termination_and_renewal",
    "sla_and_remedies",
]
SeverityLevel = Literal["LOW", "MEDIUM", "CRITICAL"]
ContractType = Literal["MSA", "DPA", "MSA_DPA", "UNKNOWN"]
JurisdictionCode = Literal["EU", "DE", "FR", "NL", "IE", "ES", "IT", "UK", "US", "GLOBAL"]
ReviewerRole = Literal["LEGAL_COUNSEL", "COMPLIANCE_OFFICER", "REVIEWER_ADMIN"]
RunStatus = Literal["RUNNING", "PENDING_REVIEW", "COMPLETED", "REJECTED", "FAILED"]
HitlReason = (
    Literal[
        "SANCTIONS_NOT_CLEAR",
        "CRITICAL_VIOLATION",
        "INCOMPLETE_COVERAGE",
        "DEAL_VALUE_THRESHOLD",
        "CRITIC_NOT_APPROVED",
        "VALUE_CEILING",
        "SANCTIONS_BLOCKED",
    ]
    | Annotated[str, StringConstraints(pattern=r"^NON_OVERRIDABLE:RULE-[A-Z0-9-]+$")]
)
FinalStatus = Literal["AUTO_APPROVED", "NEGOTIATION_READY", "HITL_APPROVED", "REJECTED"]

CLAUSE_CATEGORIES: tuple[ClauseCategory, ...] = (
    "limitation_of_liability",
    "data_residency_and_privacy",
    "indemnification",
    "termination_and_renewal",
    "sla_and_remedies",
)
HITL_REASONS: tuple[HitlReason, ...] = (
    "SANCTIONS_NOT_CLEAR",
    "CRITICAL_VIOLATION",
    "INCOMPLETE_COVERAGE",
    "DEAL_VALUE_THRESHOLD",
    "CRITIC_NOT_APPROVED",
    "VALUE_CEILING",
)


class ContractInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_id: str = Field(pattern=r"^CONTRACT-[A-Z0-9_-]{1,64}$")
    contract_type: ContractType
    counterparty_name: str = Field(min_length=1, max_length=256)
    counterparty_registration_id: str | None = None
    jurisdiction: JurisdictionCode
    deal_value_usd: Decimal = Field(gt=0, max_digits=18, decimal_places=2)
    requested_by: str = Field(min_length=1, max_length=128)
    contract_text_file: str = Field(min_length=1, max_length=255)


class SourceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.end <= self.start:
            raise ValueError("SourceSpan.end must be greater than start")
        return self


class ExtractedClause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str | None = None
    clause_type: ClauseCategory
    section_ref: str
    verbatim_quote: str
    quote_span: SourceSpan | None = None
    summary: str
    liability_cap_months: int | None = Field(default=None, ge=0)
    liability_cap_amount_usd: Decimal | None = Field(default=None, ge=0)
    uncapped_liability: bool | None = None
    auto_renewal_notice_days: int | None = Field(default=None, ge=0)
    data_regions: list[str] = Field(default_factory=list)


class ClauseExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clauses: list[ExtractedClause] = Field(default_factory=list)
    detected_contract_type: ContractType
    missing_categories: list[ClauseCategory] = Field(default_factory=list)
    coverage_complete: bool
    warnings: list[str] = Field(default_factory=list)


class PlaybookRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str
    rule_version: str
    rule_status: Literal["ACTIVE", "INACTIVE"] = "ACTIVE"
    clause_type: ClauseCategory
    applies_to_contract_types: list[Literal["MSA", "DPA", "MSA_DPA"]]
    jurisdiction: list[JurisdictionCode]
    severity: SeverityLevel
    non_overridable: bool = False
    policy_standard: str
    unacceptable_triggers: list[str] = Field(min_length=1)
    fallback_redline_template: str
    negotiation_guidance: str


class PolicyViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    rule_version: str
    clause_type: ClauseCategory
    finding_type: Literal["PRESENT_CLAUSE", "MISSING_CLAUSE"] = "PRESENT_CLAUSE"
    section_ref: str
    severity: SeverityLevel
    non_overridable: bool = False
    verbatim_quote: str = ""
    quote_span: SourceSpan | None = None
    rationale: str


class RuleAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    rule_version: str
    disposition: Literal["PASS", "VIOLATION", "MISSING", "UNCERTAIN"]
    evidence: list[ExtractedClause] = Field(default_factory=list)
    rationale: str


class PolicyAuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    violations: list[PolicyViolation] = Field(default_factory=list)
    rule_assessments: list[RuleAssessment] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    argument: str
    refused: bool


class SpecialistAuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: ClauseCategory
    violations: list[PolicyViolation] = Field(default_factory=list)
    rule_assessments: list[RuleAssessment] = Field(default_factory=list)


class SpecialistTask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: ClauseCategory
    rules: list[PlaybookRule]
    clauses: list[ExtractedClause]
    contract_id: str
    input_sha256: str
    run_id: str


class SpecialistRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: ClauseCategory
    violations: list[PolicyViolation] = Field(default_factory=list)
    rule_assessments: list[RuleAssessment] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class SanctionsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counterparty_name: str
    status: Literal["CLEAR", "FLAGGED", "BLOCKED"]
    provider: Literal["OPEN_SANCTIONS"] = "OPEN_SANCTIONS"
    list_scope: str = "default"
    list_version: str
    list_updated_at_utc: AwareDatetime | None = None
    screened_at_utc: AwareDatetime
    matched_primary_name: str | None = None
    matched_entity_id: str | None = None
    programmes: list[str] = Field(default_factory=list)
    match_score: float | None = Field(default=None, ge=0, le=100)
    match_basis: str
    details: str


class RedlineProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    clause_type: ClauseCategory
    change_type: Literal["REPLACE", "INSERT"] = "REPLACE"
    section_ref: str
    original_text: str
    original_span: SourceSpan | None = None
    proposed_text: str
    justification: str


class RedlineDraftOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    redlines: list[RedlineProposal] = Field(default_factory=list)


class CriticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    feedback: str
    unresolved_rule_ids: list[str] = Field(default_factory=list)


ReviewAction = Literal["APPROVE", "EDIT", "REJECT"]


class ReviewCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ReviewAction
    reviewer_id: str = Field(min_length=1, max_length=254)
    expected_review_version: int = Field(ge=0)
    approval_target: Literal["CURRENT_TEXT", "PROPOSED_EDITS"] | None = None
    notes: str | None = Field(default=None, max_length=2000)
    edited_redlines: list[RedlineProposal] | None = None

    @model_validator(mode="after")
    def _check_action_fields(self) -> Self:
        if self.action == "EDIT" and self.edited_redlines is None:
            raise ValueError("EDIT requires edited_redlines")
        if self.action != "EDIT" and self.edited_redlines is not None:
            raise ValueError("edited_redlines is only allowed for EDIT")
        if self.action == "APPROVE" and self.approval_target is None:
            raise ValueError("APPROVE requires approval_target")
        if self.action != "APPROVE" and self.approval_target is not None:
            raise ValueError("approval_target is only allowed for APPROVE")
        return self


class ReviewResume(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str
    contract_id: str
    command: ReviewCommand


class HITLRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str
    run_id: str
    contract_id: str
    contract_type: ContractType
    counterparty_name: str
    deal_value_usd: Decimal
    hitl_reasons: list[str]
    sanctions: SanctionsResult
    violations: list[PolicyViolation]
    redline_proposals: list[RedlineProposal]
    critic_feedback: str | None = None
    allowed_actions: list[ReviewAction]
    review_queue: Literal["LEGAL", "COMPLIANCE"]
    review_version: int = Field(ge=0)
    created_at_utc: AwareDatetime


class ReviewerAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    reviewer_id: str
    reviewer_role: ReviewerRole
    timestamp_utc: AwareDatetime
    notes: str | None = None


class RedlineDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    change_type: Literal["REPLACE", "INSERT"]
    section_ref: str
    original_text: str
    original_span: SourceSpan | None = None
    final_text: str
    justification: str


class FinalAuditPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_id: str
    run_id: str
    langsmith_trace_id: str | None = None
    sanctions_snapshot_id: str
    input_sha256: str
    counterparty_name: str
    contract_type: ContractType
    jurisdiction: JurisdictionCode
    deal_value_usd: Decimal
    final_status: FinalStatus
    sanctions: SanctionsResult | None = None
    audit_branch_failures: list[str] = Field(default_factory=list)
    rule_assessments: list[RuleAssessment] = Field(default_factory=list)
    violations: list[PolicyViolation] = Field(default_factory=list)
    hitl_reasons: list[str] = Field(default_factory=list)
    reviewer_action_history: list[ReviewerAction] = Field(default_factory=list)
    clause_redline_diff: list[RedlineDiff] = Field(default_factory=list)
    model_ids: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    playbook_version: str
    executive_brief: str
    audit_timestamp_utc: AwareDatetime


class RunFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    stage: str
    error_code: str
    safe_message: str
    failed_at_utc: AwareDatetime


class ModelRetry(BaseModel):
    """One bounded retry of a model stage after a malformed or invalid output."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    error_code: str


class ContractReviewState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_id: str
    thread_id: str
    run_id: str
    contract_id: str
    contract_type: ContractType
    counterparty_name: str
    deal_value_usd: Decimal
    jurisdiction: JurisdictionCode
    contract_char_count: int
    input_sha256: str

    run_status: RunStatus = "RUNNING"

    failure: RunFailure | None = None
    policy_failure: RunFailure | None = None
    sanctions_failure: RunFailure | None = None
    specialist_runs: Annotated[list[SpecialistRun], operator.add] = Field(default_factory=list)
    specialist_failures: Annotated[list[RunFailure], operator.add] = Field(default_factory=list)
    node_path: Annotated[list[str], operator.add] = Field(default_factory=list)
    model_retries: Annotated[list[ModelRetry], operator.add] = Field(default_factory=list)
    dispatched_categories: list[ClauseCategory] = Field(default_factory=list)
    skipped_categories: list[ClauseCategory] = Field(default_factory=list)
    critic_unresolved_rule_ids: list[str] = Field(default_factory=list)
    initial_langsmith_trace_id: str | None = None

    extracted_clauses: list[ExtractedClause] = Field(default_factory=list)
    detected_contract_type: ContractType | None = None
    extraction_warnings: list[str] = Field(default_factory=list)
    extraction_coverage_complete: bool = False

    playbook_version: str | None = None
    applicable_rules: list[PlaybookRule] = Field(default_factory=list)
    policy_violations: list[PolicyViolation] = Field(default_factory=list)
    rule_assessments: list[RuleAssessment] = Field(default_factory=list)
    policy_coverage_complete: bool = False

    sanctions_result: SanctionsResult | None = None
    sanctions_snapshot_id: str = "UNAVAILABLE"

    redline_proposals: list[RedlineProposal] = Field(default_factory=list)
    critic_approved: bool | None = None
    critic_feedback: str | None = None
    revision_count: int = 0

    requires_hitl: bool = False
    hitl_reasons: list[HitlReason] = Field(default_factory=list)
    review_version: int = 0
    review_command: ReviewCommand | None = None
    reviewer_role: ReviewerRole | None = None
    review_error: str | None = None
    reviewer_action_history: list[ReviewerAction] = Field(default_factory=list)

    final_status: FinalStatus | None = None
    final_packet: FinalAuditPacket | None = None
