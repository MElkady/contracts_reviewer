import os
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import ContractType, JurisdictionCode

_OPTIONAL_FIELDS = frozenset({"aws_profile"})

_JURISDICTION_CHAINS: dict[JurisdictionCode, tuple[JurisdictionCode, ...]] = {
    "DE": ("DE", "EU", "GLOBAL"),
    "FR": ("FR", "EU", "GLOBAL"),
    "NL": ("NL", "EU", "GLOBAL"),
    "IE": ("IE", "EU", "GLOBAL"),
    "ES": ("ES", "EU", "GLOBAL"),
    "IT": ("IT", "EU", "GLOBAL"),
    "EU": ("EU", "GLOBAL"),
    "UK": ("UK", "GLOBAL"),
    "US": ("US", "GLOBAL"),
    "GLOBAL": ("GLOBAL",),
}

_APPLICABLE_CONTRACT_TYPES: dict[
    Literal["MSA", "DPA", "MSA_DPA"], frozenset[Literal["MSA", "DPA", "MSA_DPA"]]
] = {
    "MSA": frozenset({"MSA"}),
    "DPA": frozenset({"DPA"}),
    "MSA_DPA": frozenset({"MSA", "DPA", "MSA_DPA"}),
}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    aws_region: str
    aws_profile: str | None = None
    bedrock_model_id: str
    bedrock_critic_model_id: str
    bedrock_judge_model_id: str
    agentcore_memory_id: str
    ddb_playbook_table: str
    ddb_audit_feedback_table: str
    open_sanctions_api_key: SecretStr = Field(min_length=1)
    open_sanctions_api_url: str = "https://api.opensanctions.org"
    open_sanctions_dataset: str = "default"
    open_sanctions_match_threshold: float = Field(default=0.7, ge=0, le=1)
    open_sanctions_timeout_s: float = Field(default=15, gt=0)
    contract_data_dir: Path
    reviewer_registry_path: Path
    studio_reviewer_id: str = "counsel@company.com"
    aws_max_attempts: int = 5
    aws_connect_timeout_s: int = 10
    aws_read_timeout_s: int = 300
    hitl_deal_value_threshold_usd: Decimal = Decimal("50000")
    auto_approve_max_deal_usd: Decimal = Decimal("250000")
    max_contract_chars: int = 100000
    max_redline_revisions: int = 2
    eval_repetitions: int = 3
    max_parallel_audits: int = Field(default=5, ge=1)
    max_tool_calls_per_agent: int = Field(default=6, ge=1)

    @model_validator(mode="after")
    def _ceiling_not_below_threshold(self) -> Self:
        if self.auto_approve_max_deal_usd < self.hitl_deal_value_threshold_usd:
            raise ValueError("AUTO_APPROVE_MAX_DEAL_USD must be >= HITL_DEAL_VALUE_THRESHOLD_USD")
        return self

    @field_validator("open_sanctions_api_key", mode="before")
    @classmethod
    def _strip_open_sanctions_api_key(cls, value: object) -> object:
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            raise ValueError("OPEN_SANCTIONS_API_KEY must not be blank.")
        return stripped


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    dotenv_path: Path | None = Path(".env"),
) -> Settings:
    if environ is None:
        if dotenv_path is not None:
            load_dotenv(dotenv_path, override=False)
        environ = os.environ

    values: dict[str, str] = {}
    for name in Settings.model_fields:
        raw = environ.get(name.upper())
        if raw is None or (raw == "" and name in _OPTIONAL_FIELDS):
            continue
        values[name] = raw
    return Settings.model_validate(values)


def jurisdiction_chain(code: JurisdictionCode) -> tuple[JurisdictionCode, ...]:
    return _JURISDICTION_CHAINS[code]


def applicable_contract_types(
    declared: ContractType,
) -> frozenset[Literal["MSA", "DPA", "MSA_DPA"]]:
    if declared == "UNKNOWN":
        raise PipelineError(
            "input_validation",
            "UNSUPPORTED_CONTRACT_TYPE",
            "Contract type could not be determined; route to human review.",
        )
    return _APPLICABLE_CONTRACT_TYPES[declared]
