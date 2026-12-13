from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime

from contract_reviewer.models.config import Settings
from contract_reviewer.models.schemas import (
    ClauseExtractionOutput,
    ContractType,
    CriticReview,
    FinalAuditPacket,
    JurisdictionCode,
    PlaybookRule,
    RedlineDraftOutput,
    ReviewerRole,
    SanctionsResult,
    SpecialistAuditOutput,
    ToolCallRecord,
)
from contract_reviewer.services.llm import StructuredCaller
from contract_reviewer.storage.contract_text import ContractTextStore


@dataclass(frozen=True)
class ReviewContext:
    settings: Settings
    text_store: ContractTextStore
    extractor: StructuredCaller[ClauseExtractionOutput]
    specialist: Callable[..., tuple[SpecialistAuditOutput, list[ToolCallRecord]]]
    drafter: StructuredCaller[RedlineDraftOutput]
    critic: StructuredCaller[CriticReview]
    load_rules: Callable[[ContractType, JurisdictionCode], list[PlaybookRule]]
    read_playbook_version: Callable[[], str]
    screen: Callable[[str, JurisdictionCode], SanctionsResult]
    save_packet: Callable[[FinalAuditPacket], None]
    reviewers: Mapping[str, ReviewerRole]
    model_ids: Mapping[str, str]
    prompt_versions: Mapping[str, str]
    now: Callable[[], datetime]
