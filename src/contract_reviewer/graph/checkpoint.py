from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from contract_reviewer.models.schemas import (
    ContractReviewState,
    CriticReview,
    ExtractedClause,
    FinalAuditPacket,
    ModelRetry,
    PlaybookRule,
    PolicyViolation,
    RedlineDiff,
    RedlineDraftOutput,
    RedlineProposal,
    ReviewCommand,
    ReviewerAction,
    ReviewResume,
    RuleAssessment,
    RunFailure,
    SanctionsResult,
    SourceSpan,
    SpecialistAuditOutput,
    SpecialistRun,
    SpecialistTask,
    ToolCallRecord,
)

CHECKPOINT_MODELS: tuple[type[BaseModel], ...] = (
    ContractReviewState,
    RunFailure,
    ModelRetry,
    ToolCallRecord,
    SpecialistAuditOutput,
    SpecialistTask,
    SpecialistRun,
    ExtractedClause,
    SourceSpan,
    PlaybookRule,
    PolicyViolation,
    RuleAssessment,
    SanctionsResult,
    RedlineProposal,
    CriticReview,
    ReviewCommand,
    ReviewerAction,
    RedlineDiff,
    FinalAuditPacket,
    ReviewResume,
    RedlineDraftOutput,
)


def checkpoint_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(
        allowed_msgpack_modules=tuple((m.__module__, m.__name__) for m in CHECKPOINT_MODELS)
    )
