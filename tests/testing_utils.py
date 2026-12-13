import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.hitl import load_reviewer_registry
from contract_reviewer.models.config import (
    Settings,
    applicable_contract_types,
    jurisdiction_chain,
    load_settings,
)
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    CLAUSE_CATEGORIES,
    ClauseCategory,
    ClauseExtractionOutput,
    ContractReviewState,
    ContractType,
    CriticReview,
    ExtractedClause,
    FinalAuditPacket,
    JurisdictionCode,
    PlaybookRule,
    PolicyAuditOutput,
    PolicyViolation,
    RedlineDraftOutput,
    RuleAssessment,
    SanctionsResult,
    SpecialistAuditOutput,
    SpecialistTask,
    ToolCallRecord,
)
from contract_reviewer.services.llm import load_prompt, load_specialist_prompt
from contract_reviewer.storage.contract_text import (
    ContractTextStore,
    canonicalize,
    text_sha256,
)
from contract_reviewer.storage.dynamodb_playbook import load_rules_file

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_ID = "CONTRACT-TEST"
FIXED_NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

SENTINEL = "Zebra-Quartz-7781 is the sentinel sentence that no quote may use."

CLAUSE_QUOTES: dict[ClauseCategory, str] = {
    "limitation_of_liability": (
        "Each party's aggregate liability is capped at twelve (12) months of fees paid."
    ),
    "data_residency_and_privacy": (
        "Customer personal data is stored and processed only within the European Union."
    ),
    "indemnification": (
        "Vendor shall indemnify Customer against third-party intellectual property claims."
    ),
    "termination_and_renewal": (
        "This agreement renews annually unless either party gives 30 days notice."
    ),
    "sla_and_remedies": (
        "Vendor guarantees 99.9% monthly uptime and a chronic-failure termination right."
    ),
}

TINY_CONTRACT = "\n".join(
    [
        "MASTER SERVICES AGREEMENT",
        "",
        *(
            f"{index}. {category.replace('_', ' ').title()}. {CLAUSE_QUOTES[category]}"
            for index, category in enumerate(CLAUSE_CATEGORIES, start=1)
        ),
        "",
        SENTINEL,
    ]
)

_SETTINGS_ENV = {
    "AWS_REGION": "eu-west-1",
    "BEDROCK_MODEL_ID": "test-model",
    "BEDROCK_CRITIC_MODEL_ID": "test-critic-model",
    "BEDROCK_JUDGE_MODEL_ID": "test-judge-model",
    "AGENTCORE_MEMORY_ID": "memory-id",
    "DDB_PLAYBOOK_TABLE": "LegalPlaybookTable",
    "DDB_AUDIT_FEEDBACK_TABLE": "ContractAuditAndFeedbackTable",
    "OPEN_SANCTIONS_API_KEY": "test-key",
    "CONTRACT_DATA_DIR": "data/contracts",
    "REVIEWER_REGISTRY_PATH": "data/reviewers.json",
    "LANGSMITH_PROJECT": "aws-vendor-contract-review",
}


class ScriptedCaller[T: BaseModel]:
    """Returns or raises the scripted outputs in order and records every `user` message."""

    def __init__(self, *outputs: T | Exception) -> None:
        self._outputs = list(outputs)
        self.calls: list[str] = []

    def invoke(self, *, system: str, user: str) -> T:
        self.calls.append(user)
        if not self._outputs:
            raise AssertionError("ScriptedCaller has no scripted output left.")
        output = self._outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


class ScriptedToolModel(FakeMessagesListChatModel):
    """Chat model that replays scripted messages and ignores the tools bound to it."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


class AlwaysCallsGetRule(ScriptedToolModel):
    """Chat model that never stops calling `get_rule`, to test the tool-call cap."""

    responses: list = [
        AIMessage(
            content="", tool_calls=[{"name": "get_rule", "args": {"rule_id": "R"}, "id": "c"}]
        )
    ]


def scripted(caller: object) -> ScriptedCaller[Any]:
    assert isinstance(caller, ScriptedCaller)
    return caller


def split_audit(
    audit: PolicyAuditOutput, rules: list[PlaybookRule] | None = None
) -> dict[ClauseCategory, SpecialistAuditOutput]:
    """One specialist output per category, assigning rows through the rule catalog."""
    catalog = rules if rules is not None else load_rules_file(ROOT / "data" / "playbook.json")
    category_of = {rule.rule_id: rule.clause_type for rule in catalog}
    return {
        category: SpecialistAuditOutput(
            category=category,
            violations=[v for v in audit.violations if v.clause_type == category],
            rule_assessments=[
                a for a in audit.rule_assessments if category_of.get(a.rule_id) == category
            ],
        )
        for category in CLAUSE_CATEGORIES
    }


type SpecialistScript = SpecialistAuditOutput | Exception


class ScriptedSpecialist:
    """Per-category queues of scripted specialist outputs; safe under parallel Sends."""

    def __init__(self, queues: Mapping[ClauseCategory, list[SpecialistScript]]) -> None:
        self._queues = {category: list(queues.get(category, [])) for category in CLAUSE_CATEGORIES}
        self._lock = threading.Lock()
        self.calls: list[tuple[ClauseCategory, str]] = []

    @classmethod
    def from_audits(
        cls, *audits: PolicyAuditOutput | Exception, rules: list[PlaybookRule] | None = None
    ) -> ScriptedSpecialist:
        queues: dict[ClauseCategory, list[SpecialistScript]] = {c: [] for c in CLAUSE_CATEGORIES}
        for audit in audits:
            if isinstance(audit, Exception):
                for queue in queues.values():
                    queue.append(audit)
                continue
            for category, output in split_audit(audit, rules).items():
                queues[category].append(output)
        return cls(queues)

    def script(self, category: ClauseCategory, *outputs: SpecialistScript) -> ScriptedSpecialist:
        with self._lock:
            self._queues[category] = list(outputs)
        return self

    def __call__(
        self, task: SpecialistTask, *, system: str, user: str
    ) -> tuple[SpecialistAuditOutput, list[ToolCallRecord]]:
        with self._lock:
            self.calls.append((task.category, user))
            queue = self._queues[task.category]
            if not queue:
                raise AssertionError(f"ScriptedSpecialist has no output left for {task.category}.")
            output = queue.pop(0)
        if isinstance(output, Exception):
            raise output
        return output, []


def specialist_calls(ctx: ReviewContext) -> list[tuple[ClauseCategory, str]]:
    assert isinstance(ctx.specialist, ScriptedSpecialist)
    return ctx.specialist.calls


class PacketRecorder:
    def __init__(self) -> None:
        self.saved: list[FinalAuditPacket] = []

    def __call__(self, packet: FinalAuditPacket) -> None:
        self.saved.append(packet)


def saved_packets(ctx: ReviewContext) -> list[FinalAuditPacket]:
    assert isinstance(ctx.save_packet, PacketRecorder)
    return ctx.save_packet.saved


def make_settings(**overrides: Any) -> Settings:
    settings = load_settings(_SETTINGS_ENV, dotenv_path=None)
    return settings.model_copy(update=overrides) if overrides else settings


def fake_rules(contract_type: ContractType, jurisdiction: JurisdictionCode) -> list[PlaybookRule]:
    """Mirror the catalog selection of `load_applicable_rules` on data/playbook.json."""
    chain = jurisdiction_chain(jurisdiction)
    contract_types = applicable_contract_types(contract_type)
    selected: list[PlaybookRule] = []
    for rule in load_rules_file(ROOT / "data" / "playbook.json"):
        matched = [code for code in chain if code in rule.jurisdiction]
        if rule.rule_status != "ACTIVE" or not matched:
            continue
        if not set(rule.applies_to_contract_types) & contract_types:
            continue
        selected.append(rule.model_copy(update={"jurisdiction": matched}))
    if not selected:
        raise PipelineError(
            "policy_catalog",
            "NO_APPLICABLE_RULES",
            "No ACTIVE playbook rule applies to this contract type and jurisdiction.",
        )
    return sorted(selected, key=lambda rule: (rule.rule_id, rule.rule_version))


def clear_screen(counterparty_name: str, jurisdiction: JurisdictionCode) -> SanctionsResult:
    return sanctions_result("CLEAR", counterparty_name)


def blocked_screen(counterparty_name: str, jurisdiction: JurisdictionCode) -> SanctionsResult:
    return sanctions_result("BLOCKED", counterparty_name)


def sanctions_result(
    status: str = "CLEAR", counterparty_name: str = "Acme Cloud Ltd"
) -> SanctionsResult:
    assert status in ("CLEAR", "FLAGGED", "BLOCKED")
    return SanctionsResult(
        counterparty_name=counterparty_name,
        status=status,
        list_version="test-snapshot",
        list_scope="default",
        list_updated_at_utc=FIXED_NOW,
        screened_at_utc=FIXED_NOW,
        match_basis="NO_MATCH_ABOVE_80" if status == "CLEAR" else "NAME_SIMILARITY",
        details="Test double sanctions result.",
    )


def contract_fields() -> dict[str, Any]:
    canonical = canonicalize(TINY_CONTRACT.encode("utf-8"))
    return {
        "contract_char_count": len(canonical),
        "input_sha256": text_sha256(canonical),
    }


def initial_state(**overrides: Any) -> ContractReviewState:
    values: dict[str, Any] = {
        "actor_id": "tester",
        "thread_id": "thread-1",
        "run_id": "run-1",
        "contract_id": CONTRACT_ID,
        "contract_type": "MSA",
        "counterparty_name": "Acme Cloud Ltd",
        "deal_value_usd": Decimal("30000"),
        "jurisdiction": "EU",
        **contract_fields(),
    }
    values.update(overrides)
    return ContractReviewState.model_validate(values)


def clean_extraction(detected_contract_type: ContractType = "MSA") -> ClauseExtractionOutput:
    return ClauseExtractionOutput(
        clauses=[
            ExtractedClause(
                clause_type=category,
                section_ref=f"Section {index}",
                verbatim_quote=CLAUSE_QUOTES[category],
                summary=f"Compliant {category} clause.",
            )
            for index, category in enumerate(CLAUSE_CATEGORIES, start=1)
        ],
        detected_contract_type=detected_contract_type,
        coverage_complete=True,
    )


def _evidence_for(category: ClauseCategory) -> ExtractedClause:
    clause = next(c for c in clean_extraction().clauses if c.clause_type == category)
    index = CLAUSE_CATEGORIES.index(category) + 1
    return clause.model_copy(update={"clause_id": f"CL-{index:03d}"})


def violation_for(
    rule: PlaybookRule, finding_type: str = "PRESENT_CLAUSE", rationale: str = "Test violation."
) -> PolicyViolation:
    present = finding_type == "PRESENT_CLAUSE"
    return PolicyViolation(
        rule_id=rule.rule_id,
        rule_version=rule.rule_version,
        clause_type=rule.clause_type,
        finding_type="PRESENT_CLAUSE" if present else "MISSING_CLAUSE",
        section_ref="Section 1" if present else "NOT_PRESENT",
        severity=rule.severity,
        non_overridable=rule.non_overridable,
        verbatim_quote=CLAUSE_QUOTES[rule.clause_type] if present else "",
        rationale=rationale,
    )


def audit_with(
    violations: list[PolicyViolation], rules: list[PlaybookRule] | None = None
) -> PolicyAuditOutput:
    rules = rules if rules is not None else fake_rules("MSA", "EU")
    present = {v.rule_id for v in violations if v.finding_type == "PRESENT_CLAUSE"}
    missing = {v.rule_id for v in violations if v.finding_type == "MISSING_CLAUSE"}
    assessments: list[RuleAssessment] = []
    for rule in rules:
        if rule.rule_id in present:
            disposition, evidence = "VIOLATION", [_evidence_for(rule.clause_type)]
        elif rule.rule_id in missing:
            disposition, evidence = "MISSING", []
        else:
            disposition, evidence = "PASS", [_evidence_for(rule.clause_type)]
        assessments.append(
            RuleAssessment(
                rule_id=rule.rule_id,
                rule_version=rule.rule_version,
                disposition=disposition,
                evidence=evidence,
                rationale=f"{disposition} per test script.",
            )
        )
    return PolicyAuditOutput(violations=violations, rule_assessments=assessments)


def clean_audit(rules: list[PlaybookRule] | None = None) -> PolicyAuditOutput:
    return audit_with([], rules)


def make_context(tmp_path: Path, **overrides: Any) -> ReviewContext:
    (tmp_path / f"{CONTRACT_ID}.txt").write_bytes(TINY_CONTRACT.encode("utf-8"))
    settings = overrides.pop("settings", None) or make_settings(contract_data_dir=tmp_path)
    values: dict[str, Any] = {
        "settings": settings,
        "text_store": ContractTextStore(tmp_path, settings.max_contract_chars),
        "extractor": ScriptedCaller[ClauseExtractionOutput](clean_extraction()),
        "specialist": ScriptedSpecialist.from_audits(clean_audit()),
        "drafter": ScriptedCaller[RedlineDraftOutput](),
        "critic": ScriptedCaller[CriticReview](),
        "load_rules": fake_rules,
        "read_playbook_version": lambda: "playbook-test-version",
        "screen": clear_screen,
        "save_packet": PacketRecorder(),
        "reviewers": load_reviewer_registry(ROOT / "data" / "reviewers.json"),
        "model_ids": {
            "extractor": settings.bedrock_model_id,
            "specialists": settings.bedrock_model_id,
            "drafter": settings.bedrock_model_id,
            "critic": settings.bedrock_critic_model_id,
        },
        "prompt_versions": {
            **{name: load_prompt(name).sha256 for name in ("extractor", "drafter", "critic")},
            **{f"auditor:{c}": load_specialist_prompt(c).sha256 for c in CLAUSE_CATEGORIES},
        },
        "now": lambda: FIXED_NOW,
    }
    values.update(overrides)
    return ReviewContext(**values)


def stored_blobs(saver: InMemorySaver) -> list[bytes]:
    """Every serialized byte string an InMemorySaver holds."""
    blobs = [blob for _, blob in saver.blobs.values()]
    for per_ns in saver.storage.values():
        for checkpoints in per_ns.values():
            for (_, checkpoint), (_, metadata), _parent in checkpoints.values():
                blobs += [checkpoint, metadata]
    for writes in saver.writes.values():
        blobs += [value[2][1] for value in writes.values()]
    return blobs
