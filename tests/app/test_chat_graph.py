import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from contract_reviewer.chat_graph import (
    build_chat_graph,
    parse_decision,
    parse_review_request,
)
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.models.config import Settings, load_settings
from contract_reviewer.models.schemas import (
    CriticReview,
    HITLRequest,
    RedlineDraftOutput,
    RedlineProposal,
)
from tests.testing_utils import (
    CLAUSE_QUOTES,
    CONTRACT_ID,
    ScriptedCaller,
    ScriptedSpecialist,
    audit_with,
    fake_rules,
    make_context,
    make_settings,
    saved_packets,
    violation_for,
)

_RULE = next(r for r in fake_rules("MSA", "EU") if r.rule_id == "RULE-TRM-004")
_CONFIG: Any = {"configurable": {"thread_id": "chat-1"}}
_PROMPT = "Review contract CONTRACT-TEST, counterparty Acme Cloud Ltd, deal value 60000"


def _redline() -> RedlineProposal:
    return RedlineProposal(
        rule_id=_RULE.rule_id,
        clause_type=_RULE.clause_type,
        section_ref="Section 4",
        original_text=CLAUSE_QUOTES["termination_and_renewal"],
        proposed_text="This agreement renews annually unless a party gives 90 days notice.",
        justification="Policy requires longer non-renewal notice.",
    )


def _setup(tmp_path: Path) -> tuple[Settings, ReviewContext]:
    ctx = make_context(
        tmp_path,
        specialist=ScriptedSpecialist.from_audits(audit_with([violation_for(_RULE)])),
        drafter=ScriptedCaller(RedlineDraftOutput(redlines=[_redline()])),
        critic=ScriptedCaller(CriticReview(approved=True, feedback="Resolves it.")),
    )
    (tmp_path / f"{CONTRACT_ID}.json").write_text(
        json.dumps(
            {
                "contract_id": CONTRACT_ID,
                "contract_type": "MSA",
                "counterparty_name": "Acme Cloud Ltd",
                "jurisdiction": "EU",
                "deal_value_usd": 60000,
                "requested_by": "tester",
                "contract_text_file": f"{CONTRACT_ID}.txt",
            }
        )
    )
    return ctx.settings, ctx


def _chat(settings: Settings, ctx: ReviewContext):
    return build_chat_graph(
        checkpointer=InMemorySaver(),
        settings_loader=lambda: settings,
        context_factory=lambda _: ctx,
    )


def _say(chat: Any, text: str) -> dict[str, Any]:
    return chat.invoke({"messages": [("user", text)]}, config=_CONFIG)


def _resume(chat: Any, value: Any) -> dict[str, Any]:
    return chat.invoke(Command(resume=value), config=_CONFIG)


def test_run_to_interrupt_then_approve(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)

    paused = _say(chat, _PROMPT)

    (item,) = paused["__interrupt__"]
    assert "Review needed for CONTRACT-TEST" in item.value["message"]
    assert HITLRequest.model_validate(item.value["request"]).review_version == 0
    assert saved_packets(ctx) == []

    done = _resume(chat, "approve looks fine")

    assert "__interrupt__" not in done
    assert done["final_state"]["final_status"] == "HITL_APPROVED"
    action = done["final_state"]["reviewer_action_history"][-1]
    assert action["reviewer_id"] == settings.studio_reviewer_id
    assert "finished: HITL_APPROVED" in done["messages"][-1].content
    assert len(saved_packets(ctx)) == 1


def test_reject_with_notes(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)
    _say(chat, _PROMPT)

    done = _resume(chat, "reject too risky")

    assert done["final_state"]["final_status"] == "REJECTED"


def test_unparseable_reply_reprompts_then_accepts(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)
    _say(chat, _PROMPT)

    again = _resume(chat, "maybe")
    (item,) = again["__interrupt__"]
    assert "did not understand" in item.value["message"]

    done = _resume(chat, "reject no")
    assert done["final_state"]["final_status"] == "REJECTED"


def test_authoritative_validation_reprompts(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)
    _say(chat, _PROMPT)

    bad = {"action": "REJECT", "reviewer_id": "eve@example.com"}
    again = _resume(chat, bad)

    (item,) = again["__interrupt__"]
    assert "rejected" in item.value["message"]
    assert "REVIEWER_UNKNOWN" in item.value["message"]
    assert saved_packets(ctx) == []


def test_raw_resume_json_passthrough(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)
    paused = _say(chat, _PROMPT)
    request = HITLRequest.model_validate(paused["__interrupt__"][0].value["request"])
    raw = {
        "thread_id": request.thread_id,
        "contract_id": request.contract_id,
        "command": {
            "action": "REJECT",
            "reviewer_id": "counsel@company.com",
            "expected_review_version": request.review_version,
        },
    }

    done = _resume(chat, json.dumps(raw))

    assert done["final_state"]["final_status"] == "REJECTED"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("hello there", "exactly one contract ID"),
        ("Review contract CONTRACT-NOPE", "could not find"),
        ("Review CONTRACT-TEST counterparty Other Corp", "does not match"),
        ("Review CONTRACT-TEST deal value 1", "does not match"),
    ],
)
def test_intake_errors_reply_without_running(tmp_path: Path, text: str, reason: str) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)

    result = _say(chat, text)

    assert "__interrupt__" not in result
    assert reason in result["messages"][-1].content
    assert "Review contract CONTRACT-001" in result["messages"][-1].content


def test_parse_review_request() -> None:
    contract_id, counterparty, value = parse_review_request(
        "Review contract CONTRACT-001, counterparty NordicCloud Analytics B.V., deal value $24,000"
    )
    assert contract_id == "CONTRACT-001"
    assert counterparty == "NordicCloud Analytics B.V."
    assert str(value) == "24000"


def test_parse_decision_defaults(tmp_path: Path) -> None:
    settings, ctx = _setup(tmp_path)
    chat = _chat(settings, ctx)
    paused = _say(chat, _PROMPT)
    request = HITLRequest.model_validate(paused["__interrupt__"][0].value["request"])

    resume = parse_decision("approve edits ok", request, "counsel@company.com")

    assert resume.command.approval_target == "PROPOSED_EDITS"
    assert resume.command.notes == "ok"
    assert resume.command.expected_review_version == request.review_version


def test_studio_reviewer_id_default_and_env() -> None:
    assert make_settings().studio_reviewer_id == "counsel@company.com"
    env = {
        "AWS_REGION": "eu-west-1",
        "BEDROCK_MODEL_ID": "m",
        "BEDROCK_CRITIC_MODEL_ID": "m",
        "BEDROCK_JUDGE_MODEL_ID": "m",
        "AGENTCORE_MEMORY_ID": "m",
        "DDB_PLAYBOOK_TABLE": "t",
        "DDB_AUDIT_FEEDBACK_TABLE": "t",
        "OPEN_SANCTIONS_API_KEY": "k",
        "CONTRACT_DATA_DIR": "data/contracts",
        "REVIEWER_REGISTRY_PATH": "data/reviewers.json",
        "STUDIO_REVIEWER_ID": "compliance@company.com",
    }
    assert load_settings(env, dotenv_path=None).studio_reviewer_id == "compliance@company.com"
