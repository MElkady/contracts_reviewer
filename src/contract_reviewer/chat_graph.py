"""Chat wrapper around the review graph for LangGraph Studio and Agent Chat UI.

The review graph needs a ``ReviewContext`` (application callables) and a structured input, neither
of which a chat UI can supply. This wrapper takes a plain chat message, builds both, runs the
production graph, and turns its human review interrupt into a readable chat interrupt.

The production graph runs against a private in-memory checkpointer owned by the wrapper, so its
own interrupt, validation and audit behavior is unchanged. Reviewer decisions are still validated
by ``human_review_gate``; this module only translates chat replies into a ``ReviewCommand``.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import ValidationError
from typing_extensions import TypedDict

from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.workflow import ReviewGraph, build_graph
from contract_reviewer.models.config import Settings, load_settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import (
    ContractInput,
    ContractReviewState,
    HITLRequest,
    PolicyViolation,
    RedlineProposal,
    ReviewCommand,
    ReviewResume,
)
from contract_reviewer.runner import _config, _new_run_input, build_review_context
from contract_reviewer.storage.contract_text import load_contract_input

GRAPH_ID = "vendor_contract_review_chat"
ACTOR_ID = "studio-user"

USAGE = (
    "Send a message like: `Review contract CONTRACT-001, counterparty NordicCloud Analytics B.V., "
    "deal value 24000`. Only the contract ID is required; counterparty and deal value are "
    "optional and must match the contract metadata."
)

_CONTRACT_ID = re.compile(r"\bCONTRACT-[A-Z0-9_-]{1,64}\b")
_COUNTERPARTY = re.compile(
    r"counterparty\s*[:=]?\s*(.+?)\s*(?:,|;|\bdeal\s+value\b|$)", re.IGNORECASE
)
_DEAL_VALUE = re.compile(r"deal\s+value\s*[:=]?\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE)

type ContextFactory = Callable[[Settings], ReviewContext]
type SettingsLoader = Callable[[], Settings]


class ChatState(TypedDict):
    """Chat messages plus the review progress shown in Studio. No contract text is stored."""

    messages: Annotated[list[AnyMessage], add_messages]
    inner_thread_id: str
    review_input: dict[str, Any] | None
    request: dict[str, Any] | None
    final_state: dict[str, Any] | None
    error: str | None


@dataclass(frozen=True)
class _Intake:
    contract: ContractInput
    state: ContractReviewState


def _text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, str | dict)
        )
    return str(content)


def parse_review_request(text: str) -> tuple[str, str | None, Decimal | None]:
    """Parse the strict chat format. Raises ValueError with a user-facing message."""
    ids = set(_CONTRACT_ID.findall(text))
    if len(ids) != 1:
        raise ValueError("I need exactly one contract ID such as CONTRACT-001.")
    counterparty_match = _COUNTERPARTY.search(text)
    counterparty = counterparty_match.group(1).strip() if counterparty_match else None
    value: Decimal | None = None
    value_match = _DEAL_VALUE.search(text)
    if value_match:
        try:
            value = Decimal(value_match.group(1).replace(",", ""))
        except InvalidOperation:
            raise ValueError("I could not read the deal value as a number.") from None
    return ids.pop(), counterparty or None, value


def _intake(text: str, settings: Settings, run_id: str, thread_id: str) -> _Intake:
    contract_id, counterparty, value = parse_review_request(text)
    path = settings.contract_data_dir / f"{contract_id}.json"
    if not path.is_file():
        raise ValueError(f"I could not find contract {contract_id}.")
    try:
        loaded = load_contract_input(path, settings)
    except PipelineError as exc:
        message = f"Contract {contract_id} cannot be reviewed: {exc.safe_message}"
        raise ValueError(message) from None
    contract = loaded.contract
    expected_name = contract.counterparty_name
    if counterparty is not None and counterparty.casefold() != expected_name.casefold():
        raise ValueError(
            f"Counterparty '{counterparty}' does not match the contract record ('{expected_name}')."
        )
    if value is not None and value != contract.deal_value_usd:
        raise ValueError(
            f"Deal value {value} does not match the contract record ({contract.deal_value_usd})."
        )
    state = ContractReviewState(
        actor_id=ACTOR_ID,
        thread_id=thread_id,
        run_id=run_id,
        contract_id=contract.contract_id,
        contract_type=contract.contract_type,
        counterparty_name=contract.counterparty_name,
        deal_value_usd=contract.deal_value_usd,
        jurisdiction=contract.jurisdiction,
        contract_char_count=loaded.char_count,
        input_sha256=loaded.input_sha256,
    )
    return _Intake(contract=contract, state=state)


def _violation_lines(violations: list[PolicyViolation]) -> list[str]:
    return [f"- [{v.severity}] {v.rule_id} ({v.section_ref}): {v.rationale}" for v in violations]


def _redline_lines(redlines: list[RedlineProposal]) -> list[str]:
    return [f"- {r.rule_id} ({r.section_ref}): {r.proposed_text}" for r in redlines]


def format_request(request: HITLRequest, error: str | None = None) -> str:
    lines: list[str] = []
    if error:
        lines.append(f"**The last decision was rejected:** {error}\n")
    lines += [
        f"**Review needed for {request.contract_id}** ({request.counterparty_name}, "
        f"{request.contract_type}, ${request.deal_value_usd:,.2f})",
        f"Queue: {request.review_queue}. Reasons: {', '.join(request.hitl_reasons) or 'none'}.",
        f"Sanctions: {request.sanctions.status} ({request.sanctions.details})",
    ]
    if request.violations:
        lines.append("\n**Violations**")
        lines += _violation_lines(request.violations)
    if request.redline_proposals:
        lines.append("\n**Proposed redlines**")
        lines += _redline_lines(request.redline_proposals)
    if request.critic_feedback:
        lines.append(f"\nCritic: {request.critic_feedback}")
    lines.append(
        f"\nAllowed actions: {', '.join(request.allowed_actions)}. Reply with `approve`, "
        "`approve edits` (approve the proposed redlines), or `reject <notes>`. Add notes after "
        "the action when needed, e.g. `approve reviewed with counsel`. To edit, send JSON with "
        '`{"action": "EDIT", "edited_redlines": [...], "notes": "..."}`.'
    )
    return "\n".join(lines)


def format_result(state: ContractReviewState) -> str:
    if state.run_status == "FAILED" or state.failure is not None:
        failure = state.failure
        detail = f"{failure.stage}: {failure.safe_message}" if failure else "unknown failure"
        return f"**Review of {state.contract_id} failed.** {detail}"
    lines = [
        f"**Review of {state.contract_id} finished: {state.final_status or state.run_status}**",
        f"Counterparty: {state.counterparty_name} (${state.deal_value_usd:,.2f}, "
        f"{state.jurisdiction}).",
    ]
    if state.sanctions_result:
        lines.append(f"Sanctions: {state.sanctions_result.status}.")
    if state.policy_violations:
        lines.append("\n**Violations**")
        lines += _violation_lines(state.policy_violations)
    else:
        lines.append("No policy violations found.")
    if state.redline_proposals:
        lines.append("\n**Redlines**")
        lines += _redline_lines(state.redline_proposals)
    for action in state.reviewer_action_history:
        lines.append(f"\nReviewer {action.reviewer_id}: {action.action}")
    return "\n".join(lines)


def parse_decision(reply: Any, request: HITLRequest, reviewer_id: str) -> ReviewResume:
    """Turn a chat reply (text, command JSON, or raw ReviewResume JSON) into a ReviewResume."""
    payload: Any = reply
    if isinstance(reply, str):
        stripped = reply.strip()
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                raise ValueError("That looks like JSON but could not be parsed.") from None
        else:
            payload = _short_command(stripped, reviewer_id)
    if not isinstance(payload, dict):
        raise ValueError("Reply with `approve`, `reject <notes>`, or a JSON decision.")
    if "command" in payload:
        return _validated(ReviewResume, payload)
    command_data = dict(payload)
    command_data.setdefault("reviewer_id", reviewer_id)
    command_data.setdefault("expected_review_version", request.review_version)
    if str(command_data.get("action", "")).upper() == "APPROVE":
        command_data.setdefault("approval_target", "CURRENT_TEXT")
    if "action" in command_data:
        command_data["action"] = str(command_data["action"]).upper()
    command = _validated(ReviewCommand, command_data)
    return ReviewResume(
        thread_id=request.thread_id, contract_id=request.contract_id, command=command
    )


def _short_command(text: str, reviewer_id: str) -> dict[str, Any]:
    word, _, rest = text.partition(" ")
    action = word.lower().strip(":,.")
    rest = rest.strip()
    data: dict[str, Any] = {"reviewer_id": reviewer_id}
    if action == "approve":
        target = "CURRENT_TEXT"
        first, _, remainder = rest.partition(" ")
        if first.lower() in {"edits", "proposed", "proposed_edits"}:
            target, rest = "PROPOSED_EDITS", remainder.strip()
        elif first.lower() in {"current", "current_text"}:
            rest = remainder.strip()
        data.update(action="APPROVE", approval_target=target)
    elif action == "reject":
        data.update(action="REJECT")
    else:
        raise ValueError(
            "I did not understand that. Reply with `approve`, `reject <notes>`, or JSON."
        )
    if rest:
        data["notes"] = rest
    return data


def _validated[T: ReviewCommand | ReviewResume](model: type[T], data: dict[str, Any]) -> T:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(str(err["msg"]) for err in exc.errors())
        raise ValueError(f"Invalid decision: {problems}") from None


def _message(text: str) -> dict[str, list[AIMessage]]:
    return {"messages": [AIMessage(content=text)]}


def _paused_request(result: dict[str, Any]) -> HITLRequest | None:
    for item in result.get("__interrupt__", ()):
        return HITLRequest.model_validate(item.value)
    return None


def build_chat_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    settings_loader: SettingsLoader = load_settings,
    context_factory: ContextFactory = build_review_context,
    review_graph_factory: Callable[[BaseCheckpointSaver], ReviewGraph] = build_graph,
):
    """Build the chat graph. Settings and the ReviewContext are created lazily, once."""
    inner = review_graph_factory(InMemorySaver(serde=checkpoint_serde()))
    cache: dict[str, Any] = {}

    def settings() -> Settings:
        if "settings" not in cache:
            cache["settings"] = settings_loader()
        return cache["settings"]

    def context() -> ReviewContext:
        if "context" not in cache:
            cache["context"] = context_factory(settings())
        return cache["context"]

    def inner_config(thread_id: str) -> RunnableConfig:
        return _config(thread_id, ACTOR_ID, settings())

    def intake(state: ChatState) -> dict[str, Any]:
        text = _text(state["messages"][-1]) if state.get("messages") else ""
        run_id, thread_id = str(uuid4()), str(uuid4())
        try:
            parsed = _intake(text, settings(), run_id, thread_id)
        except ValueError as exc:
            return {
                **_message(f"{exc}\n\n{USAGE}"),
                "review_input": None,
                "request": None,
                "final_state": None,
                "error": str(exc),
            }
        return {
            "review_input": _new_run_input(parsed.state),
            "inner_thread_id": thread_id,
            "request": None,
            "final_state": None,
            "error": None,
        }

    def after_intake(state: ChatState) -> str:
        return "run_review" if state.get("review_input") else END

    def run_review(state: ChatState) -> dict[str, Any]:
        thread_id = state["inner_thread_id"]
        result = inner.invoke(
            cast(Any, state["review_input"]), config=inner_config(thread_id), context=context()
        )
        request = _paused_request(result)
        if request is not None:
            return {"request": request.model_dump(mode="json")}
        final = ContractReviewState.model_validate(result)
        return {"request": None, "final_state": final.model_dump(mode="json")}

    def after_run(state: ChatState) -> str:
        return "review_gate" if state.get("request") else "present_result"

    def review_gate(state: ChatState) -> dict[str, Any]:
        # One interrupt per execution: the node re-runs from the top on resume, so any work
        # before a second interrupt would be repeated. Rejected decisions loop via the edge.
        config = inner_config(state["inner_thread_id"])
        request = HITLRequest.model_validate(state["request"])
        reply = interrupt(
            {
                "message": format_request(request, state.get("error")),
                "request": request.model_dump(mode="json"),
            }
        )
        try:
            resume = parse_decision(reply, request, settings().studio_reviewer_id)
        except ValueError as exc:
            return {"error": str(exc)}
        result = inner.invoke(
            Command(resume=resume.model_dump(mode="json")), config=config, context=context()
        )
        pending = _paused_request(result)
        if pending is None:
            final = ContractReviewState.model_validate(result)
            return {"request": None, "error": None, "final_state": final.model_dump(mode="json")}
        values = ContractReviewState.model_validate(inner.get_state(config).values)
        return {
            "request": pending.model_dump(mode="json"),
            "error": values.review_error or "The decision was not accepted.",
        }

    def present_result(state: ChatState) -> dict[str, Any]:
        final = ContractReviewState.model_validate(state["final_state"])
        return _message(format_result(final))

    builder = StateGraph(ChatState)  # ty: ignore[invalid-argument-type]
    builder.add_node("intake", intake)
    builder.add_node("run_review", run_review)
    builder.add_node("review_gate", review_gate)
    builder.add_node("present_result", present_result)
    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", after_intake, ["run_review", END])
    builder.add_conditional_edges("run_review", after_run, ["review_gate", "present_result"])
    builder.add_conditional_edges("review_gate", after_run, ["review_gate", "present_result"])
    builder.add_edge("present_result", END)
    return builder.compile(checkpointer=checkpointer, name=GRAPH_ID)


graph = build_chat_graph()
