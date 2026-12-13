from dataclasses import replace
from functools import wraps
from typing import Any, Literal, Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.graph.nodes import (
    audit_dispatcher,
    audit_join,
    audit_merge,
    clause_extractor,
    extraction_validator,
    failed,
    feedback_recorder,
    human_review_gate,
    legal_critic,
    packet_assembler,
    redline_drafter,
    risk_gate,
    sanctions_screener,
    specialist_auditor,
)
from contract_reviewer.graph.routing import (
    fan_out_specialists,
    route_after_drafter,
    route_after_extraction,
    route_after_join,
    route_after_packet,
    route_after_risk_gate,
)
from contract_reviewer.models.schemas import ContractReviewState, SpecialistTask

type ReviewGraph = CompiledStateGraph[
    ContractReviewState, ReviewContext, ContractReviewState, ContractReviewState
]


class _StateNode(Protocol):
    def __call__(self, state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Any: ...


def _tracked(name: str, node: _StateNode) -> _StateNode:
    """Append `name` to `node_path` in the node's update (D83); exceptions pass through."""

    @wraps(node)
    def run(state: ContractReviewState, runtime: Runtime[ReviewContext]) -> Any:
        result = node(state, runtime)
        if isinstance(result, Command):
            update = dict(result.update or {})
            return replace(result, update={**update, "node_path": [name]})
        return {**(result or {}), "node_path": [name]}

    return run


def _route_after_extractor(
    state: ContractReviewState,
) -> Literal["extraction_validator", "failed"]:
    return "failed" if state.failure is not None else "extraction_validator"


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> ReviewGraph:
    builder = StateGraph(ContractReviewState, context_schema=ReviewContext)

    def add(name: str, node: _StateNode, **kwargs: Any) -> None:
        builder.add_node(name, _tracked(name, node), **kwargs)

    add("clause_extractor", clause_extractor)
    add("extraction_validator", extraction_validator)
    add("audit_dispatcher", audit_dispatcher)
    # Not tracked: it appends `specialist_auditor:<category>` itself. ty cannot solve
    # NodeInputT from `input_schema` when it differs from the graph state.
    builder.add_node(  # ty: ignore[no-matching-overload]
        "specialist_auditor", specialist_auditor, input_schema=SpecialistTask
    )
    add("audit_merge", audit_merge)
    add("sanctions_screener", sanctions_screener)
    add("audit_join", audit_join)
    add("redline_drafter", redline_drafter)
    add("legal_critic", legal_critic, destinations=("risk_gate", "redline_drafter", "failed"))
    add("risk_gate", risk_gate)
    add(
        "human_review_gate",
        human_review_gate,
        destinations=("human_review_gate", "feedback_recorder"),
    )
    add(
        "feedback_recorder",
        feedback_recorder,
        destinations=("human_review_gate", "packet_assembler", "failed"),
    )
    add("packet_assembler", packet_assembler)
    add("failed", failed)

    builder.add_edge(START, "clause_extractor")
    builder.add_conditional_edges(
        "clause_extractor", _route_after_extractor, ["extraction_validator", "failed"]
    )
    builder.add_conditional_edges(
        "extraction_validator",
        route_after_extraction,
        ["audit_dispatcher", "sanctions_screener", "failed"],
    )
    builder.add_conditional_edges(
        "audit_dispatcher", fan_out_specialists, ["specialist_auditor", "audit_merge"]
    )
    builder.add_edge("specialist_auditor", "audit_merge")
    # Join on both branches: audit_join runs once, after the slower branch has written.
    builder.add_edge(["audit_merge", "sanctions_screener"], "audit_join")
    builder.add_conditional_edges(
        "audit_join",
        route_after_join,
        ["packet_assembler", "failed", "redline_drafter", "risk_gate"],
    )
    builder.add_conditional_edges(
        "redline_drafter", route_after_drafter, ["legal_critic", "failed"]
    )
    builder.add_conditional_edges(
        "risk_gate", route_after_risk_gate, ["human_review_gate", "packet_assembler"]
    )
    builder.add_conditional_edges("packet_assembler", route_after_packet, [END, "failed"])
    builder.add_edge("failed", END)
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
