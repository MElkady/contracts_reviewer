"""Safe reviewer feedback for the root LangSmith trace."""

import sys
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher

from langsmith import Client, utils

from contract_reviewer.models.schemas import ContractReviewState, RedlineProposal

type Feedback = tuple[str, float | None, str | None]


def _client() -> Client:
    return Client(retry_config=utils.Retry(total=1, backoff_factor=0))


def _joined_text(redlines: Sequence[RedlineProposal]) -> str:
    return "\n".join(redline.proposed_text for redline in redlines)


def review_feedback(state: ContractReviewState) -> list[Feedback]:
    """Return reviewer decisions without sending contract-derived text."""
    action = state.reviewer_action_history[-1].action if state.reviewer_action_history else None
    command = state.review_command
    if action is None or command is None:
        return []

    items: list[Feedback] = [("reviewer_decision", None, action)]
    redlines = state.redline_proposals
    edited = command.edited_redlines or []
    if redlines and action == "APPROVE" and command.approval_target == "PROPOSED_EDITS":
        items.append(("redline_accepted_unchanged", 1.0, None))
        items.append(("redline_edit_similarity", 1.0, None))
    elif redlines and action == "EDIT":
        items.append(("redline_accepted_unchanged", 0.0, None))
        items.append(
            (
                "redline_edit_similarity",
                SequenceMatcher(
                    None,
                    _joined_text(redlines),
                    _joined_text(edited),
                ).ratio(),
                None,
            )
        )
    joined_reasons = ",".join(state.hitl_reasons)
    if joined_reasons:
        items.append(("hitl_reasons", None, joined_reasons))
    return items


def _project_id(client: Client) -> str | None:
    """Project id of the tracer project; langsmith deprecates run feedback without it.

    Traces routed by an agent environment may not live in a project of that name, so a failed
    lookup sends the feedback without it rather than dropping it.
    """
    try:
        return str(client.read_project(project_name=utils.get_tracer_project()).id)
    except Exception:
        return None


def send_review_feedback(
    state: ContractReviewState, *, client_factory: Callable[[], Client] = _client
) -> None:
    """Send safe reviewer feedback, swallowing all LangSmith failures."""
    trace_id = state.initial_langsmith_trace_id
    if trace_id is None or state.final_status is None or not utils.tracing_is_enabled():
        return
    try:
        client = client_factory()
        project_id = _project_id(client)
        for key, score, value in review_feedback(state):
            if project_id is None:
                client.create_feedback(
                    run_id=trace_id, trace_id=trace_id, key=key, score=score, value=value
                )
            else:
                client.create_feedback(
                    run_id=trace_id,
                    trace_id=trace_id,
                    session_id=project_id,
                    key=key,
                    score=score,
                    value=value,
                )
    except Exception as exc:
        print(
            f"warning: LangSmith feedback not sent ({type(exc).__name__})",
            file=sys.stderr,
        )
