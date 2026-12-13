from collections.abc import Callable, Sequence

from botocore.exceptions import BotoCoreError, ClientError
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import StructuredOutputError, ToolStrategy
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from pydantic import ValidationError

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError, dependency_error_code
from contract_reviewer.models.schemas import (
    ExtractedClause,
    PlaybookRule,
    SpecialistAuditOutput,
    SpecialistTask,
    ToolCallRecord,
)
from contract_reviewer.services.aws import make_client

STAGE = "policy_audit"
REFUSED_RULE = "REFUSED: rule_id not in your assigned rules."
REFUSED_CLAUSE = "REFUSED: unknown clause_id."
RESPONSE_TOOL = SpecialistAuditOutput.__name__


def make_tools(rules: list[PlaybookRule], clauses: list[ExtractedClause]) -> list[BaseTool]:
    rules_by_id = {r.rule_id: r for r in rules}
    clauses_by_id = {c.clause_id: c for c in clauses if c.clause_id}

    @tool
    def get_rule(rule_id: str) -> str:
        """Return one of your assigned playbook rules as JSON."""
        rule = rules_by_id.get(rule_id)
        return rule.model_dump_json() if rule else REFUSED_RULE

    @tool
    def get_clause(clause_id: str) -> str:
        """Return one extracted clause of this contract, with its full quote, as JSON."""
        clause = clauses_by_id.get(clause_id)
        return clause.model_dump_json() if clause else REFUSED_CLAUSE

    return [get_rule, get_clause]


def extract_tool_calls(messages: Sequence[BaseMessage]) -> list[ToolCallRecord]:
    results = {m.tool_call_id: str(m.content) for m in messages if isinstance(m, ToolMessage)}
    records: list[ToolCallRecord] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            # ToolStrategy delivers the structured answer as a tool call; it is not a tool use.
            if call["name"] == RESPONSE_TOOL:
                continue
            args = list(call["args"].values())
            records.append(
                ToolCallRecord(
                    name=call["name"],
                    argument=str(args[0]) if args else "",
                    refused=results.get(call["id"] or "", "").startswith("REFUSED:"),
                )
            )
    return records


def _bedrock_model(settings: Settings) -> BaseChatModel:
    return ChatBedrockConverse(
        model=settings.bedrock_model_id,
        client=make_client("bedrock-runtime", settings),
    )


class BedrockSpecialist:
    def __init__(
        self,
        *,
        settings: Settings,
        model_factory: Callable[[Settings], BaseChatModel] | None = None,
    ) -> None:
        self._settings = settings
        self._model_factory = model_factory or _bedrock_model

    def __call__(
        self, task: SpecialistTask, *, system: str, user: str
    ) -> tuple[SpecialistAuditOutput, list[ToolCallRecord]]:
        agent = create_agent(
            model=self._model_factory(self._settings),
            tools=make_tools(task.rules, task.clauses),
            system_prompt=system,
            # Explicit ToolStrategy: with a raw schema, create_agent picks ProviderStrategy for
            # models whose profile advertises native structured output (Bedrock does). That path
            # raises on the first invalid answer, and constrained JSON competes with tool use
            # (the model emitted get_clause arguments as its final answer). ToolStrategy sends the
            # validation error back to the model; the tool-call limit bounds those corrections.
            response_format=ToolStrategy(SpecialistAuditOutput),
            middleware=[
                ToolCallLimitMiddleware(
                    run_limit=self._settings.max_tool_calls_per_agent, exit_behavior="error"
                )
            ],
        )
        try:
            result = agent.invoke({"messages": [HumanMessage(user)]})
        except ToolCallLimitExceededError as exc:
            raise PipelineError(STAGE, "TOOL_CALL_LIMIT", "Tool-call limit reached.") from exc
        except (ClientError, BotoCoreError) as exc:
            raise PipelineError(STAGE, dependency_error_code(exc), "Model call failed.") from exc
        except (StructuredOutputError, ValidationError) as exc:
            raise _malformed() from exc
        output = result.get("structured_response")
        if not isinstance(output, SpecialistAuditOutput):
            raise _malformed()
        return output, extract_tool_calls(result["messages"])


def _malformed() -> PipelineError:
    return PipelineError(STAGE, "MALFORMED_MODEL_OUTPUT", "Model output did not match the schema.")
