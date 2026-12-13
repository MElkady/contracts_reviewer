import hashlib
from dataclasses import dataclass
from importlib import resources
from typing import Literal, Protocol

from botocore.exceptions import BotoCoreError, ClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError, dependency_error_code
from contract_reviewer.models.schemas import ClauseCategory
from contract_reviewer.services.aws import make_client

PromptName = Literal["extractor", "drafter", "critic"]


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    sha256: str


def _read_prompt(*parts: str) -> str:
    try:
        path = resources.files("contract_reviewer.prompts").joinpath(*parts)
        return path.read_bytes().decode("utf-8")
    except OSError as exc:
        raise PipelineError("prompt", "PROMPT_MISSING", "Prompt file is missing.") from exc


def load_prompt(name: PromptName) -> Prompt:
    text = _read_prompt(f"{name}.md")
    return Prompt(name=name, text=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())


def load_specialist_prompt(category: ClauseCategory) -> Prompt:
    text = (
        _read_prompt("auditors", "_base.md") + "\n\n" + _read_prompt("auditors", f"{category}.md")
    )
    return Prompt(
        name=f"auditor:{category}",
        text=text,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


class StructuredCaller[T: BaseModel](Protocol):
    def invoke(self, *, system: str, user: str) -> T: ...


def _tool_args(message: object) -> dict | None:
    calls = getattr(message, "tool_calls", None) or []
    if len(calls) != 1 or not isinstance(calls[0].get("args"), dict):
        return None
    return calls[0]["args"]


class BedrockStructuredCaller[T: BaseModel]:
    def __init__(self, *, model_id: str, schema: type[T], stage: str, settings: Settings) -> None:
        self._schema = schema
        self._stage = stage
        chat = ChatBedrockConverse(
            model=model_id,
            client=make_client("bedrock-runtime", settings),
        )
        self._runnable = chat.with_structured_output(schema, include_raw=True)

    def invoke(self, *, system: str, user: str) -> T:
        try:
            result = self._runnable.invoke([SystemMessage(system), HumanMessage(user)])
        except (ClientError, BotoCoreError) as exc:
            raise PipelineError(
                self._stage, dependency_error_code(exc), "Model call failed."
            ) from exc
        except (ValidationError, OutputParserException) as exc:
            raise self._malformed() from exc
        if isinstance(result, self._schema):
            return result
        return self._from_raw(result)

    def _from_raw(self, result: object) -> T:
        if not isinstance(result, dict):
            raise self._malformed()
        parsed = result.get("parsed")
        if isinstance(parsed, self._schema):
            return parsed
        args = _tool_args(result.get("raw"))
        if args is None:
            raise self._malformed()
        cleaned = {k: v for k, v in args.items() if k in self._schema.model_fields or v is not None}
        try:
            return self._schema.model_validate(cleaned)
        except ValidationError as exc:
            raise self._malformed() from exc

    def _malformed(self) -> PipelineError:
        return PipelineError(
            self._stage, "MALFORMED_MODEL_OUTPUT", "Model output did not match the schema."
        )
