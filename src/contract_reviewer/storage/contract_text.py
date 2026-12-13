import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from contract_reviewer.models.config import Settings, applicable_contract_types
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import ContractInput

_STAGE = "input_validation"
_BOM = "\ufeff"


def _fail(code: str, message: str) -> PipelineError:
    return PipelineError(_STAGE, code, message)


def canonicalize(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail(
            "INVALID_ENCODING",
            f"Contract text is not valid UTF-8 (invalid byte at offset {exc.start}).",
        ) from None
    if text.startswith(_BOM):
        text = text[1:]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in text:
        raise _fail("NUL_BYTE", "Contract text contains a NUL byte.")
    return text


def text_sha256(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_text_path(data_dir: Path, contract_text_file: str, contract_id: str) -> Path:
    try:
        relative = Path(contract_text_file)
        if relative.is_absolute() or ".." in relative.parts:
            raise _fail(
                "INVALID_TEXT_PATH",
                f"contract_text_file for {contract_id} must be relative and contain no '..'.",
            )
        if relative.parent != Path("."):
            raise _fail(
                "INVALID_TEXT_PATH",
                f"contract_text_file for {contract_id} must be a top-level file name.",
            )
        resolved = (data_dir / relative).resolve()
        inside = resolved.is_relative_to(data_dir.resolve())
    except OSError, RuntimeError, ValueError:
        raise _fail(
            "INVALID_TEXT_PATH", f"contract_text_file for {contract_id} is not a valid path."
        ) from None
    if not inside:
        raise _fail(
            "INVALID_TEXT_PATH",
            f"contract_text_file for {contract_id} resolves outside the contract data directory.",
        )
    if relative.suffix != ".txt":
        raise _fail("INVALID_TEXT_PATH", f"contract_text_file for {contract_id} must end in .txt.")
    if relative.stem != contract_id:
        raise _fail(
            "CONTRACT_ID_MISMATCH",
            f"contract_text_file stem '{relative.stem}' does not match contract_id {contract_id}.",
        )
    return resolved


def _read_canonical(path: Path, contract_id: str, max_chars: int) -> str:
    if not path.is_file():
        raise _fail("TEXT_FILE_MISSING", f"Contract text file for {contract_id} was not found.")
    try:
        raw = path.read_bytes()
    except OSError:
        raise _fail(
            "TEXT_FILE_MISSING", f"Contract text file for {contract_id} could not be read."
        ) from None
    canonical = canonicalize(raw)
    if len(canonical) > max_chars:
        raise _fail(
            "CONTRACT_TOO_LARGE",
            f"Contract {contract_id} has {len(canonical)} characters; the limit is {max_chars}.",
        )
    return canonical


@dataclass(frozen=True)
class LoadedContract:
    contract: ContractInput
    char_count: int
    input_sha256: str


def load_contract_input(json_path: Path, settings: Settings) -> LoadedContract:
    try:
        with json_path.open(encoding="utf-8") as handle:
            payload = json.load(handle, parse_float=Decimal)
        contract = ContractInput.model_validate(payload)
    except (OSError, ValueError) as exc:
        # ValidationError and JSONDecodeError are both ValueError subclasses.
        detail = (
            f"{len(exc.errors())} validation error(s)"
            if isinstance(exc, ValidationError)
            else type(exc).__name__
        )
        raise _fail(
            "INVALID_METADATA", f"Contract metadata {json_path.name} is invalid: {detail}."
        ) from None
    applicable_contract_types(contract.contract_type)
    text_path = resolve_text_path(
        settings.contract_data_dir, contract.contract_text_file, contract.contract_id
    )
    canonical = _read_canonical(text_path, contract.contract_id, settings.max_contract_chars)
    return LoadedContract(
        contract=contract, char_count=len(canonical), input_sha256=text_sha256(canonical)
    )


class ContractTextStore:
    def __init__(self, data_dir: Path, max_chars: int) -> None:
        self._data_dir = data_dir
        self._max_chars = max_chars

    def load(self, contract_id: str, expected_sha256: str) -> str:
        canonical = _read_canonical(
            self._data_dir / f"{contract_id}.txt", contract_id, self._max_chars
        )
        if text_sha256(canonical) != expected_sha256:
            raise _fail(
                "INPUT_HASH_MISMATCH",
                f"Contract text for {contract_id} does not match the recorded input hash.",
            )
        return canonical
