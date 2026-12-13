import hashlib
import json
from pathlib import Path

import pytest

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.storage.contract_text import (
    canonicalize,
    load_contract_input,
)


def _meta(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "contract_id": "CONTRACT-001",
        "contract_type": "MSA",
        "counterparty_name": "Acme GmbH",
        "counterparty_registration_id": None,
        "jurisdiction": "DE",
        "deal_value_usd": 100000,
        "requested_by": "alice",
        "contract_text_file": "CONTRACT-001.txt",
    }
    base.update(overrides)
    return base


def _write_case(
    data_dir: Path,
    meta: dict[str, object] | None = None,
    text: bytes | None = b"Hello\nWorld\n",
    raw_json: str | None = None,
) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    m = meta if meta is not None else _meta()
    json_path = data_dir / f"{m['contract_id']}.json"
    json_path.write_text(raw_json if raw_json is not None else json.dumps(m), encoding="utf-8")
    if text is not None:
        (data_dir / f"{m['contract_id']}.txt").write_bytes(text)
    return json_path


def _settings(settings: Settings, data_dir: Path, **update: object) -> Settings:
    return settings.model_copy(update={"contract_data_dir": data_dir, **update})


def _code(exc: pytest.ExceptionInfo[PipelineError]) -> tuple[str, str]:
    return exc.value.stage, exc.value.error_code


def test_canonicalize_strips_bom_and_normalizes_newlines() -> None:
    assert canonicalize(b"\xef\xbb\xbfA\r\nB\rC\n") == "A\nB\nC\n"


def test_canonicalize_rejects_nul() -> None:
    with pytest.raises(PipelineError) as exc:
        canonicalize(b"A\x00B")
    assert _code(exc) == ("input_validation", "NUL_BYTE")


def test_load_contract_input_happy_path(tmp_path: Path, settings: Settings) -> None:
    data_dir = tmp_path / "contracts"
    json_path = _write_case(data_dir, text=b"\xef\xbb\xbfHello\r\nWorld\r\n")
    loaded = load_contract_input(json_path, _settings(settings, data_dir))
    assert loaded.contract.contract_id == "CONTRACT-001"
    assert loaded.char_count == len("Hello\nWorld\n")
    assert loaded.input_sha256 == hashlib.sha256(b"Hello\nWorld\n").hexdigest()


@pytest.mark.parametrize(
    "overrides",
    [
        {"deal_value_usd": 0},
        {"deal_value_usd": -5},
        {"jurisdiction": "XX"},
        {"unexpected": 1},
    ],
)
def test_invalid_metadata(overrides: dict[str, object], tmp_path: Path, settings: Settings) -> None:
    data_dir = tmp_path / "contracts"
    json_path = _write_case(data_dir, meta=_meta(**overrides))
    with pytest.raises(PipelineError) as exc:
        load_contract_input(json_path, _settings(settings, data_dir))
    assert _code(exc) == ("input_validation", "INVALID_METADATA")


@pytest.mark.parametrize("bad", ["/etc/passwd", "../CONTRACT-001.txt", "sub/../CONTRACT-001.txt"])
def test_rejects_path_traversal(bad: str, tmp_path: Path, settings: Settings) -> None:
    data_dir = tmp_path / "contracts"
    json_path = _write_case(data_dir, meta=_meta(contract_text_file=bad))
    with pytest.raises(PipelineError) as exc:
        load_contract_input(json_path, _settings(settings, data_dir))
    assert _code(exc) == ("input_validation", "INVALID_TEXT_PATH")


def test_rejects_escaping_symlink(tmp_path: Path, settings: Settings) -> None:
    data_dir = tmp_path / "contracts"
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    json_path = _write_case(data_dir, text=None)
    (data_dir / "CONTRACT-001.txt").symlink_to(outside)
    with pytest.raises(PipelineError) as exc:
        load_contract_input(json_path, _settings(settings, data_dir))
    assert _code(exc) == ("input_validation", "INVALID_TEXT_PATH")


def test_max_chars_applies_after_canonicalization(tmp_path: Path, settings: Settings) -> None:
    data_dir = tmp_path / "contracts"
    small = _settings(settings, data_dir, max_contract_chars=5)
    json_path = _write_case(data_dir, text=b"AB\r\nCD")
    assert load_contract_input(json_path, small).char_count == 5
    (data_dir / "CONTRACT-001.txt").write_bytes(b"ABCDEF")
    with pytest.raises(PipelineError) as exc:
        load_contract_input(json_path, small)
    assert _code(exc) == ("input_validation", "CONTRACT_TOO_LARGE")
