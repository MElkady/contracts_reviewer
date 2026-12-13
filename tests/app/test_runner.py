from pathlib import Path
from typing import Any

import pytest

from contract_reviewer import runner
from contract_reviewer.agents.specialist import BedrockSpecialist
from contract_reviewer.graph.context import ReviewContext
from contract_reviewer.models.schemas import CLAUSE_CATEGORIES
from tests.testing_utils import make_settings


class FakeCaller:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class Wiring:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.clients: list[str] = []


@pytest.fixture
def wiring(monkeypatch: pytest.MonkeyPatch) -> Wiring:
    w = Wiring()

    def make_client(service: str, settings: Any) -> object:
        w.clients.append(service)
        return f"client:{service}"

    def recorder(name: str, result: Any = None) -> Any:
        def fake(*args: Any, **kwargs: Any) -> Any:
            w.calls.append((name, args, kwargs))
            return result

        return fake

    monkeypatch.setattr(runner, "make_client", make_client)
    monkeypatch.setattr(runner, "BedrockStructuredCaller", FakeCaller)
    monkeypatch.setattr(runner, "ContractTextStore", lambda *a: ("store", *a))
    monkeypatch.setattr(runner, "load_reviewer_registry", lambda path: {"r@x": "LEGAL_COUNSEL"})
    monkeypatch.setattr(runner, "load_applicable_rules", recorder("rules", []))
    monkeypatch.setattr(runner, "read_playbook_version", recorder("version", "v1"))
    monkeypatch.setattr(runner, "screen_counterparty", recorder("screen", "screened"))
    monkeypatch.setattr(runner, "save_audit_packet", recorder("save"))
    return w


def _build(tmp_path: Path) -> ReviewContext:
    settings = make_settings(contract_data_dir=tmp_path)
    return runner.build_review_context(settings)


def test_every_context_field_is_populated(wiring: Wiring, tmp_path: Path) -> None:
    ctx = _build(tmp_path)
    for name in ReviewContext.__dataclass_fields__:
        assert getattr(ctx, name) is not None, name
    assert ctx.text_store == ("store", tmp_path, ctx.settings.max_contract_chars)
    assert ctx.reviewers == {"r@x": "LEGAL_COUNSEL"}
    assert ctx.model_ids["critic"] == ctx.settings.bedrock_critic_model_id
    assert set(ctx.prompt_versions) == {
        "extractor",
        "drafter",
        "critic",
        *(f"auditor:{c}" for c in CLAUSE_CATEGORIES),
    }
    assert ctx.model_ids["specialists"] == ctx.settings.bedrock_model_id
    assert "auditor" not in ctx.model_ids
    assert wiring.clients == ["dynamodb"]


def test_callers_use_the_configured_models_and_stages(wiring: Wiring, tmp_path: Path) -> None:
    ctx = _build(tmp_path)
    settings = ctx.settings
    seen = {
        c.kwargs["stage"]: (c.kwargs["model_id"], c.kwargs["schema"].__name__)
        for c in (ctx.extractor, ctx.drafter, ctx.critic)
        if isinstance(c, FakeCaller)
    }
    assert seen == {
        "extraction": (settings.bedrock_model_id, "ClauseExtractionOutput"),
        "redline_drafting": (settings.bedrock_model_id, "RedlineDraftOutput"),
        "legal_critic": (settings.bedrock_critic_model_id, "CriticReview"),
    }
    assert isinstance(ctx.specialist, BedrockSpecialist)


def test_storage_functions_are_bound_to_client_and_settings(wiring: Wiring, tmp_path: Path) -> None:
    ctx = _build(tmp_path)
    ctx.load_rules("MSA", "EU")
    assert ctx.read_playbook_version() == "v1"
    assert ctx.screen("Acme", "EU") == "screened"
    ctx.save_packet("packet")  # type: ignore[arg-type]
    by_name = {name: (args, kwargs) for name, args, kwargs in wiring.calls}
    bound = {"client": "client:dynamodb", "settings": ctx.settings}
    assert by_name["rules"] == (("MSA", "EU"), bound)
    assert by_name["version"] == ((), bound)
    assert by_name["screen"] == (("Acme", "EU"), {"settings": ctx.settings})
    assert by_name["save"] == (("packet",), bound)
