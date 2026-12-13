from pathlib import Path
from typing import Any

import pytest
from botocore.stub import Stubber
from pydantic import TypeAdapter

from contract_reviewer.models.config import (
    applicable_contract_types,
)
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import PlaybookRule
from contract_reviewer.services.aws import make_client
from contract_reviewer.storage.dynamodb_playbook import (
    SeedReport,
    load_applicable_rules,
    read_playbook_version,
    rule_items,
    seed_playbook,
)


def test_unknown_contract_type_is_unsupported():
    with pytest.raises(PipelineError) as exc:
        applicable_contract_types("UNKNOWN")
    assert exc.value.stage == "input_validation"
    assert exc.value.error_code == "UNSUPPORTED_CONTRACT_TYPE"


# --- Playbook seeding, catalog selection -------------------------

PLAYBOOK = Path(__file__).resolve().parents[3] / "data" / "playbook.json"
_DDB_METHODS = {"batch_write_item", "query", "get_item"}


def _load_rules() -> list[PlaybookRule]:
    return TypeAdapter(list[PlaybookRule]).validate_json(PLAYBOOK.read_bytes())


def _rule(rule_id: str) -> PlaybookRule:
    return next(rule for rule in _load_rules() if rule.rule_id == rule_id)


def _catalog_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rule in _load_rules():
        items.extend(rule_items(rule, "v1"))
    return items


class _RecordingClient:
    """Records request kwargs, then delegates to the stubbed boto3 client."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        target = getattr(self.inner, name)
        if name not in _DDB_METHODS:
            return target

        def call(**kwargs: Any) -> Any:
            self.calls.append((name, kwargs))
            return target(**kwargs)

        return call


def _meta_response(version: str = "v1") -> dict[str, Any]:
    return {
        "Item": {
            "pk": {"S": "CATALOG"},
            "sk": {"S": "META"},
            "playbook_version": {"S": version},
        }
    }


def test_seed_writes_expected_items(settings):
    client = make_client("dynamodb", settings)
    recording = _RecordingClient(client)
    stubber = Stubber(client)
    stubber.add_response("batch_write_item", {"UnprocessedItems": {}})

    with stubber:
        report = seed_playbook(PLAYBOOK, client=recording, settings=settings)

    stubber.assert_no_pending_responses()
    assert isinstance(report, SeedReport)
    assert (report.rules, report.items_written) == (5, 7)

    writes = [params for name, params in recording.calls if name == "batch_write_item"]
    puts = writes[0]["RequestItems"][settings.ddb_playbook_table]
    assert len(puts) == 7

    items = [put["PutRequest"]["Item"] for put in puts]
    catalog_items = [item for item in items if item["pk"]["S"] == "CATALOG"]
    assert len(catalog_items) == 7
    assert len(items) == len(catalog_items)

    meta = next(item for item in catalog_items if item["sk"] == {"S": "META"})
    assert meta["playbook_version"] == {"S": report.playbook_version}
    assert meta["rule_count"] == {"N": "5"}
    assert all(
        item["playbook_version"] == {"S": report.playbook_version}
        for item in items
        if item["sk"] != {"S": "META"}
    )


def test_invalid_file_writes_nothing(tmp_path, settings):
    bad = tmp_path / "rules.json"
    bad.write_text('[{"rule_id": "RULE-X"}]', encoding="utf-8")
    client = make_client("dynamodb", settings)
    recording = _RecordingClient(client)
    stubber = Stubber(client)

    with stubber, pytest.raises(PipelineError) as exc_info:
        seed_playbook(bad, client=recording, settings=settings)

    stubber.assert_no_pending_responses()
    assert recording.calls == []
    assert (exc_info.value.stage, exc_info.value.error_code) == (
        "playbook_seed",
        "INVALID_RULES_FILE",
    )


@pytest.mark.parametrize(
    "ctype,jur,expected",
    [
        ("MSA", "DE", ["RULE-IND-003", "RULE-LOL-001", "RULE-SLA-005", "RULE-TRM-004"]),
        ("DPA", "DE", ["RULE-DPA-002"]),
        (
            "MSA_DPA",
            "UK",
            ["RULE-DPA-002", "RULE-IND-003", "RULE-LOL-001", "RULE-SLA-005", "RULE-TRM-004"],
        ),
    ],
)
def test_rule_selection_is_deterministic(ctype, jur, expected, settings):
    client = make_client("dynamodb", settings)
    stubber = Stubber(client)
    stubber.add_response("get_item", _meta_response())
    stubber.add_response("query", {"Items": _catalog_items(), "Count": 6})

    with stubber:
        rules = load_applicable_rules(ctype, jur, client=client, settings=settings)

    stubber.assert_no_pending_responses()
    assert [rule.rule_id for rule in rules] == expected


def test_rule_selection_merges_matched_jurisdictions(settings):
    client = make_client("dynamodb", settings)
    stubber = Stubber(client)
    stubber.add_response("get_item", _meta_response())
    stubber.add_response("query", {"Items": _catalog_items(), "Count": 6})

    with stubber:
        rules = load_applicable_rules("DPA", "DE", client=client, settings=settings)

    assert rules[0].jurisdiction == ["EU"]


def test_rule_selection_paginates(settings):
    client = make_client("dynamodb", settings)
    items = _catalog_items()
    stubber = Stubber(client)
    stubber.add_response("get_item", _meta_response())
    stubber.add_response(
        "query",
        {
            "Items": items[:3],
            "Count": 3,
            "LastEvaluatedKey": {"pk": {"S": "CATALOG"}, "sk": {"S": "x"}},
        },
    )
    stubber.add_response("query", {"Items": items[3:], "Count": len(items) - 3})

    with stubber:
        rules = load_applicable_rules("MSA", "DE", client=client, settings=settings)

    stubber.assert_no_pending_responses()
    assert [rule.rule_id for rule in rules] == [
        "RULE-IND-003",
        "RULE-LOL-001",
        "RULE-SLA-005",
        "RULE-TRM-004",
    ]


def test_read_playbook_version_requires_seed(settings):
    client = make_client("dynamodb", settings)
    stubber = Stubber(client)
    stubber.add_response("get_item", {})

    with stubber, pytest.raises(PipelineError) as exc_info:
        read_playbook_version(client=client, settings=settings)

    assert (exc_info.value.stage, exc_info.value.error_code) == (
        "policy_catalog",
        "CATALOG_NOT_SEEDED",
    )


def test_client_error_becomes_pipeline_error(settings):
    client = make_client("dynamodb", settings)
    stubber = Stubber(client)
    stubber.add_response("get_item", _meta_response())
    stubber.add_client_error(
        "query", service_error_code="InternalServerError", http_status_code=500
    )

    with stubber, pytest.raises(PipelineError) as exc_info:
        load_applicable_rules("MSA", "DE", client=client, settings=settings)

    assert (exc_info.value.stage, exc_info.value.error_code) == (
        "policy_catalog",
        "DEPENDENCY_ERROR",
    )


def test_stale_catalog_items_are_ignored(settings):
    current_rules = [rule for rule in _load_rules() if rule.rule_id != "RULE-LOL-001"]
    items: list[dict[str, Any]] = []
    for rule in current_rules:
        items.extend(rule_items(rule, "v2"))
    items.append(rule_items(_rule("RULE-LOL-001"), "v1")[0])

    class Client:
        def get_item(self, **kwargs):
            return {"Item": {"playbook_version": {"S": "v2"}}}

        def query(self, **kwargs):
            return {"Items": items}

    rules = load_applicable_rules("MSA", "DE", client=Client(), settings=settings)

    assert "RULE-LOL-001" not in [rule.rule_id for rule in rules]


@pytest.mark.parametrize("field", ["playbook_version", "severity"])
def test_malformed_catalog_item_fails_closed(settings, field):
    items = _catalog_items()
    del items[0][field]

    class Client:
        def get_item(self, **kwargs):
            return _meta_response()

        def query(self, **kwargs):
            return {"Items": items}

    with pytest.raises(PipelineError) as exc_info:
        load_applicable_rules("MSA", "DE", client=Client(), settings=settings)

    assert (exc_info.value.stage, exc_info.value.error_code) == (
        "policy_catalog",
        "INVALID_CATALOG_ITEM",
    )


def test_malformed_playbook_meta_fails_closed(settings):
    class Client:
        def get_item(self, **kwargs):
            return {"Item": {"pk": {"S": "CATALOG"}, "sk": {"S": "META"}}}

    with pytest.raises(PipelineError) as exc_info:
        read_playbook_version(client=Client(), settings=settings)

    assert (exc_info.value.stage, exc_info.value.error_code) == (
        "policy_catalog",
        "INVALID_CATALOG_ITEM",
    )
