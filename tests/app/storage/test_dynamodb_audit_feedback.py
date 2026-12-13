import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from botocore.stub import Stubber

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import FinalAuditPacket
from contract_reviewer.services.aws import make_client
from contract_reviewer.storage.dynamodb_audit_feedback import save_audit_packet

TIMESTAMP = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)


def _packet() -> FinalAuditPacket:
    return FinalAuditPacket(
        contract_id="c-1",
        run_id="run-1",
        sanctions_snapshot_id="snap-1",
        input_sha256="a" * 64,
        counterparty_name="Acme GmbH",
        contract_type="MSA",
        jurisdiction="DE",
        deal_value_usd=Decimal("1250000.50"),
        final_status="HITL_APPROVED",
        playbook_version="pv-1",
        executive_brief="Approved after review.",
        audit_timestamp_utc=TIMESTAMP,
    )


def _client_and_stubber(settings: Settings) -> tuple[Any, Stubber]:
    client = make_client("dynamodb", settings)
    return client, Stubber(client)


def _save_and_capture(settings: Settings) -> list[dict[str, Any]]:
    client, stubber = _client_and_stubber(settings)
    captured: dict[str, Any] = {}

    def capture(params: dict[str, Any], **_: Any) -> None:
        captured.update(params)

    client.meta.events.register("before-parameter-build.dynamodb.TransactWriteItems", capture)
    stubber.add_response("transact_write_items", {})
    with stubber:
        save_audit_packet(_packet(), client=client, settings=settings)
    return captured["TransactItems"]


def test_packet_history_and_latest_in_one_transaction(settings: Settings) -> None:
    items = _save_and_capture(settings)

    assert len(items) == 2
    history, latest = items[0]["Put"], items[1]["Put"]
    assert history["TableName"] == settings.ddb_audit_feedback_table
    assert history["Item"]["pk"] == {"S": "CONTRACT#c-1"}
    assert history["Item"]["sk"] == {"S": f"AUDIT#{TIMESTAMP.isoformat()}#run-1"}
    assert history["ConditionExpression"] == "attribute_not_exists(#pk)"
    assert history["ExpressionAttributeNames"] == {"#pk": "pk"}
    assert set(re.findall(r"#\w+", history["ConditionExpression"])) == set(
        history["ExpressionAttributeNames"]
    )
    assert latest["Item"]["pk"] == {"S": "CONTRACT#c-1"}
    assert latest["Item"]["sk"] == {"S": "AUDIT#LATEST"}
    assert "ConditionExpression" not in latest
    for put in (history, latest):
        assert put["Item"]["run_id"] == {"S": "run-1"}
        assert put["Item"]["final_status"] == {"S": "HITL_APPROVED"}
        assert put["Item"]["audit_timestamp_utc"] == {"S": TIMESTAMP.isoformat()}
        assert "packet_json" in put["Item"]


def test_transaction_cancelled_is_dependency_error(settings: Settings) -> None:
    client, stubber = _client_and_stubber(settings)
    stubber.add_client_error(
        "transact_write_items",
        service_error_code="TransactionCanceledException",
        service_message="Transaction cancelled",
    )
    with stubber, pytest.raises(PipelineError) as raised:
        save_audit_packet(_packet(), client=client, settings=settings)
    assert raised.value.stage == "audit_storage"
    assert raised.value.error_code == "DEPENDENCY_ERROR"
    assert raised.value.safe_message == "Writing the audit packet failed."


def test_packet_json_round_trips(settings: Settings) -> None:
    items = _save_and_capture(settings)
    for entry in items:
        item = entry["Put"]["Item"]
        assert FinalAuditPacket.model_validate_json(item["packet_json"]["S"]) == _packet()
