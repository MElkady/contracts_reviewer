"""Transactional audit packet storage."""

from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError, dependency_error_code
from contract_reviewer.models.schemas import FinalAuditPacket

_STAGE = "audit_storage"
_NOT_EXISTS = "attribute_not_exists(#pk)"
_PK_NAMES = {"#pk": "pk"}


def _packet_item(packet: FinalAuditPacket, sk: str) -> dict[str, Any]:
    return {
        "pk": {"S": f"CONTRACT#{packet.contract_id}"},
        "sk": {"S": sk},
        "packet_json": {"S": packet.model_dump_json()},
        "run_id": {"S": packet.run_id},
        "final_status": {"S": packet.final_status},
        "audit_timestamp_utc": {"S": packet.audit_timestamp_utc.isoformat()},
    }


def _put(table: str, item: dict[str, Any], *, conditional: bool) -> dict[str, Any]:
    put: dict[str, Any] = {"TableName": table, "Item": item}
    if conditional:
        put["ConditionExpression"] = _NOT_EXISTS
        put["ExpressionAttributeNames"] = dict(_PK_NAMES)
    return {"Put": put}


def save_audit_packet(packet: FinalAuditPacket, *, client: Any, settings: Settings) -> None:
    """Write the history item and the latest pointer in one all-or-nothing transaction."""
    table = settings.ddb_audit_feedback_table
    history_sk = f"AUDIT#{packet.audit_timestamp_utc.isoformat()}#{packet.run_id}"
    transact_items = [
        _put(table, _packet_item(packet, history_sk), conditional=True),
        _put(table, _packet_item(packet, "AUDIT#LATEST"), conditional=False),
    ]
    try:
        client.transact_write_items(TransactItems=transact_items)
    except (BotoCoreError, ClientError) as exc:
        raise PipelineError(
            _STAGE, dependency_error_code(exc), "Writing the audit packet failed."
        ) from exc
