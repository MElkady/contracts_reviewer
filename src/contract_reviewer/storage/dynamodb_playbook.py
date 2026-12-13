"""Playbook seeding and deterministic catalog selection."""

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import TypeAdapter, ValidationError

from contract_reviewer.models.config import (
    Settings,
    applicable_contract_types,
    jurisdiction_chain,
)
from contract_reviewer.models.errors import PipelineError, dependency_error_code
from contract_reviewer.models.schemas import (
    ContractType,
    JurisdictionCode,
    PlaybookRule,
)

_SEED_STAGE = "playbook_seed"
_CATALOG_STAGE = "policy_catalog"

_BATCH_SIZE = 25
_BACKOFF_BASE_S = 0.1
_BACKOFF_MAX_S = 2.0
_RULE_FIELDS = (
    "rule_id",
    "rule_version",
    "rule_status",
    "clause_type",
    "applies_to_contract_types",
    "severity",
    "non_overridable",
    "policy_standard",
    "unacceptable_triggers",
    "fallback_redline_template",
    "negotiation_guidance",
)

_SERIALIZER = TypeSerializer()
_DESERIALIZER = TypeDeserializer()
_RULES_ADAPTER = TypeAdapter(list[PlaybookRule])


@dataclass(frozen=True)
class SeedReport:
    rules: int
    items_written: int
    playbook_version: str


def compute_playbook_version(rules: list[PlaybookRule]) -> str:
    """Stable hash of the whole rule set."""
    payload = json.dumps(
        [rule.model_dump(mode="json") for rule in rules],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _serialized_rule(rule: PlaybookRule, jurisdiction: JurisdictionCode) -> dict[str, Any]:
    values: dict[str, Any] = {name: getattr(rule, name) for name in _RULE_FIELDS}
    values["jurisdiction"] = jurisdiction
    return {name: _SERIALIZER.serialize(value) for name, value in values.items()}


def rule_items(rule: PlaybookRule, playbook_version: str) -> list[dict[str, Any]]:
    """One catalog item per rule jurisdiction."""
    items: list[dict[str, Any]] = []
    for jurisdiction in rule.jurisdiction:
        item = _serialized_rule(rule, jurisdiction)
        item["pk"] = {"S": "CATALOG"}
        item["sk"] = {"S": f"RULE#{rule.rule_id}#VERSION#{rule.rule_version}#{jurisdiction}"}
        item["playbook_version"] = {"S": playbook_version}
        items.append(item)
    return items


def meta_item(playbook_version: str, rule_count: int, seeded_at: datetime) -> dict[str, Any]:
    """Catalog pointer recording which playbook version is live."""
    return {
        "pk": {"S": "CATALOG"},
        "sk": {"S": "META"},
        "playbook_version": {"S": playbook_version},
        "rule_count": {"N": str(rule_count)},
        "seeded_at": {"S": seeded_at.isoformat()},
    }


def load_rules_file(path: Path) -> list[PlaybookRule]:
    """Validate the whole rules file before anything is written."""
    try:
        rules = _RULES_ADAPTER.validate_json(path.read_bytes())
    except OSError, ValidationError, ValueError:
        raise PipelineError(
            _SEED_STAGE, "INVALID_RULES_FILE", "Playbook rules file is missing or invalid."
        ) from None
    seen: set[tuple[str, str]] = set()
    for rule in rules:
        key = (rule.rule_id, rule.rule_version)
        if key in seen:
            raise PipelineError(
                _SEED_STAGE,
                "INVALID_RULES_FILE",
                f"Playbook rules file repeats rule {rule.rule_id} version {rule.rule_version}.",
            )
        seen.add(key)
    return rules


def _dependency_error(stage: str, message: str, exc: BaseException) -> PipelineError:
    return PipelineError(stage, dependency_error_code(exc), message)


def _invalid_catalog_item() -> PipelineError:
    return PipelineError(
        _CATALOG_STAGE,
        "INVALID_CATALOG_ITEM",
        "The playbook catalog contains a malformed item.",
    )


def _required_attribute(item: Mapping[str, Any], name: str) -> Any:
    try:
        return _DESERIALIZER.deserialize(item[name])
    except KeyError, TypeError, ValueError:
        raise _invalid_catalog_item() from None


def _write_batches(
    client: Any,
    table: str,
    items: Sequence[dict[str, Any]],
    max_attempts: int,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    written = 0
    for start in range(0, len(items), _BATCH_SIZE):
        pending = [{"PutRequest": {"Item": item}} for item in items[start : start + _BATCH_SIZE]]
        attempts = 0
        while pending:
            if attempts >= max_attempts:
                raise PipelineError(
                    _SEED_STAGE,
                    "WRITE_INCOMPLETE",
                    "Playbook items could not be written after repeated retries.",
                )
            try:
                response = client.batch_write_item(RequestItems={table: pending})
            except (BotoCoreError, ClientError) as exc:
                raise _dependency_error(_SEED_STAGE, "Writing the playbook failed.", exc) from exc
            unprocessed = response.get("UnprocessedItems", {}).get(table, [])
            written += len(pending) - len(unprocessed)
            pending = unprocessed
            attempts += 1
            # `max_attempts` counts total calls, matching the AWS SDK's
            # `total_max_attempts` convention, so there are max-1 resubmissions.
            if pending and attempts < max_attempts:
                sleep(min(_BACKOFF_BASE_S * 2 ** (attempts - 1), _BACKOFF_MAX_S))
    return written


def seed_playbook(
    rules_file: Path,
    *,
    client: Any,
    settings: Settings,
    sleep: Callable[[float], None] = time.sleep,
) -> SeedReport:
    """Validate and write every rule item plus the version pointer."""
    rules = load_rules_file(rules_file)
    if not rules:
        raise PipelineError(
            _SEED_STAGE, "INVALID_RULES_FILE", "Playbook rules file contains no rules."
        )
    playbook_version = compute_playbook_version(rules)

    items: list[dict[str, Any]] = []
    for rule in rules:
        items.extend(rule_items(rule, playbook_version))
    items.append(meta_item(playbook_version, len(rules), datetime.now(UTC)))

    written = _write_batches(
        client, settings.ddb_playbook_table, items, settings.aws_max_attempts, sleep
    )
    return SeedReport(rules=len(rules), items_written=written, playbook_version=playbook_version)


def _rule_from_item(item: Mapping[str, Any]) -> tuple[PlaybookRule, JurisdictionCode]:
    values = {name: _required_attribute(item, name) for name in _RULE_FIELDS}
    jurisdiction = _required_attribute(item, "jurisdiction")
    values["jurisdiction"] = [jurisdiction]
    try:
        rule = PlaybookRule.model_validate(values)
    except ValidationError:
        raise _invalid_catalog_item() from None
    return rule, jurisdiction


def load_applicable_rules(
    contract_type: ContractType,
    jurisdiction: JurisdictionCode,
    *,
    client: Any,
    settings: Settings,
) -> list[PlaybookRule]:
    """Deterministic catalog selection: selection is by contract type and jurisdiction."""
    chain = jurisdiction_chain(jurisdiction)
    contract_types = applicable_contract_types(contract_type)
    playbook_version = read_playbook_version(client=client, settings=settings)

    merged: dict[tuple[str, str], tuple[PlaybookRule, set[JurisdictionCode]]] = {}
    request: dict[str, Any] = {
        "TableName": settings.ddb_playbook_table,
        "KeyConditionExpression": "pk = :pk AND begins_with(sk, :prefix)",
        "ExpressionAttributeValues": {":pk": {"S": "CATALOG"}, ":prefix": {"S": "RULE#"}},
    }
    while True:
        try:
            response = client.query(**request)
        except (BotoCoreError, ClientError) as exc:
            raise _dependency_error(
                _CATALOG_STAGE, "Reading the rule catalog failed.", exc
            ) from exc
        for item in response.get("Items", []):
            if _required_attribute(item, "playbook_version") != playbook_version:
                continue
            rule, item_jurisdiction = _rule_from_item(item)
            if rule.rule_status != "ACTIVE":
                continue
            if item_jurisdiction not in chain:
                continue
            if not set(rule.applies_to_contract_types) & contract_types:
                continue
            key = (rule.rule_id, rule.rule_version)
            existing = merged.get(key)
            if existing is None:
                merged[key] = (rule, {item_jurisdiction})
            else:
                existing[1].add(item_jurisdiction)
        last_key = response.get("LastEvaluatedKey")
        if not last_key:
            break
        request["ExclusiveStartKey"] = last_key

    if not merged:
        raise PipelineError(
            _CATALOG_STAGE,
            "NO_APPLICABLE_RULES",
            "No ACTIVE playbook rule applies to this contract type and jurisdiction.",
        )

    ordered = [merged[key] for key in sorted(merged)]
    return [
        rule.model_copy(update={"jurisdiction": [code for code in chain if code in matched]})
        for rule, matched in ordered
    ]


def read_playbook_version(*, client: Any, settings: Settings) -> str:
    """Return the version pointer recorded by the last successful seed."""
    try:
        response = client.get_item(
            TableName=settings.ddb_playbook_table,
            Key={"pk": {"S": "CATALOG"}, "sk": {"S": "META"}},
        )
    except (BotoCoreError, ClientError) as exc:
        raise _dependency_error(
            _CATALOG_STAGE, "Reading the playbook version failed.", exc
        ) from exc
    item = response.get("Item")
    if not item:
        raise PipelineError(
            _CATALOG_STAGE, "CATALOG_NOT_SEEDED", "The playbook catalog has no version pointer."
        )
    playbook_version = _required_attribute(item, "playbook_version")
    if not isinstance(playbook_version, str):
        raise _invalid_catalog_item()
    return playbook_version
