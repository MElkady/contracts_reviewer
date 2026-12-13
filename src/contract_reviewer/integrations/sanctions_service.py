"""OpenSanctions matching API client for counterparty screening."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import NoReturn

import httpx
from pydantic import BaseModel, ConfigDict, Field

from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import JurisdictionCode, SanctionsResult

_STAGE = "sanctions_screening"
_RESULT_LIMIT = 5
_TOPICS: tuple[str, ...] = ("sanction", "sanction.linked")


class _OpenSanctionsModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class OpenSanctionsEntity(_OpenSanctionsModel):
    id: str
    caption: str
    score: float = Field(ge=0, le=1)
    match: bool
    properties: dict[str, list[str]] = Field(default_factory=dict)
    last_change: str | None = None


class OpenSanctionsQueryResult(_OpenSanctionsModel):
    status: int
    results: list[OpenSanctionsEntity]


class OpenSanctionsResponse(_OpenSanctionsModel):
    responses: dict[str, OpenSanctionsQueryResult] = Field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fail(error_code: str, safe_message: str) -> NoReturn:
    raise PipelineError(_STAGE, error_code, safe_message) from None


def sanctions_list_version(settings: Settings) -> str:
    """Return the audit-facing list identifier for the configured dataset."""
    return f"opensanctions:{settings.open_sanctions_dataset}"


def _endpoint(settings: Settings) -> str:
    base = settings.open_sanctions_api_url.rstrip("/")
    return f"{base}/match/{settings.open_sanctions_dataset}"


def _last_change_utc(value: str | None) -> datetime | None:
    """Parse the API's naive ISO timestamp as UTC; missing values stay `None`."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        _fail(
            "API_INVALID_RESPONSE",
            "OpenSanctions returned an unparseable last_change timestamp.",
        )
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _post_match(settings: Settings, name: str, transport: httpx.BaseTransport | None) -> str:
    """POST one name query and return the raw response body."""
    params: dict[str, str | list[str]] = {
        "topics": list(_TOPICS),
        "threshold": str(settings.open_sanctions_match_threshold),
        "limit": str(_RESULT_LIMIT),
    }
    headers = {"Authorization": f"ApiKey {settings.open_sanctions_api_key.get_secret_value()}"}
    body = {"queries": {"q": {"schema": "Company", "properties": {"name": [name]}}}}

    try:
        with httpx.Client(transport=transport, timeout=settings.open_sanctions_timeout_s) as client:
            response = client.post(_endpoint(settings), params=params, headers=headers, json=body)
    except httpx.TimeoutException:
        _fail("API_TIMEOUT", "OpenSanctions request timed out.")
    except httpx.InvalidURL:
        _fail("API_UNAVAILABLE", "OpenSanctions API URL is invalid.")
    except UnicodeEncodeError:
        _fail("API_AUTH_ERROR", "OpenSanctions API key contains unsupported characters.")
    except ValueError:
        _fail("API_UNAVAILABLE", "OpenSanctions API URL is invalid.")
    except httpx.HTTPError:
        _fail("API_UNAVAILABLE", "OpenSanctions request failed.")

    if response.status_code in (401, 403):
        _fail("API_AUTH_ERROR", "OpenSanctions rejected the API credentials.")
    if not response.is_success:
        _fail("API_UNAVAILABLE", f"OpenSanctions returned HTTP {response.status_code}.")
    return response.text


def _query_result(raw: str) -> OpenSanctionsQueryResult:
    try:
        payload = OpenSanctionsResponse.model_validate_json(raw)
    except ValueError:
        _fail("API_INVALID_RESPONSE", "OpenSanctions returned an invalid response.")

    query = payload.responses.get("q")
    if query is None or query.status != 200:
        _fail("API_QUERY_FAILED", "OpenSanctions did not return a successful query result.")
    return query


def screen_counterparty(
    counterparty_name: str,
    jurisdiction: JurisdictionCode,
    *,
    settings: Settings,
    transport: httpx.BaseTransport | None = None,
    now: Callable[[], datetime] = _utc_now,
) -> SanctionsResult:
    """Screen a counterparty name through the OpenSanctions matching API."""
    del jurisdiction  # Accepted for interface parity; the query is list-wide.
    name = counterparty_name.strip()
    screened_at = now()
    dataset = settings.open_sanctions_dataset
    list_version = sanctions_list_version(settings)

    if not name:
        return SanctionsResult(
            counterparty_name=counterparty_name,
            status="FLAGGED",
            list_scope=dataset,
            list_version=list_version,
            screened_at_utc=screened_at,
            match_basis="EMPTY_NAME",
            details=(
                "Counterparty name is empty; screening was skipped and compliance review "
                "is required."
            ),
        )

    query = _query_result(_post_match(settings, name, transport))
    if not query.results:
        return SanctionsResult(
            counterparty_name=counterparty_name,
            status="CLEAR",
            list_scope=dataset,
            list_version=list_version,
            screened_at_utc=screened_at,
            match_basis="NO_MATCH",
            details=f"No OpenSanctions results in dataset '{dataset}' for '{name}'.",
        )

    top = query.results[0]
    score = round(top.score * 100, 1)
    if top.match:
        return SanctionsResult(
            counterparty_name=counterparty_name,
            status="FLAGGED",
            list_scope=dataset,
            list_version=list_version,
            list_updated_at_utc=_last_change_utc(top.last_change),
            screened_at_utc=screened_at,
            matched_primary_name=top.caption,
            matched_entity_id=top.id,
            programmes=top.properties.get("programId", []),
            match_score=score,
            match_basis="OPENSANCTIONS_MATCH",
            details=(
                f"OpenSanctions reported a match in dataset '{dataset}': score "
                f"{score:.1f}/100 against entity {top.id} ('{top.caption}'). Name "
                "similarity alone does not establish identity; compliance review required."
            ),
        )

    return SanctionsResult(
        counterparty_name=counterparty_name,
        status="CLEAR",
        list_scope=dataset,
        list_version=list_version,
        list_updated_at_utc=_last_change_utc(top.last_change),
        screened_at_utc=screened_at,
        matched_primary_name=top.caption,
        matched_entity_id=top.id,
        programmes=top.properties.get("programId", []),
        match_score=score,
        match_basis="NO_MATCH_ABOVE_THRESHOLD",
        details=(
            f"No OpenSanctions match above the configured threshold in dataset "
            f"'{dataset}'; best score {score:.1f}/100 against entity {top.id} "
            f"('{top.caption}')."
        ),
    )
