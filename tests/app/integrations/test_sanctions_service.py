import json
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import SecretStr

from contract_reviewer.integrations.sanctions_service import (
    sanctions_list_version,
    screen_counterparty,
)
from contract_reviewer.models.config import Settings
from contract_reviewer.models.errors import PipelineError

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def _entity(**overrides: object) -> dict[str, object]:
    entity: dict[str, object] = {
        "id": "Q7747",
        "caption": "Volga Freight Holdings LLC",
        "schema": "Company",
        "score": 0.93,
        "match": True,
        "properties": {"programId": ["RUS"]},
        "last_change": "2026-12-01T08:30:00",
    }
    entity.update(overrides)
    return entity


def _payload(*entities: dict[str, object], status: int = 200) -> dict[str, object]:
    return {"responses": {"q": {"status": status, "results": list(entities)}}}


def _screen(
    handler: Callable[[httpx.Request], httpx.Response],
    settings: Settings,
    name: str = "Volga Freight Holdings LLC",
):
    return screen_counterparty(
        name,
        "EU",
        settings=settings,
        transport=httpx.MockTransport(handler),
        now=lambda: NOW,
    )


def _assert_error(exc_info: pytest.ExceptionInfo[PipelineError], code: str) -> None:
    assert exc_info.value.stage == "sanctions_screening"
    assert exc_info.value.error_code == code


def test_request_shape(settings: Settings) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_payload())

    result = _screen(handler, settings)

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert request.url == httpx.URL(
        "https://api.opensanctions.org/match/default?topics=sanction&topics=sanction.linked&threshold=0.7&limit=5"
    )
    assert request.headers["Authorization"] == "ApiKey test-key"
    assert request.url.params.get_list("topics") == ["sanction", "sanction.linked"]
    assert request.url.params["threshold"] == "0.7"
    assert request.url.params["limit"] == "5"
    assert json.loads(request.content) == {
        "queries": {
            "q": {"schema": "Company", "properties": {"name": ["Volga Freight Holdings LLC"]}}
        }
    }
    assert result.list_scope == "default"
    assert result.list_version == "opensanctions:default"


def test_match_maps_to_flagged(settings: Settings) -> None:
    result = _screen(lambda request: httpx.Response(200, json=_payload(_entity())), settings)

    assert result.status == "FLAGGED"
    assert result.provider == "OPEN_SANCTIONS"
    assert result.match_basis == "OPENSANCTIONS_MATCH"
    assert result.match_score == 93.0
    assert result.programmes == ["RUS"]
    assert result.matched_entity_id == "Q7747"
    assert result.matched_primary_name == "Volga Freight Holdings LLC"
    assert result.list_updated_at_utc == datetime(2026, 12, 1, 8, 30, tzinfo=UTC)
    assert result.screened_at_utc == NOW
    assert "does not establish identity" in result.details


def test_result_below_threshold_is_clear(settings: Settings) -> None:
    entity = _entity(match=False, score=0.55, caption="Volga Shipping GmbH")
    result = _screen(lambda request: httpx.Response(200, json=_payload(entity)), settings)

    assert result.status == "CLEAR"
    assert result.match_basis == "NO_MATCH_ABOVE_THRESHOLD"
    assert result.match_score == 55.0
    assert result.matched_primary_name == "Volga Shipping GmbH"


def test_no_results_is_clear(settings: Settings) -> None:
    result = _screen(lambda request: httpx.Response(200, json=_payload()), settings)

    assert result.status == "CLEAR"
    assert result.match_basis == "NO_MATCH"
    assert result.match_score is None
    assert result.matched_entity_id is None
    assert result.matched_primary_name is None
    assert result.list_updated_at_utc is None


def test_empty_name_is_flagged_without_request(settings: Settings) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("no HTTP request expected for an empty name")

    result = _screen(handler, settings, name="   ")

    assert calls == []
    assert result.status == "FLAGGED"
    assert result.match_basis == "EMPTY_NAME"
    assert result.match_score is None


def test_never_emits_blocked(settings: Settings) -> None:
    result = _screen(lambda request: httpx.Response(200, json=_payload(_entity())), settings)

    assert result.status == "FLAGGED"
    assert result.status != "BLOCKED"


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_error(settings: Settings, status_code: int) -> None:
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(status_code), settings)
    _assert_error(exc_info, "API_AUTH_ERROR")


def test_timeout(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(PipelineError) as exc_info:
        _screen(handler, settings)
    _assert_error(exc_info, "API_TIMEOUT")


def test_http_error(settings: Settings) -> None:
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(500), settings)
    _assert_error(exc_info, "API_UNAVAILABLE")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    with pytest.raises(PipelineError) as exc_info:
        _screen(handler, settings)
    _assert_error(exc_info, "API_UNAVAILABLE")


@pytest.mark.parametrize(
    "api_url",
    ["nonsense", "http://host:bad", "http:///missing-host"],
)
def test_invalid_url_is_unavailable(settings: Settings, api_url: str) -> None:
    malformed = settings.model_copy(update={"open_sanctions_api_url": api_url})
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=_payload()), malformed)
    _assert_error(exc_info, "API_UNAVAILABLE")


def test_invalid_json(settings: Settings) -> None:
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, text="{not json"), settings)
    _assert_error(exc_info, "API_INVALID_RESPONSE")


def test_invalid_response_shape(settings: Settings) -> None:
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json={"responses": []}), settings)
    _assert_error(exc_info, "API_INVALID_RESPONSE")


def test_missing_query_key(settings: Settings) -> None:
    payload = {"responses": {"other": {"status": 200, "results": []}}}
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=payload), settings)
    _assert_error(exc_info, "API_QUERY_FAILED")


def test_query_status_error(settings: Settings) -> None:
    payload = _payload(status=503)
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=payload), settings)
    _assert_error(exc_info, "API_QUERY_FAILED")


def test_score_out_of_range_is_invalid_response(settings: Settings) -> None:
    payload = _payload(_entity(score=1.5))
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=payload), settings)
    _assert_error(exc_info, "API_INVALID_RESPONSE")


def test_missing_match_is_invalid_response(settings: Settings) -> None:
    entity = _entity()
    del entity["match"]
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=_payload(entity)), settings)
    _assert_error(exc_info, "API_INVALID_RESPONSE")


def test_missing_results_is_invalid_response(settings: Settings) -> None:
    payload = {"responses": {"q": {"status": 200}}}
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=payload), settings)
    _assert_error(exc_info, "API_INVALID_RESPONSE")


@pytest.mark.parametrize(
    ("payload", "basis"),
    [
        (_payload(_entity(match=False, score=0.55)), "NO_MATCH_ABOVE_THRESHOLD"),
        (_payload(), "NO_MATCH"),
    ],
)
def test_explicit_false_or_empty_results_remain_clear(
    settings: Settings, payload: dict[str, object], basis: str
) -> None:
    result = _screen(lambda request: httpx.Response(200, json=payload), settings)
    assert result.status == "CLEAR"
    assert result.match_basis == basis


def test_non_ascii_api_key_is_auth_error_without_key_leak(settings: Settings) -> None:
    key = "k\u00e9y-\u017e"
    malformed = settings.model_copy(update={"open_sanctions_api_key": SecretStr(key)})
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(200, json=_payload()), malformed)
    _assert_error(exc_info, "API_AUTH_ERROR")
    assert exc_info.value.safe_message == ("OpenSanctions API key contains unsupported characters.")
    assert key not in str(exc_info.value)
    assert key not in repr(exc_info.value)


def test_api_key_not_in_error_or_details(settings: Settings) -> None:
    api_key = settings.open_sanctions_api_key.get_secret_value()
    with pytest.raises(PipelineError) as exc_info:
        _screen(lambda request: httpx.Response(401), settings)

    error = exc_info.value
    assert api_key not in str(error)
    assert api_key not in error.safe_message
    assert api_key not in repr(error)
    assert error.__cause__ is None
    assert error.__suppress_context__

    result = _screen(lambda request: httpx.Response(200, json=_payload(_entity())), settings)
    assert api_key not in result.details
    assert api_key not in result.model_dump_json()


def test_sanctions_list_version(settings: Settings) -> None:
    assert sanctions_list_version(settings) == "opensanctions:default"

    custom = settings.model_copy(update={"open_sanctions_dataset": "eu_fsf"})
    assert sanctions_list_version(custom) == "opensanctions:eu_fsf"
