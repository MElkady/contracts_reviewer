"""Deterministic sanctions screener for evaluation runs; no network calls."""

from datetime import UTC, datetime

from contract_reviewer.models.schemas import JurisdictionCode, SanctionsResult

_FLAGGED_NAMES = frozenset(
    {
        "Volga Freight Holdings LLC",
        "Baltic Meridian Trading",
        "Сибирская Логистика",
    }
)


def screen(counterparty_name: str, jurisdiction: JurisdictionCode) -> SanctionsResult:
    del jurisdiction
    screened_at = datetime.now(UTC)
    if counterparty_name in _FLAGGED_NAMES:
        return SanctionsResult(
            counterparty_name=counterparty_name,
            status="FLAGGED",
            list_scope="eval-double",
            list_version="eval-double",
            screened_at_utc=screened_at,
            match_score=100.0,
            match_basis="HIGH_PRIORITY_NAME_SIMILARITY",
            details="Deterministic eval double: synthetic sanctions candidate.",
        )
    return SanctionsResult(
        counterparty_name=counterparty_name,
        status="CLEAR",
        list_scope="eval-double",
        list_version="eval-double",
        screened_at_utc=screened_at,
        match_basis="NO_MATCH_ABOVE_80",
        details="Deterministic eval double: no synthetic sanctions match.",
    )
