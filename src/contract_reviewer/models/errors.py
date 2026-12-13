from typing import Literal

from botocore.exceptions import BotoCoreError, ClientError, ConnectTimeoutError, ReadTimeoutError

DependencyErrorCode = Literal["DEPENDENCY_THROTTLED", "DEPENDENCY_TIMEOUT", "DEPENDENCY_ERROR"]

INFRASTRUCTURE_ERROR_CODES = frozenset({"DEPENDENCY_THROTTLED", "DEPENDENCY_TIMEOUT"})

_THROTTLING_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceQuotaExceededException",
        "ProvisionedThroughputExceededException",
    }
)


class PipelineError(Exception):
    def __init__(self, stage: str, error_code: str, safe_message: str) -> None:
        super().__init__(f"{stage}:{error_code}")
        self.stage = stage
        self.error_code = error_code
        self.safe_message = safe_message


def botocore_error(exc: BaseException) -> BotoCoreError | ClientError | None:
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, BotoCoreError | ClientError):
            return current
        current = current.__cause__
    return None


def dependency_error_code(exc: BaseException) -> DependencyErrorCode:
    found = botocore_error(exc)
    if isinstance(found, ClientError) and found.response.get("Error", {}).get("Code") in (
        _THROTTLING_CODES
    ):
        return "DEPENDENCY_THROTTLED"
    if isinstance(found, ReadTimeoutError | ConnectTimeoutError):
        return "DEPENDENCY_TIMEOUT"
    return "DEPENDENCY_ERROR"
