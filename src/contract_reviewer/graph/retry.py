from collections.abc import Callable

from contract_reviewer.models.errors import PipelineError
from contract_reviewer.models.schemas import ModelRetry

# Failures caused by the model's output: schema mismatch or a deterministic validator rejecting it.
# Dependency, throttling, tool-limit and configuration errors are deliberately absent: botocore
# already retries transient faults, and the rest are not fixed by asking the model again.
RETRYABLE_ERROR_CODES = frozenset(
    {
        "MALFORMED_MODEL_OUTPUT",
        "CATEGORY_MISMATCH",
        "EMPTY_QUOTE",
        "CITATION_NOT_FOUND",
        "MODEL_SUPPLIED_SPAN",
        "UNKNOWN_RULE",
        "INVALID_VIOLATION",
        "INVALID_EVIDENCE",
        "INVALID_REDLINE",
        "PASS_WITHOUT_EVIDENCE",
        "UNCERTAIN_WITHOUT_RATIONALE",
        "ASSESSMENT_COVERAGE_MISMATCH",
        "VIOLATION_ASSESSMENT_MISMATCH",
        "REDLINE_COVERAGE_MISMATCH",
    }
)


def run_with_retry[T](attempt: Callable[[], T], *, stage: str, retries: list[ModelRetry]) -> T:
    """Run a model call plus its validation, retrying at most once on a bad model output.

    `attempt` must call the model and run the same validation every time. The first failure is
    recorded in `retries`; if the retry also fails, its error propagates unchanged (fail closed).
    """
    try:
        return attempt()
    except PipelineError as exc:
        if exc.error_code not in RETRYABLE_ERROR_CODES:
            raise
        retries.append(ModelRetry(stage=stage, error_code=exc.error_code))
    return attempt()
