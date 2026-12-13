from collections.abc import Iterator

import pytest

from contract_reviewer.models.config import Settings, load_settings


@pytest.fixture
def settings_env() -> dict[str, str]:
    return {
        "AWS_REGION": "eu-west-1",
        "BEDROCK_MODEL_ID": "global.amazon.ergo-1.0",
        "BEDROCK_CRITIC_MODEL_ID": "global.moonshotai.kimi-k3",
        "BEDROCK_JUDGE_MODEL_ID": "judge-model-id",
        "AGENTCORE_MEMORY_ID": "memory-id",
        "DDB_PLAYBOOK_TABLE": "LegalPlaybookTable",
        "DDB_AUDIT_FEEDBACK_TABLE": "ContractAuditAndFeedbackTable",
        "OPEN_SANCTIONS_API_KEY": "test-key",
        "CONTRACT_DATA_DIR": "data/contracts",
        "REVIEWER_REGISTRY_PATH": "data/reviewers.json",
        "AWS_MAX_ATTEMPTS": "5",
        "AWS_CONNECT_TIMEOUT_S": "10",
        "AWS_READ_TIMEOUT_S": "300",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "langsmith-api-key",
        "LANGSMITH_ENDPOINT": "https://eu.api.smith.langchain.com",
        "LANGSMITH_PROJECT": "aws-vendor-contract-review",
        "HITL_DEAL_VALUE_THRESHOLD_USD": "50000",
        "AUTO_APPROVE_MAX_DEAL_USD": "250000",
        "MAX_CONTRACT_CHARS": "100000",
        "MAX_REDLINE_REVISIONS": "2",
        "EVAL_REPETITIONS": "3",
    }


@pytest.fixture
def settings(settings_env: dict[str, str]) -> Settings:
    return load_settings(settings_env, dotenv_path=None)


@pytest.fixture(autouse=True)
def _isolated_aws_and_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    yield
