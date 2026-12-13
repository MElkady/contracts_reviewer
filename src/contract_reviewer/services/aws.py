from functools import cache
from typing import Literal

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from langgraph_checkpoint_aws import AgentCoreMemorySaver

from contract_reviewer.graph.checkpoint import checkpoint_serde
from contract_reviewer.models.config import Settings


def botocore_config(settings: Settings) -> Config:
    return Config(
        retries={"mode": "adaptive", "max_attempts": settings.aws_max_attempts},
        connect_timeout=settings.aws_connect_timeout_s,
        read_timeout=settings.aws_read_timeout_s,
    )


@cache
def _session(profile: str | None, region: str) -> boto3.Session:
    return boto3.Session(profile_name=profile, region_name=region)


def make_client(
    service_name: Literal["bedrock-runtime", "dynamodb", "bedrock-agentcore"],
    settings: Settings,
) -> BaseClient:
    session = _session(settings.aws_profile, settings.aws_region)
    return session.client(service_name, config=botocore_config(settings))


def make_checkpointer(settings: Settings) -> AgentCoreMemorySaver:
    # The saver builds its own boto3 client; the profile comes from AWS_PROFILE.
    return AgentCoreMemorySaver(
        settings.agentcore_memory_id,
        serde=checkpoint_serde(),
        region_name=settings.aws_region,
        config=botocore_config(settings),
    )
