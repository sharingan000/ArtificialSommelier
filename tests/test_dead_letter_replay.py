"""Operator DLQ replay against a real RabbitMQ in Docker: nothing lost, nothing duplicated."""

import asyncio
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import aio_pika
import pytest
from pydantic import SecretStr
from testcontainers.community.rabbitmq import RabbitMqContainer

from src.agents.operator import REPLAY_HEADER, OperatorTools, ReplayArguments
from src.pipeline.broker import RabbitTaskQueue, dead_letter_queue
from src.web.settings import Settings

pytestmark = pytest.mark.integration

RABBITMQ_IMAGE: str = "rabbitmq:4.3.5-management-alpine"


@pytest.fixture(scope="module")
def rabbitmq_url() -> Iterator[str]:
    with RabbitMqContainer(RABBITMQ_IMAGE) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(container.port)
        yield f"amqp://{container.username}:{container.password}@{host}:{port}/"


def settings_for(url: str, max_length: int) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("unused"),
        rabbitmq_url=SecretStr(url),
        task_queue=f"it-{uuid4().hex[:8]}",
        queue_max_length=max_length,
    )


async def prepare(settings: Settings, dead_letters: int) -> None:
    queue = RabbitTaskQueue(settings)
    await queue.start()
    await queue.stop()
    connection = await aio_pika.connect(settings.rabbitmq_url.get_secret_value())
    async with connection:
        channel = await connection.channel(publisher_confirms=True)
        for number in range(dead_letters):
            await channel.default_exchange.publish(
                aio_pika.Message(
                    body=b'{"poison": true}',
                    message_id=f"task-{number}",
                    headers={"x-death": "gone", "traceparent": "00-abc-def-01"},
                ),
                routing_key=dead_letter_queue(settings).name,
            )


async def depths(settings: Settings) -> tuple[int, int]:
    connection = await aio_pika.connect(settings.rabbitmq_url.get_secret_value())
    async with connection:
        channel = await connection.channel()
        work = await channel.get_queue(settings.task_queue, ensure=True)
        dlq = await channel.get_queue(dead_letter_queue(settings).name, ensure=True)
        work_state = await work.declare()
        dlq_state = await dlq.declare()
        return work_state.message_count or 0, dlq_state.message_count or 0


def tools(settings: Settings) -> OperatorTools:
    return OperatorTools(settings, MagicMock(), MagicMock(), MagicMock(), AsyncMock())


def test_replay_moves_messages_and_keeps_trace_context(rabbitmq_url: str) -> None:
    settings = settings_for(rabbitmq_url, max_length=100)

    async def scenario() -> None:
        await prepare(settings, dead_letters=3)
        result = await tools(settings).replay(ReplayArguments(limit=2))
        assert result["moved"] == 2
        assert result["stopped_because"] == "limit_reached"
        assert result["messages"][0] == {"task_id": "task-0", "replays_before": 0}
        assert await depths(settings) == (2, 1)
        connection = await aio_pika.connect(settings.rabbitmq_url.get_secret_value())
        async with connection:
            channel = await connection.channel()
            work = await channel.get_queue(settings.task_queue, ensure=True)
            message = await work.get(no_ack=True)
            assert message is not None
            assert message.message_id == "task-0"
            assert message.headers["traceparent"] == "00-abc-def-01"
            assert message.headers[REPLAY_HEADER] == 1
            assert "x-death" not in message.headers

    asyncio.run(scenario())


def test_full_task_queue_stops_replay_without_loss(rabbitmq_url: str) -> None:
    settings = settings_for(rabbitmq_url, max_length=1)

    async def scenario() -> None:
        await prepare(settings, dead_letters=4)
        result = await tools(settings).replay(ReplayArguments(limit=10))
        assert result["stopped_because"].startswith("task_queue_full")
        work, dlq = await depths(settings)
        assert work == result["moved"]
        assert work + dlq == 4

    asyncio.run(scenario())


def test_empty_dead_letter_queue(rabbitmq_url: str) -> None:
    settings = settings_for(rabbitmq_url, max_length=100)

    async def scenario() -> None:
        await prepare(settings, dead_letters=0)
        result = await tools(settings).replay(ReplayArguments(limit=5))
        assert result == {"moved": 0, "messages": [], "stopped_because": "dlq_empty"}

    asyncio.run(scenario())
