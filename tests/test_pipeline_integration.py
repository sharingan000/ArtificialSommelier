"""Backpressure, dead-lettering and shutdown against a real RabbitMQ in Docker."""

import asyncio
import math
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from faststream.rabbit import RabbitQueue
from pydantic import SecretStr
from testcontainers.community.rabbitmq import RabbitMqContainer

from src.pipeline.broker import (
    QueueFullError,
    QueueUnavailableError,
    RabbitTaskQueue,
    TaskMessage,
    dead_letter_queue,
)
from src.pipeline.model import LoadedModel
from src.pipeline.source import run_source
from src.pipeline.worker import TaskProcessor, Worker
from src.web.settings import Settings
from tests.test_worker import INFO, FakePredictor, FakeStore

pytestmark = pytest.mark.integration

RABBITMQ_IMAGE: str = "rabbitmq:4.3.5-management-alpine"
WAIT_SECONDS: float = 30.0


@pytest.fixture(scope="module")
def rabbitmq_url() -> Iterator[str]:
    with RabbitMqContainer(RABBITMQ_IMAGE) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(container.port)
        yield f"amqp://{container.username}:{container.password}@{host}:{port}/"


@pytest.fixture
def make_settings(rabbitmq_url: str, clean_app_environment: None) -> Callable[..., Settings]:
    def build(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "db_password": SecretStr("unused"),
            "rabbitmq_url": SecretStr(rabbitmq_url),
            "task_queue": f"it-{uuid4().hex[:8]}",
            "worker_concurrency": 2,
            "inference_delay_seconds": 0.05,
            "retry_delay_seconds": 0.0,
            **overrides,
        }
        return Settings(_env_file=None, **values)

    return build


def make_task() -> TaskMessage:
    return TaskMessage(
        task_id=uuid4(), origin="it", text="floral and sweet", submitted_at=datetime.now(UTC)
    )


@asynccontextmanager
async def running_worker(settings: Settings, store: FakeStore) -> AsyncIterator[Worker]:
    worker = Worker(settings, MagicMock())
    with ThreadPoolExecutor(max_workers=settings.worker_concurrency) as executor:
        model = LoadedModel(info=INFO, predictor=FakePredictor())
        worker.subscribe(
            TaskProcessor(
                model,
                store,  # type: ignore[arg-type]
                executor,
                settings.inference_delay_seconds,
            )
        )
        await worker.broker.connect()
        await worker.broker.declare_queue(dead_letter_queue(settings))
        await worker.broker.start()
        try:
            yield worker
        finally:
            await worker.broker.stop()


async def ready_messages(queue: RabbitTaskQueue, name: str) -> int:
    declared = await queue.broker.declare_queue(RabbitQueue(name, declare=False))
    result = await declared.declare()
    return result.message_count or 0


async def wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(WAIT_SECONDS):
        while not condition():
            await asyncio.sleep(0.05)


def test_full_queue_slows_the_source_without_losing_tasks(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(queue_max_length=5)
    store = FakeStore()
    descriptions = [(f"row-{index}", f"floral note {index}") for index in range(30)]

    async def scenario() -> None:
        queue = RabbitTaskQueue(settings)
        await queue.start()
        accepted = 0
        with pytest.raises(QueueFullError):
            for _ in range(20):
                await queue.publish(make_task())
                accepted += 1
        assert accepted == settings.queue_max_length + 1
        assert await queue.retry_after_seconds() == math.ceil(settings.model_load_timeout_seconds)

        source = asyncio.create_task(run_source(queue, iter(descriptions), "overflow"))
        await asyncio.sleep(1.0)
        assert not source.done()
        assert await ready_messages(queue, settings.task_queue) <= accepted

        async with running_worker(settings, store):
            stats = await asyncio.wait_for(source, WAIT_SECONDS)
            assert await queue.retry_after_seconds() >= 1
            await wait_until(lambda: len(store.results) == accepted + len(descriptions))
        await queue.stop()

        assert stats.published == len(descriptions)
        assert stats.rejected > 0
        assert store.attempts == accepted + len(descriptions)

    asyncio.run(scenario())


def test_failing_and_invalid_messages_end_in_the_dead_letter_queue(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(delivery_limit=2)
    store = FakeStore()
    store.error = RuntimeError("model is broken")

    async def scenario() -> None:
        queue = RabbitTaskQueue(settings)
        await queue.start()
        async with running_worker(settings, store):
            await queue.publish(make_task())
            await queue.broker.publish("not a task", queue=settings.task_queue)
            dlq = dead_letter_queue(settings).name
            deadline = asyncio.get_running_loop().time() + WAIT_SECONDS
            while await ready_messages(queue, dlq) < 2:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.1)
        assert await ready_messages(queue, settings.task_queue) == 0
        await queue.stop()

    asyncio.run(scenario())
    assert store.attempts == settings.delivery_limit + 1
    assert store.results == {}


def test_graceful_stop_finishes_taken_messages_and_returns_the_rest(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(inference_delay_seconds=0.5)
    store = FakeStore()
    total = 6

    async def scenario() -> None:
        queue = RabbitTaskQueue(settings)
        await queue.start()
        for _ in range(total):
            await queue.publish(make_task())
        async with running_worker(settings, store) as worker:
            await wait_until(
                lambda: (
                    worker.processor is not None
                    and worker.processor.in_flight == settings.prefetch_count
                )
            )
        finished_by_first_worker = len(store.results)
        assert finished_by_first_worker == settings.prefetch_count
        async with asyncio.timeout(WAIT_SECONDS):
            while (
                await ready_messages(queue, settings.task_queue) < total - finished_by_first_worker
            ):
                await asyncio.sleep(0.05)

        async with running_worker(settings, store):
            await wait_until(lambda: len(store.results) == total)
        await queue.stop()

    asyncio.run(scenario())
    assert store.attempts == total


def test_publish_to_a_deleted_queue_is_not_reported_as_delivered(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings()

    async def scenario() -> None:
        queue = RabbitTaskQueue(settings)
        await queue.start()
        assert queue.queue is not None
        await queue.queue.delete(if_unused=False, if_empty=False)
        with pytest.raises(QueueUnavailableError):
            await queue.publish(make_task())
        await queue.publish(make_task())
        assert await ready_messages(queue, settings.task_queue) == 1
        await queue.stop()

    asyncio.run(scenario())
