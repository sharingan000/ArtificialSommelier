import os
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

from src.pipeline.broker import QueueFullError, QueueUnavailableError, TaskMessage
from src.web import main


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        help="Run tests against PostgreSQL from APP_* settings and RabbitMQ in Docker",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="Use --run-integration with PostgreSQL and Docker available")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def clean_app_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.startswith("APP_"):
            monkeypatch.delenv(name)


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    connection = AsyncMock()
    connection.fetchval.return_value = "17.11"
    connection.transaction = MagicMock()
    connection.transaction.return_value.__aenter__ = AsyncMock()
    connection.transaction.return_value.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=connection)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    pool.close = AsyncMock()
    monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=pool))
    return pool


class FakeTaskQueue:
    def __init__(self) -> None:
        self.published: list[TaskMessage] = []
        self.is_full = False
        self.is_available = True
        self.retry_after = 5
        self.stopped = False

    async def start(self) -> None:
        if not self.is_available:
            raise QueueUnavailableError

    async def stop(self) -> None:
        self.stopped = True

    async def publish(self, task: TaskMessage) -> None:
        if not self.is_available:
            raise QueueUnavailableError
        if self.is_full:
            raise QueueFullError
        self.published.append(task)

    async def retry_after_seconds(self) -> int:
        return self.retry_after

    async def ping(self) -> bool:
        return self.is_available


@pytest.fixture(autouse=True)
def task_queue(monkeypatch: pytest.MonkeyPatch) -> FakeTaskQueue:
    fake = FakeTaskQueue()
    monkeypatch.setattr(main, "RabbitTaskQueue", lambda settings: fake)
    return fake
