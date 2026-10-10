import os
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        help="Run tests against PostgreSQL from APP_* settings",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="Use --run-integration with a running PostgreSQL instance")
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
    pool = MagicMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=connection)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    pool.close = AsyncMock()
    monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=pool))
    return pool
