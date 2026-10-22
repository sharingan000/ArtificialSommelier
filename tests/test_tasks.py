import json
from collections.abc import Iterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.pipeline.broker import QueueFullError
from src.pipeline.storage import INSERT_PENDING
from src.web.main import create_app
from src.web.settings import Settings
from tests.conftest import FakeTaskQueue


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(_env_file=None, db_password=SecretStr("test-password"))


@pytest.fixture
def connection(pool: MagicMock) -> AsyncMock:
    return pool.acquire.return_value.__aenter__.return_value


@pytest.fixture
def client(settings: Settings, pool: MagicMock) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


def rollback_error(connection: AsyncMock) -> object:
    return connection.transaction.return_value.__aexit__.await_args.args[0]


def test_task_is_recorded_and_published_in_one_transaction(
    client: TestClient, task_queue: FakeTaskQueue, connection: AsyncMock
) -> None:
    response = client.post("/api/v1/tasks", json={"text": "  floral and sweet  "})

    assert response.status_code == 202
    task_id = response.json()["task_id"]
    assert response.json() == {"task_id": task_id, "status": "pending"}
    assert response.headers["Location"] == f"/api/v1/tasks/{task_id}"
    [task] = task_queue.published
    assert str(task.task_id) == task_id
    assert task.text == "floral and sweet"
    assert task.origin == "api"
    pending = next(
        call for call in connection.execute.await_args_list if call.args[0] == INSERT_PENDING
    )
    assert str(pending.args[1]) == task_id
    assert rollback_error(connection) is None


def test_full_queue_sheds_the_request_and_rolls_back_the_pending_row(
    client: TestClient, task_queue: FakeTaskQueue, connection: AsyncMock
) -> None:
    task_queue.is_full = True
    task_queue.retry_after = 7

    response = client.post("/api/v1/tasks", json={"text": "floral"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "7"
    assert response.json() == {"detail": "queue_full"}
    assert rollback_error(connection) is QueueFullError
    assert task_queue.published == []


def test_unreachable_broker_returns_503(client: TestClient, task_queue: FakeTaskQueue) -> None:
    task_queue.is_available = False
    response = client.post("/api/v1/tasks", json={"text": "floral"})
    assert response.status_code == 503
    assert response.json() == {"detail": "queue_unavailable"}


def test_unavailable_database_publishes_nothing(
    client: TestClient, task_queue: FakeTaskQueue, pool: MagicMock
) -> None:
    pool.acquire.return_value.__aenter__.side_effect = OSError("private-connection-details")
    response = client.post("/api/v1/tasks", json={"text": "floral"})
    assert response.status_code == 503
    assert response.json() == {"detail": "database_unavailable"}
    assert task_queue.published == []


@pytest.mark.parametrize("text", ["", "   ", "x" * 5001])
def test_task_text_is_validated(client: TestClient, text: str) -> None:
    assert client.post("/api/v1/tasks", json={"text": text}).status_code == 422


def test_finished_task_returns_sorted_descriptors(client: TestClient, pool: MagicMock) -> None:
    task_id = uuid4()
    submitted = datetime(2026, 10, 22, 12, 0, tzinfo=UTC)
    pool.fetchrow = AsyncMock(
        return_value={
            "task_id": task_id,
            "status": "done",
            "descriptors": json.dumps({"floral": 0.6, "sweet": 0.9, "creamy": 0.6}),
            "model_version": "5",
            "submitted_at": submitted,
            "finished_at": submitted,
        }
    )

    response = client.get(f"/api/v1/tasks/{task_id}")

    assert response.status_code == 200
    assert response.json()["descriptors"] == [
        {"name": "sweet", "score": 0.9},
        {"name": "creamy", "score": 0.6},
        {"name": "floral", "score": 0.6},
    ]
    assert response.json()["model_version"] == "5"


def test_pending_task_has_no_descriptors(client: TestClient, pool: MagicMock) -> None:
    task_id = uuid4()
    pool.fetchrow = AsyncMock(
        return_value={
            "task_id": task_id,
            "status": "pending",
            "descriptors": None,
            "model_version": None,
            "submitted_at": datetime.now(UTC),
            "finished_at": None,
        }
    )
    body = client.get(f"/api/v1/tasks/{task_id}").json()
    assert body["status"] == "pending"
    assert body["descriptors"] is None


def test_unknown_task_returns_404(client: TestClient, pool: MagicMock) -> None:
    pool.fetchrow = AsyncMock(return_value=None)
    response = client.get(f"/api/v1/tasks/{uuid4()}")
    assert response.status_code == 404
    assert response.json() == {"detail": "task_not_found"}


def test_task_lookup_reports_database_outage(client: TestClient, pool: MagicMock) -> None:
    pool.fetchrow = AsyncMock(side_effect=TimeoutError)
    assert client.get(f"/api/v1/tasks/{uuid4()}").status_code == 503


def test_synchronous_process_endpoint_is_gone(client: TestClient) -> None:
    assert client.post("/api/v1/process", json={"text": "floral"}).status_code == 404


def test_health_reports_broker(client: TestClient, task_queue: FakeTaskQueue) -> None:
    healthy = client.get("/api/v1/health")
    task_queue.is_available = False
    broken = client.get("/api/v1/health")

    assert healthy.status_code == 200
    assert healthy.json()["components"]["rabbitmq"]["status"] == "ok"
    assert broken.status_code == 503
    assert broken.json()["components"]["rabbitmq"]["error"] == "unavailable"


def test_service_starts_without_database_schema_and_broker(
    settings: Settings,
    pool: MagicMock,
    task_queue: FakeTaskQueue,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool.acquire.return_value.__aenter__.side_effect = OSError
    task_queue.is_available = False
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert {"schema_init_failed", "broker_connect_failed", "application_started"} <= set(events)
    assert task_queue.stopped
