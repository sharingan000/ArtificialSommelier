import asyncio
import json
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import httpx2
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.web.main import create_app
from src.web.settings import Settings


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        version="1.2.3-test",
        db_password=SecretStr("test-password"),
        db_timeout_seconds=0.5,
    )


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


@pytest.fixture
def connection(pool: MagicMock) -> AsyncMock:
    return pool.acquire.return_value.__aenter__.return_value


@pytest.fixture
def client(settings: Settings, connection: AsyncMock) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


def test_health_reports_database_version(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert body["status"] == "ok"
    postgres = body["components"]["postgres"]
    assert postgres["version"] == "17.11"
    assert postgres["response_time_ms"] >= 0
    assert postgres["error"] is None


def test_version_matches_openapi(client: TestClient) -> None:
    response = client.get("/api/v1/version")
    assert response.status_code == 200
    assert response.json() == {"version": "1.2.3-test"}
    schema = client.get("/openapi.json").json()
    assert schema["info"]["version"] == response.json()["version"]
    assert "503" in schema["paths"]["/api/v1/health"]["get"]["responses"]


@pytest.mark.parametrize("exception", [OSError, asyncpg.InvalidPasswordError])
def test_database_failure_does_not_break_liveness(
    client: TestClient, connection: AsyncMock, exception: type[Exception]
) -> None:
    connection.fetchval.side_effect = exception("private-connection-details")
    response = client.get("/api/v1/health")
    assert response.status_code == 503
    assert response.json()["components"]["postgres"]["error"] == "unavailable"
    assert "private-connection-details" not in response.text
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/api/v1/version").status_code == 200
    connection.fetchval.side_effect = None
    assert client.get("/api/v1/health").status_code == 200


def test_slow_database_times_out(settings: Settings, connection: AsyncMock) -> None:
    async def slow_query(query: str) -> str:
        await asyncio.sleep(10)
        return "17.11"

    connection.fetchval.side_effect = slow_query
    settings.db_timeout_seconds = 0.02
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/health")
    assert response.status_code == 503
    assert response.json()["components"]["postgres"]["error"] == "timeout"


def test_database_wait_does_not_block_liveness(settings: Settings, connection: AsyncMock) -> None:
    async def scenario() -> None:
        query_started = asyncio.Event()
        release_query = asyncio.Event()

        async def waiting_query(query: str) -> str:
            query_started.set()
            await release_query.wait()
            return "17.11"

        connection.fetchval.side_effect = waiting_query
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                health_request = asyncio.create_task(client.get("/api/v1/health"))
                try:
                    await asyncio.wait_for(query_started.wait(), timeout=1)
                    response = await asyncio.wait_for(client.get("/healthz"), timeout=0.2)
                    assert response.status_code == 200
                    assert not health_request.done()
                finally:
                    release_query.set()
                    await health_request

    asyncio.run(scenario())


def test_factory_loads_environment(
    clean_app_environment: None, pool: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("APP_DB_PASSWORD", "test-password")
    monkeypatch.setenv("APP_VERSION", "2.3.4-build")
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/version").json() == {"version": "2.3.4-build"}


def test_connection_acquisition_timeout(client: TestClient, pool: MagicMock) -> None:
    pool.acquire.return_value.__aenter__.side_effect = TimeoutError
    response = client.get("/api/v1/health")
    assert response.status_code == 503
    assert response.json()["components"]["postgres"]["error"] == "timeout"
    assert client.get("/healthz").status_code == 200


def test_unexpected_errors_are_not_disguised_as_database_outages(
    client: TestClient, connection: AsyncMock
) -> None:
    connection.fetchval.side_effect = ValueError("programming error")
    with pytest.raises(ValueError, match="programming error"):
        client.get("/api/v1/health")


def test_pool_is_closed_on_shutdown(settings: Settings, pool: MagicMock) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
        pool.close.assert_not_awaited()
    pool.close.assert_awaited_once()
    pool.terminate.assert_not_called()


def test_stuck_pool_is_terminated_on_shutdown(settings: Settings, pool: MagicMock) -> None:
    async def stuck_close() -> None:
        await asyncio.sleep(10)

    settings.db_timeout_seconds = 0.02
    pool.close.side_effect = stuck_close
    with TestClient(create_app(settings)):
        pass
    pool.terminate.assert_called_once()


def test_json_logs_correlate_requests_without_sensitive_data(
    settings: Settings, pool: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.get(
            "/api/v1/health?token=private-query",
            headers={"Authorization": "Bearer private-header"},
        )
        missing = client.get("/private-path")
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]
    health = next(record for record in records if record["event"] == "postgres_health")
    requests = [record for record in records if record["event"] == "http_request"]
    assert health["request_id"] == requests[0]["request_id"] == response.headers["x-request-id"]
    assert requests[0]["status_code"] == 200
    assert requests[0]["duration_ms"] >= 0
    assert requests[1]["route"] == "unmatched"
    assert requests[1]["request_id"] == missing.headers["x-request-id"]
    assert requests[0]["request_id"] != requests[1]["request_id"]
    assert records[0]["event"] == "application_started"
    assert records[-1]["event"] == "application_stopped"
    assert all(record["timestamp"] and record["level"] for record in records)
    for private_value in ("private-query", "private-header", "private-path", "test-password"):
        assert private_value not in output


@pytest.mark.parametrize("error_type, status_code", [(OSError, 503), (ValueError, 500)])
def test_error_logs_do_not_expose_exception_messages(
    settings: Settings,
    connection: AsyncMock,
    capsys: pytest.CaptureFixture[str],
    error_type: type[Exception],
    status_code: int,
) -> None:
    connection.fetchval.side_effect = error_type("private-error-details")
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        assert client.get("/api/v1/health").status_code == status_code
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]
    request = next(record for record in records if record["event"] == "http_request")
    assert request["level"] == "ERROR"
    assert request["status_code"] == status_code
    assert "private-error-details" not in output
