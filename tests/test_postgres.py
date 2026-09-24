import asyncio
from typing import cast

import asyncpg
import httpx2
import pytest
from pydantic import SecretStr

from src.web.main import create_app
from src.web.settings import Settings

pytestmark = pytest.mark.integration


def test_real_database_version_and_reconnection() -> None:
    async def scenario() -> None:
        app = create_app(Settings())
        async with app.router.lifespan_context(app):
            pool = cast(asyncpg.Pool, app.state.db_pool)
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/v1/health")
                assert response.status_code == 200, response.text
                async with pool.acquire() as connection:
                    actual_version = await connection.fetchval(
                        "SELECT current_setting('server_version')"
                    )
                    connection.terminate()
                assert response.json()["components"]["postgres"]["version"] == actual_version
                recovered = await client.get("/api/v1/health")
                assert recovered.status_code == 200, recovered.text
                assert recovered.json()["components"]["postgres"]["version"] == actual_version

    asyncio.run(scenario())


def test_real_database_rejects_wrong_password() -> None:
    async def scenario() -> None:
        password = "intentionally-invalid-integration-password"
        settings = Settings().model_copy(update={"db_password": SecretStr(password)})
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/v1/health")
                assert response.status_code == 503
                assert response.json()["components"]["postgres"]["error"] == "unavailable"
                assert password not in response.text
                assert (await client.get("/healthz")).status_code == 200

    asyncio.run(scenario())


def test_real_pool_exhaustion_times_out_and_recovers() -> None:
    async def scenario() -> None:
        settings = Settings().model_copy(update={"db_pool_size": 1, "db_timeout_seconds": 0.2})
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            pool = cast(asyncpg.Pool, app.state.db_pool)
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                async with pool.acquire(timeout=5):
                    assert (await client.get("/healthz")).status_code == 200
                    response = await client.get("/api/v1/health")
                    assert response.status_code == 503
                    assert response.json()["components"]["postgres"]["error"] == "timeout"
                recovered = await client.get("/api/v1/health")
                assert recovered.status_code == 200, recovered.text

    asyncio.run(scenario())
