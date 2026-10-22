import asyncio
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

import asyncpg
import httpx2
import pytest
from pydantic import SecretStr

from src.pipeline.broker import QueueFullError, TaskMessage
from src.pipeline.storage import TaskStore, create_pool
from src.web.main import create_app
from src.web.settings import Settings

pytestmark = pytest.mark.integration


def make_task() -> TaskMessage:
    return TaskMessage(task_id=uuid4(), origin="it", text="floral", submitted_at=datetime.now(UTC))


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


def test_task_store_rolls_back_refusals_and_ignores_redelivery() -> None:
    async def refuse() -> None:
        raise QueueFullError

    async def scenario() -> None:
        settings = Settings()
        pool = await create_pool(settings)
        store = TaskStore(pool, settings.db_timeout_seconds)
        await asyncio.gather(store.ensure_schema(), store.ensure_schema())
        refused, accepted = make_task(), make_task()
        release_publish = asyncio.Event()
        try:
            with pytest.raises(QueueFullError):
                await store.submit(refused, refuse)
            assert await store.find(refused.task_id) is None

            submission = asyncio.create_task(store.submit(accepted, release_publish.wait))
            await asyncio.sleep(0.2)
            early_result = asyncio.create_task(store.save_result(accepted, {"floral": 1.0}, "5"))
            await asyncio.sleep(0.2)
            assert not early_result.done()
            release_publish.set()
            await submission
            assert await early_result is True
            assert await store.save_result(accepted, {"sweet": 1.0}, "6") is False
            record = await store.find(accepted.task_id)
            assert record is not None
            assert (record.status, record.descriptors, record.model_version) == (
                "done",
                {"floral": 1.0},
                "5",
            )
        finally:
            await pool.execute(
                "DELETE FROM descriptor_tasks WHERE task_id = ANY($1::uuid[])",
                [refused.task_id, accepted.task_id],
            )
            await pool.close()

    asyncio.run(scenario())
