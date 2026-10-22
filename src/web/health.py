import asyncio
from time import perf_counter
from typing import Literal

import asyncpg
from pydantic import BaseModel, Field

from src.pipeline.broker import TaskQueue


class ComponentHealth(BaseModel):
    status: Literal["ok", "error"]
    version: str | None = None
    response_time_ms: float = Field(ge=0)
    error: Literal["timeout", "unavailable"] | None = None


async def check_postgres(pool: asyncpg.Pool, timeout_seconds: float) -> ComponentHealth:
    """Probe PostgreSQL through the application's pool with a bounded wait.

    Args:
        pool: asyncpg.Pool - application connection pool
        timeout_seconds: float - deadline for acquiring a connection and executing the query

    Return:
        ComponentHealth: server version and elapsed time, or a public failure category
    """
    started = perf_counter()
    version: str | None = None
    error: Literal["timeout", "unavailable"] | None = None
    try:
        async with asyncio.timeout(timeout_seconds):
            async with pool.acquire(timeout=timeout_seconds) as connection:
                version = await connection.fetchval("SELECT current_setting('server_version')")
    except TimeoutError:
        error = "timeout"
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
        error = "unavailable"

    return ComponentHealth(
        status="ok" if error is None else "error",
        version=version if error is None else None,
        response_time_ms=round((perf_counter() - started) * 1000, 3),
        error=error,
    )


async def check_broker(queue: TaskQueue) -> ComponentHealth:
    started = perf_counter()
    is_reachable = await queue.ping()
    return ComponentHealth(
        status="ok" if is_reachable else "error",
        response_time_ms=round((perf_counter() - started) * 1000, 3),
        error=None if is_reachable else "unavailable",
    )
