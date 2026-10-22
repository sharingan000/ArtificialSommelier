"""PostgreSQL storage of descriptor tasks and their results.

The primary key on task_id makes processing idempotent: once a result is stored,
a redelivered message changes nothing. The API inserts its pending row in the
transaction that waits for the broker's confirmation, so a refused publish rolls
the row back and leaves no pending task behind.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal
from uuid import UUID

import asyncpg
from pydantic import BaseModel

from src.pipeline.broker import TaskMessage
from src.web.logging import log_event
from src.web.settings import Settings

SCHEMA_LOCK_KEY: int = 4_242_001

SCHEMA: str = """
CREATE TABLE IF NOT EXISTS descriptor_tasks (
    task_id uuid PRIMARY KEY,
    origin text NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'done')),
    descriptors jsonb,
    model_version text,
    submitted_at timestamptz NOT NULL,
    finished_at timestamptz
)
"""

INSERT_PENDING: str = """
INSERT INTO descriptor_tasks (task_id, origin, status, submitted_at)
VALUES ($1, $2, 'pending', $3)
"""

STORE_RESULT: str = """
INSERT INTO descriptor_tasks
    (task_id, origin, status, descriptors, model_version, submitted_at, finished_at)
VALUES ($1, $2, 'done', $3::jsonb, $4, $5, now())
ON CONFLICT (task_id) DO UPDATE
SET status = 'done',
    descriptors = EXCLUDED.descriptors,
    model_version = EXCLUDED.model_version,
    finished_at = EXCLUDED.finished_at
WHERE descriptor_tasks.status = 'pending'
RETURNING task_id
"""

SELECT_TASK: str = """
SELECT task_id, status, descriptors, model_version, submitted_at, finished_at
FROM descriptor_tasks
WHERE task_id = $1
"""


class TaskRecord(BaseModel):
    task_id: UUID
    status: Literal["pending", "done"]
    descriptors: dict[str, float] | None
    model_version: str | None
    submitted_at: datetime
    finished_at: datetime | None


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
        user=settings.db_user,
        password=settings.db_password.get_secret_value(),
        min_size=0,
        max_size=settings.db_pool_size,
        timeout=settings.db_timeout_seconds,
        command_timeout=settings.db_timeout_seconds,
    )


async def close_pool(pool: asyncpg.Pool, timeout_seconds: float) -> None:
    try:
        async with asyncio.timeout(timeout_seconds):
            await pool.close()
    except TimeoutError:
        pool.terminate()
        log_event("database_pool_terminated", level=logging.WARNING)


class TaskStore:
    """Task rows keyed by task_id, shared by the API and the worker."""

    def __init__(self, pool: asyncpg.Pool, timeout_seconds: float) -> None:
        self.pool = pool
        self.timeout_seconds = timeout_seconds

    async def ensure_schema(self) -> None:
        async with (
            self.pool.acquire(timeout=self.timeout_seconds) as connection,
            connection.transaction(),
        ):
            await connection.execute("SELECT pg_advisory_xact_lock($1)", SCHEMA_LOCK_KEY)
            await connection.execute(SCHEMA)

    async def submit(self, task: TaskMessage, publish: Callable[[], Awaitable[None]]) -> None:
        """Record a pending task only if the broker accepts its message.

        The worker's insert of the same key waits for this transaction, so a fast
        result cannot be overwritten by the pending row.

        Args:
            task: TaskMessage - task to record
            publish: Callable[[], Awaitable[None]] - publication that raises on refusal

        Return:
            None: the row is committed after the confirmation, rolled back otherwise
        """
        async with (
            self.pool.acquire(timeout=self.timeout_seconds) as connection,
            connection.transaction(),
        ):
            await connection.execute(INSERT_PENDING, task.task_id, task.origin, task.submitted_at)
            await publish()

    async def save_result(
        self, task: TaskMessage, descriptors: dict[str, float], model_version: str
    ) -> bool:
        stored = await self.pool.fetchval(
            STORE_RESULT,
            task.task_id,
            task.origin,
            json.dumps(descriptors),
            model_version,
            task.submitted_at,
            timeout=self.timeout_seconds,
        )
        return stored is not None

    async def find(self, task_id: UUID) -> TaskRecord | None:
        row = await self.pool.fetchrow(SELECT_TASK, task_id, timeout=self.timeout_seconds)
        if row is None:
            return None
        descriptors = row["descriptors"]
        return TaskRecord(
            **{**dict(row), "descriptors": None if descriptors is None else json.loads(descriptors)}
        )
