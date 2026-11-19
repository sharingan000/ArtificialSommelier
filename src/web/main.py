import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from src.pipeline.broker import QueueUnavailableError, RabbitTaskQueue, TaskQueue
from src.pipeline.storage import TaskStore, close_pool, create_pool
from src.telemetry import telemetry
from src.web.logging import RequestLoggingMiddleware, configure_logging, log_event
from src.web.routes import DATABASE_ERRORS, router
from src.web.settings import Settings


async def start_dependencies(store: TaskStore, queue: TaskQueue) -> None:
    """Prepare the task table and the broker connection without requiring either.

    Args:
        store: TaskStore - task storage whose schema is created if missing
        queue: TaskQueue - broker connection; a failed start is retried on the next publish
    """
    try:
        await store.ensure_schema()
    except DATABASE_ERRORS as error:
        log_event("schema_init_failed", level=logging.WARNING, error_type=type(error).__name__)
    try:
        await queue.start()
    except QueueUnavailableError:
        log_event("broker_connect_failed", level=logging.WARNING)


def create_app(settings: Settings | None = None, task_queue: TaskQueue | None = None) -> FastAPI:
    """Build the API with lazy connections to PostgreSQL and RabbitMQ.

    Args:
        settings: Settings | None - explicit configuration or settings loaded from the environment
        task_queue: TaskQueue | None - publisher of tasks; RabbitMQ when omitted

    Return:
        FastAPI: application that starts without requiring the database or the broker
    """
    configuration = settings if settings is not None else Settings()
    queue = task_queue if task_queue is not None else RabbitTaskQueue(configuration)
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        telemetry.start("app", configuration.version, configuration.inference_delay_seconds)
        for status in ("202", "503"):
            telemetry.metrics.api_requests.add(0, {"route": "/api/v1/tasks", "status_code": status})
        telemetry.metrics.queue_limit.set(
            configuration.queue_max_length, {"queue": configuration.task_queue}
        )
        pool: asyncpg.Pool = await create_pool(configuration)
        store = TaskStore(pool, configuration.db_timeout_seconds)
        app.state.db_pool = pool
        app.state.task_store = store
        app.state.task_queue = queue
        await start_dependencies(store, queue)
        log_event("application_started", version=configuration.version)
        try:
            yield
        finally:
            await queue.stop()
            await close_pool(pool, configuration.db_timeout_seconds)
            log_event("application_stopped", version=configuration.version)
            telemetry.stop()

    app = FastAPI(title="Artificial Sommelier", version=configuration.version, lifespan=lifespan)
    app.state.settings = configuration
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(router)
    return app
