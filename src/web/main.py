import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

import asyncpg
from fastapi import FastAPI

from src.agents.llm import ChatModel, GatewayChatModel
from src.agents.observability import ObservabilityClient
from src.agents.operator import OperatorTools
from src.agents.service import AgentService
from src.agents.store import AgentStore
from src.pipeline.broker import QueueUnavailableError, RabbitTaskQueue, TaskQueue
from src.pipeline.storage import TaskStore, close_pool, create_pool
from src.recommend.catalog import CatalogProvider, CatalogStore
from src.telemetry import telemetry
from src.web.agent_routes import router as agent_router
from src.web.logging import RequestLoggingMiddleware, configure_logging, log_event
from src.web.routes import DATABASE_ERRORS, router
from src.web.settings import Settings


class SchemaOwner(Protocol):
    async def ensure_schema(self) -> None: ...


async def start_dependencies(stores: list[SchemaOwner], queue: TaskQueue) -> None:
    """Prepare the tables and the broker connection without requiring either.

    Args:
        stores: list[SchemaOwner] - storages whose schemas are created in order if missing
        queue: TaskQueue - broker connection; a failed start is retried on the next publish
    """
    for store in stores:
        try:
            await store.ensure_schema()
        except DATABASE_ERRORS as error:
            log_event(
                "schema_init_failed",
                level=logging.WARNING,
                store=type(store).__name__,
                error_type=type(error).__name__,
            )
    try:
        await queue.start()
    except QueueUnavailableError:
        log_event("broker_connect_failed", level=logging.WARNING)


def create_app(
    settings: Settings | None = None,
    task_queue: TaskQueue | None = None,
    chat_model: ChatModel | None = None,
    observability: ObservabilityClient | None = None,
) -> FastAPI:
    """Build the API with lazy connections to PostgreSQL, RabbitMQ and the LLM gateway.

    Args:
        settings: Settings | None - explicit configuration or settings loaded from the environment
        task_queue: TaskQueue | None - publisher of tasks; RabbitMQ when omitted
        chat_model: ChatModel | None - LLM used by the agents; the course gateway when omitted
        observability: ObservabilityClient | None - telemetry reader for the operator agent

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
        catalog_store = CatalogStore(pool, configuration.db_timeout_seconds)
        agent_store = AgentStore(pool, configuration.db_timeout_seconds)
        catalog = CatalogProvider(
            catalog_store, configuration.model_name, configuration.catalog_profile_version
        )
        telemetry_reader = observability or ObservabilityClient(configuration)
        service = AgentService(
            configuration,
            chat_model or GatewayChatModel(configuration),
            agent_store,
            catalog,
            None,
        )
        if configuration.operator_token is not None:
            service.operator_tools = OperatorTools(
                configuration, telemetry_reader, store, queue, service.check_sommelier
            )
        app.state.db_pool = pool
        app.state.task_store = store
        app.state.task_queue = queue
        app.state.catalog = catalog
        app.state.agent_service = service
        await start_dependencies([store, catalog_store, agent_store], queue)
        log_event(
            "application_started",
            version=configuration.version,
            llm_configured=configuration.llm_configured,
            operator_enabled=configuration.operator_token is not None,
        )
        try:
            yield
        finally:
            await telemetry_reader.close()
            await queue.stop()
            await close_pool(pool, configuration.db_timeout_seconds)
            log_event("application_stopped", version=configuration.version)
            telemetry.stop()

    app = FastAPI(title="Artificial Sommelier", version=configuration.version, lifespan=lifespan)
    app.state.settings = configuration
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(router)
    app.include_router(agent_router)
    return app
