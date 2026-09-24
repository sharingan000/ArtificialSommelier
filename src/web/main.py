import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from src.web.logging import RequestLoggingMiddleware, configure_logging, log_event
from src.web.routes import router
from src.web.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API with a lazy connection pool managed by its lifespan.

    Args:
        settings: Settings | None - explicit configuration or settings loaded from the environment

    Return:
        FastAPI: application that starts without requiring the database to be available
    """
    configuration = settings if settings is not None else Settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = await asyncpg.create_pool(
            host=configuration.db_host,
            port=configuration.db_port,
            database=configuration.db_name,
            user=configuration.db_user,
            password=configuration.db_password.get_secret_value(),
            min_size=0,
            max_size=configuration.db_pool_size,
            timeout=configuration.db_timeout_seconds,
            command_timeout=configuration.db_timeout_seconds,
        )
        app.state.db_pool = pool
        log_event("application_started", version=configuration.version)
        try:
            yield
        finally:
            try:
                async with asyncio.timeout(configuration.db_timeout_seconds):
                    await pool.close()
            except TimeoutError:
                pool.terminate()
                log_event("database_pool_terminated", level=logging.WARNING)
            log_event("application_stopped", version=configuration.version)

    app = FastAPI(title="Artificial Sommelier", version=configuration.version, lifespan=lifespan)
    app.state.settings = configuration
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(router)
    return app
