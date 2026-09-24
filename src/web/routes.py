import logging
from typing import Literal, cast

import asyncpg
from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from src.web.health import ComponentHealth, check_postgres
from src.web.logging import log_event
from src.web.settings import Settings

router = APIRouter()


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"


class VersionResponse(BaseModel):
    version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    components: dict[str, ComponentHealth]


@router.get("/healthz", tags=["Operations"])
async def liveness(response: Response) -> LivenessResponse:
    response.headers["Cache-Control"] = "no-store"
    return LivenessResponse()


@router.get("/api/v1/version", tags=["Operations"])
async def version(request: Request, response: Response) -> VersionResponse:
    response.headers["Cache-Control"] = "no-store"
    settings = cast(Settings, request.app.state.settings)
    return VersionResponse(version=settings.version)


@router.get(
    "/api/v1/health",
    tags=["Operations"],
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
async def health(request: Request, response: Response) -> HealthResponse:
    settings = cast(Settings, request.app.state.settings)
    pool = cast(asyncpg.Pool, request.app.state.db_pool)
    postgres = await check_postgres(pool, settings.db_timeout_seconds)
    log_event(
        "postgres_health",
        level=logging.WARNING if postgres.error else logging.INFO,
        request_id=request.state.request_id,
        **postgres.model_dump(),
    )
    response.headers["Cache-Control"] = "no-store"
    if postgres.status == "error":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status=postgres.status, components={"postgres": postgres})
