import logging
from time import perf_counter
from typing import Annotated, Literal, cast

import asyncpg
from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, StringConstraints

from src.web.health import ComponentHealth, check_postgres
from src.web.logging import log_event
from src.web.model import LoadedModel, ModelInfo, check_model, predict
from src.web.settings import Settings

router = APIRouter()


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"


class VersionResponse(BaseModel):
    version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    components: dict[str, ComponentHealth]


class ProcessRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class Descriptor(BaseModel):
    name: str
    score: float


class ProcessResponse(BaseModel):
    descriptors: list[Descriptor]
    model: ModelInfo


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
    components = {"postgres": await check_postgres(pool, settings.db_timeout_seconds)}
    if settings.mlflow_tracking_uri is not None:
        components["model"] = await check_model(
            request.app.state.model, settings.inference_timeout_seconds
        )
    for name, component in components.items():
        log_event(
            f"{name}_health",
            level=logging.WARNING if component.error else logging.INFO,
            request_id=request.state.request_id,
            **component.model_dump(),
        )
    response.headers["Cache-Control"] = "no-store"
    failed = any(component.status == "error" for component in components.values())
    if failed:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="error" if failed else "ok", components=components)


@router.post(
    "/api/v1/process",
    tags=["Inference"],
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Model is not loaded"}},
)
async def process(payload: ProcessRequest, request: Request) -> ProcessResponse:
    settings = cast(Settings, request.app.state.settings)
    model = cast(LoadedModel | None, request.app.state.model)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="model_unavailable")
    started = perf_counter()
    try:
        scores = await predict(model, payload.text, settings.inference_timeout_seconds)
    except TimeoutError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "inference_timeout") from error
    descriptors = [
        Descriptor(name=name, score=score)
        for name, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]
    log_event(
        "model_inference",
        request_id=request.state.request_id,
        model_version=model.info.version,
        descriptors=len(descriptors),
        text_chars=len(payload.text),
        duration_ms=round((perf_counter() - started) * 1000, 3),
    )
    return ProcessResponse(descriptors=descriptors, model=model.info)
