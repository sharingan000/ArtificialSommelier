import logging
from datetime import UTC, datetime
from functools import partial
from typing import Literal, cast
from uuid import UUID, uuid4

import asyncpg
from fastapi import APIRouter, HTTPException, Request, Response, status
from opentelemetry import trace
from pydantic import BaseModel

from src.pipeline.broker import (
    QueueFullError,
    QueueUnavailableError,
    TaskMessage,
    TaskQueue,
    TaskText,
)
from src.pipeline.storage import TaskStore
from src.web.health import ComponentHealth, check_broker, check_postgres
from src.web.logging import bind_task, log_event
from src.web.settings import Settings

DATABASE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    asyncpg.PostgresError,
    asyncpg.InterfaceError,
)

router = APIRouter()


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"


class VersionResponse(BaseModel):
    version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    components: dict[str, ComponentHealth]


class TaskRequest(BaseModel):
    text: TaskText


class TaskAccepted(BaseModel):
    task_id: UUID
    status: Literal["pending"] = "pending"


class Descriptor(BaseModel):
    name: str
    score: float


class TaskResponse(BaseModel):
    task_id: UUID
    status: Literal["pending", "done"]
    descriptors: list[Descriptor] | None
    model_version: str | None
    submitted_at: datetime
    finished_at: datetime | None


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
    components = {
        "postgres": await check_postgres(pool, settings.db_timeout_seconds),
        "rabbitmq": await check_broker(cast(TaskQueue, request.app.state.task_queue)),
    }
    for name, component in components.items():
        log_event(
            f"{name}_health",
            level=logging.WARNING if component.error else logging.DEBUG,
            request_id=request.state.request_id,
            **component.model_dump(),
        )
    response.headers["Cache-Control"] = "no-store"
    failed = any(component.status == "error" for component in components.values())
    if failed:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="error" if failed else "ok", components=components)


@router.post(
    "/api/v1/tasks",
    tags=["Tasks"],
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Queue is full (with Retry-After), or the broker or database is down"
        }
    },
)
async def submit_task(payload: TaskRequest, request: Request, response: Response) -> TaskAccepted:
    """Queue a description for scoring, or shed it at once when the queue is full.

    Args:
        payload: TaskRequest - description text
        request: Request - access to the task store and the queue
        response: Response - receives the Location of the new task

    Return:
        TaskAccepted: identifier to poll at /api/v1/tasks/{task_id}
    """
    store = cast(TaskStore, request.app.state.task_store)
    queue = cast(TaskQueue, request.app.state.task_queue)
    task = TaskMessage(
        task_id=uuid4(), origin="api", text=payload.text, submitted_at=datetime.now(UTC)
    )
    request.state.task_id = str(task.task_id)
    trace.get_current_span().set_attribute("task.id", str(task.task_id))
    with bind_task(str(task.task_id)):
        try:
            await store.submit(task, partial(queue.publish, task))
        except QueueFullError as error:
            trace.get_current_span().record_exception(type(error)())
            retry_after = await queue.retry_after_seconds()
            log_event(
                "task_shed",
                level=logging.WARNING,
                request_id=request.state.request_id,
                retry_after_seconds=retry_after,
            )
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="queue_full",
                headers={"Retry-After": str(retry_after)},
            ) from error
        except QueueUnavailableError as error:
            trace.get_current_span().record_exception(type(error)())
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "queue_unavailable") from error
        except DATABASE_ERRORS as error:
            trace.get_current_span().record_exception(RuntimeError(type(error).__name__))
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "database_unavailable"
            ) from error
        response.headers["Location"] = f"/api/v1/tasks/{task.task_id}"
        log_event("task_submitted", request_id=request.state.request_id, task_id=str(task.task_id))
    return TaskAccepted(task_id=task.task_id)


@router.get(
    "/api/v1/tasks/{task_id}",
    tags=["Tasks"],
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Unknown task"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Database is unavailable"},
    },
)
async def get_task(task_id: UUID, request: Request) -> TaskResponse:
    request.state.task_id = str(task_id)
    store = cast(TaskStore, request.app.state.task_store)
    try:
        record = await store.find(task_id)
    except DATABASE_ERRORS as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database_unavailable") from error
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "task_not_found")
    descriptors = None
    if record.descriptors is not None:
        descriptors = [
            Descriptor(name=name, score=score)
            for name, score in sorted(
                record.descriptors.items(), key=lambda item: (-item[1], item[0])
            )
        ]
    return TaskResponse(**{**record.model_dump(), "descriptors": descriptors})
