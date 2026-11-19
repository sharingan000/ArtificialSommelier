import json
import logging
import os
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from opentelemetry import propagate, trace
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.telemetry import telemetry

logger: logging.Logger = logging.getLogger("sommelier")
task_context: ContextVar[str | None] = ContextVar("task_id", default=None)
HEALTH_ROUTES: frozenset[str] = frozenset({"/healthz", "/api/v1/health", "/health"})


@contextmanager
def bind_task(task_id: str) -> Iterator[None]:
    token = task_context.set(task_id)
    try:
        yield
    finally:
        task_context.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "service": telemetry.service,
            "logger": record.name,
        }
        if record.name == logger.name:
            fields["event"] = record.getMessage()
            fields.update(getattr(record, "event_fields", {}))
        else:
            fields["event"] = "library_event"
            fields["location"] = f"{record.module}.{record.funcName}:{record.lineno}"
            if isinstance(record.msg, str) and record.args:
                fields["message_template"] = record.msg
        task_id = task_context.get()
        if task_id:
            fields["task_id"] = task_id
        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            fields.update(
                trace_id=f"{span_context.trace_id:032x}", span_id=f"{span_context.span_id:016x}"
            )
        if record.exc_info and record.exc_info[0]:
            fields["error_type"] = record.exc_info[0].__name__
            fields["stacktrace"] = [
                f"{frame.filename}:{frame.lineno} in {frame.name}"
                for frame in traceback.extract_tb(record.exc_info[2])
            ]
        return json.dumps(fields, ensure_ascii=False, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    for name in ("sommelier", "uvicorn", "uvicorn.error", "uvicorn.access", "faststream"):
        library_logger = logging.getLogger(name)
        library_logger.handlers.clear()
        library_logger.propagate = True
        library_logger.setLevel(logging.NOTSET)


def log_event(
    event: str, *, level: int = logging.INFO, exc_info: bool = False, **fields: object
) -> None:
    logger.log(level, event, extra={"event_fields": fields}, exc_info=exc_info)


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        with telemetry.tracer.start_as_current_span(
            scope["method"], context=propagate.extract(headers), kind=trace.SpanKind.SERVER
        ) as span:
            await self.handle_request(scope, receive, send, span)

    async def handle_request(
        self, scope: Scope, receive: Receive, send: Send, span: trace.Span
    ) -> None:
        started = perf_counter()
        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        status_code = 500
        error_type: str | None = None

        async def send_response(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message.setdefault("headers", []).append(
                    (b"x-request-id", request_id.encode("ascii"))
                )
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        except Exception as error:
            error_type = type(error).__name__
            raise
        finally:
            duration = perf_counter() - started
            route: str = getattr(scope.get("route"), "path", "unmatched")
            level = logging.DEBUG if route in HEALTH_ROUTES else logging.INFO
            if status_code >= 500:
                span.set_status(trace.StatusCode.ERROR)
                level = logging.ERROR
            span.update_name(f"{scope['method']} {route}")
            span.set_attribute("http.route", route)
            span.set_attribute("http.request.method", scope["method"])
            span.set_attribute("http.response.status_code", status_code)
            telemetry.metrics.api_requests.add(1, {"route": route, "status_code": str(status_code)})
            telemetry.metrics.api_duration.record(duration, {"route": route})
            log_event(
                "http_request",
                level=level,
                request_id=request_id,
                method=scope["method"],
                route=route,
                status_code=status_code,
                duration_ms=round(duration * 1000, 3),
                error_type=error_type,
                **({"task_id": state["task_id"]} if "task_id" in state else {}),
            )
