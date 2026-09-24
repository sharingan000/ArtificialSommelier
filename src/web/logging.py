import json
import logging
import sys
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger: logging.Logger = logging.getLogger("sommelier")


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    logger.log(
        level,
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": logging.getLevelName(level),
                "event": event,
                **fields,
            },
            ensure_ascii=False,
        ),
    )


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Log bounded request metadata without bodies, headers or query strings.

        Args:
            scope: Scope - ASGI connection metadata
            receive: Receive - incoming ASGI message callback
            send: Send - outgoing ASGI message callback

        Return:
            None: forwards the request and records its outcome
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = perf_counter()
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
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
            log_event(
                "http_request",
                level=logging.ERROR if error_type or status_code >= 500 else logging.INFO,
                request_id=request_id,
                method=scope["method"],
                route=getattr(scope.get("route"), "path", "unmatched"),
                status_code=status_code,
                duration_ms=round((perf_counter() - started) * 1000, 3),
                error_type=error_type,
            )
