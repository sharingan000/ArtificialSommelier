"""Read-only clients of the observability stack and the broker, sized for an LLM.

Every answer is reduced before it reaches the model: a bounded number of series,
log lines and spans, each trimmed to the fields that explain what happened. A
stack component that is down produces a ToolError the agent can report instead
of failing the turn, because the pipeline must keep working without it.
"""

import json
import math
import re
from datetime import UTC, datetime
from time import time
from typing import Any
from urllib.parse import quote, urlsplit

import httpx2 as httpx

from src.agents.tools import ToolError
from src.web.settings import Settings

MAX_SERIES: int = 20
MAX_LOG_LINES: int = 50
MAX_SPANS: int = 60
MAX_RESPONSE_BYTES: int = 2_000_000
MAX_RANGE_POINTS: int = 240
FIELD_LIMIT: int = 300
LOG_FIELDS: tuple[str, ...] = (
    "timestamp",
    "level",
    "service",
    "event",
    "task_id",
    "trace_id",
    "attempt",
    "reason",
    "error_type",
    "status_code",
    "route",
    "duration_ms",
    "agent",
    "outcome",
    "model_version",
    "queue",
)
SPAN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "task.id",
        "messaging.message.delivery_count",
        "model.alias",
        "model.version",
        "http.route",
        "http.response.status_code",
        "sommelier.agent",
        "tool.name",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "llm.wait_seconds",
        "exception.type",
    }
)
TRACE_ID = re.compile(r"^[0-9a-f]{32}$")


def clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > FIELD_LIMIT:
        return value[:FIELD_LIMIT] + "..."
    return value


def number(value: str) -> float | str:
    try:
        parsed = float(value)
    except ValueError:
        return value
    return round(parsed, 4)


def summarise_series(values: list[list[Any]]) -> dict[str, Any]:
    points = [float(value) for _, value in values if value not in ("NaN", "+Inf", "-Inf")]
    if not points:
        return {"points": len(values)}
    first_time = datetime.fromtimestamp(float(values[0][0]), UTC).strftime("%H:%M:%S")
    last_time = datetime.fromtimestamp(float(values[-1][0]), UTC).strftime("%H:%M:%S")
    step = max(1, len(points) // 8)
    return {
        "from": first_time,
        "to": last_time,
        "min": round(min(points), 4),
        "max": round(max(points), 4),
        "mean": round(sum(points) / len(points), 4),
        "last": round(points[-1], 4),
        "sampled": [round(point, 4) for point in points[::step]][:10],
    }


def message_rate(stats: dict[str, Any], key: str) -> float | None:
    details = stats.get(f"{key}_details")
    return round(float(details["rate"]), 3) if details else None


def otlp_attributes(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for attribute in attributes:
        value = attribute.get("value", {})
        result[attribute.get("key", "")] = next(iter(value.values()), None) if value else None
    return result


class ObservabilityClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.client = client or httpx.AsyncClient(timeout=settings.observability_timeout_seconds)
        broker = urlsplit(settings.rabbitmq_url.get_secret_value())
        self.rabbit_auth = (broker.username or "guest", broker.password or "guest")
        password = settings.grafana_password
        self.grafana_auth = (
            (settings.grafana_user, password.get_secret_value()) if password is not None else None
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def get(
        self, component: str, url: str, auth: tuple[str, str] | None = None, **params: Any
    ) -> Any:
        """GET a JSON document, refusing bodies larger than MAX_RESPONSE_BYTES.

        The body is streamed and abandoned at the limit, so a query that matches far
        more series than the agent can use costs a bounded amount of memory.

        Args:
            component: str - name used in error messages
            url: str - endpoint
            auth: tuple[str, str] | None - basic credentials
            params: Any - query parameters

        Return:
            Any: the decoded JSON body; ToolError on network errors, HTTP errors or size
        """
        try:
            async with self.client.stream("GET", url, params=params or None, auth=auth) as response:
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise ToolError(
                            f"{component} returned more than {MAX_RESPONSE_BYTES // 1_000_000} MB; "
                            "narrow the query with label filters, aggregation or a shorter window"
                        )
        except httpx.HTTPError as error:
            raise ToolError(f"{component} is unreachable ({type(error).__name__})") from error
        if response.status_code == 404:
            raise ToolError(f"{component} returned 404 not found")
        if response.status_code >= 400:
            detail = body[:300].decode("utf-8", errors="replace")
            raise ToolError(f"{component} returned HTTP {response.status_code}: {detail}")
        return json.loads(body)

    async def metrics(self, promql: str, range_minutes: int | None, step_seconds: int) -> Any:
        """Evaluate PromQL now, or over a window summarised per series.

        Args:
            promql: str - query
            range_minutes: int | None - window length for a range query
            step_seconds: int - resolution of the range query

        Return:
            Any: series with labels and a value or a summary of the window
        """
        base = self.settings.prometheus_url
        if range_minutes is None:
            payload = await self.get("Prometheus", f"{base}/api/v1/query", query=promql)
        else:
            end = time()
            payload = await self.get(
                "Prometheus",
                f"{base}/api/v1/query_range",
                query=promql,
                start=end - range_minutes * 60,
                end=end,
                step=max(step_seconds, math.ceil(range_minutes * 60 / MAX_RANGE_POINTS)),
            )
        data = payload.get("data", {})
        result_type = data.get("resultType")
        results = data.get("result", [])
        if result_type == "scalar":
            return {"scalar": number(results[1])}
        series = []
        for item in results[:MAX_SERIES]:
            entry: dict[str, Any] = {"labels": item.get("metric", {})}
            if "value" in item:
                entry["value"] = number(item["value"][1])
            else:
                entry["window"] = summarise_series(item.get("values", []))
            series.append(entry)
        return {"result_type": result_type, "series": series, "total_series": len(results)}

    async def logs(self, logql: str, minutes: int, limit: int) -> Any:
        """Run a LogQL query and keep the fields that explain each event.

        Args:
            logql: str - log stream or metric query
            minutes: int - how far back to look
            limit: int - maximum number of lines

        Return:
            Any: newest lines first, or series for a metric query
        """
        end = time()
        payload = await self.get(
            "Loki",
            f"{self.settings.loki_url}/loki/api/v1/query_range",
            query=logql,
            start=int((end - minutes * 60) * 1e9),
            end=int(end * 1e9),
            limit=min(limit, MAX_LOG_LINES),
            direction="backward",
        )
        data = payload.get("data", {})
        if data.get("resultType") == "matrix":
            return {
                "series": [
                    {"labels": item.get("metric", {}), "window": summarise_series(item["values"])}
                    for item in data.get("result", [])[:MAX_SERIES]
                ]
            }
        lines: list[tuple[str, dict[str, Any]]] = []
        for stream in data.get("result", []):
            for timestamp, line in stream.get("values", []):
                lines.append((timestamp, self.log_fields(line)))
        lines.sort(key=lambda item: item[0], reverse=True)
        newest = [fields for _, fields in lines[:limit]]
        return {"lines": newest, "returned": len(newest)}

    @staticmethod
    def log_fields(line: str) -> dict[str, Any]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return {"raw": clip(line)}
        if not isinstance(record, dict):
            return {"raw": clip(line)}
        fields = {key: clip(record[key]) for key in LOG_FIELDS if key in record}
        if "stacktrace" in record and isinstance(record["stacktrace"], list):
            fields["stacktrace_top"] = [clip(frame) for frame in record["stacktrace"][-3:]]
        return fields

    async def trace(self, trace_id: str) -> Any:
        """Fetch a trace from Tempo as a flat, time-ordered list of spans.

        Args:
            trace_id: str - 32 hexadecimal characters

        Return:
            Any: spans with service, name, offset, duration, status and key attributes
        """
        if not TRACE_ID.match(trace_id):
            raise ToolError("trace_id must be 32 lowercase hexadecimal characters")
        payload = await self.get("Tempo", f"{self.settings.tempo_url}/api/traces/{trace_id}")
        spans: list[dict[str, Any]] = []
        for batch in payload.get("batches") or payload.get("resourceSpans") or []:
            service = otlp_attributes(batch.get("resource", {}).get("attributes", [])).get(
                "service.name"
            )
            for scope in batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []:
                for span in scope.get("spans", []):
                    attributes = otlp_attributes(span.get("attributes", []))
                    events = [event.get("name") for event in span.get("events", [])]
                    spans.append(
                        {
                            "service": service,
                            "name": span.get("name"),
                            "start_ns": int(span.get("startTimeUnixNano", 0)),
                            "duration_ms": round(
                                (
                                    int(span.get("endTimeUnixNano", 0))
                                    - int(span.get("startTimeUnixNano", 0))
                                )
                                / 1e6,
                                3,
                            ),
                            "status": span.get("status", {}).get("code", "STATUS_CODE_UNSET"),
                            "attributes": {
                                key: clip(value)
                                for key, value in attributes.items()
                                if key in SPAN_ATTRIBUTES
                            },
                            "events": events[:5],
                        }
                    )
        if not spans:
            raise ToolError("trace not found in Tempo; it may be outside the retention window")
        spans.sort(key=lambda span: span["start_ns"])
        origin = spans[0]["start_ns"]
        for span in spans:
            span["offset_ms"] = round((span.pop("start_ns") - origin) / 1e6, 3)
        total = max(span["offset_ms"] + span["duration_ms"] for span in spans)
        return {"spans": spans[:MAX_SPANS], "span_count": len(spans), "total_ms": total}

    async def queue(self, name: str) -> dict[str, Any]:
        url = f"{self.settings.rabbitmq_management_url}/api/queues/{quote('/', safe='')}/{name}"
        state = await self.get("RabbitMQ management", url, auth=self.rabbit_auth)
        stats = state.get("message_stats", {})
        return {
            "queue": name,
            "ready": state.get("messages_ready"),
            "unacknowledged": state.get("messages_unacknowledged"),
            "consumers": state.get("consumers"),
            "max_length": state.get("arguments", {}).get("x-max-length"),
            "publish_rate_per_second": message_rate(stats, "publish"),
            "ack_rate_per_second": message_rate(stats, "ack"),
        }

    async def alerts(self) -> Any:
        if self.grafana_auth is None:
            raise ToolError("Grafana credentials are not configured")
        payload = await self.get(
            "Grafana",
            f"{self.settings.grafana_url}/api/prometheus/grafana/api/v1/alerts",
            auth=self.grafana_auth,
        )
        alerts = payload.get("data", {}).get("alerts", [])
        return {
            "alerts": [
                {
                    "name": alert.get("labels", {}).get("alertname"),
                    "state": alert.get("state"),
                    "active_at": alert.get("activeAt"),
                    "value": clip(alert.get("value")),
                    "labels": {
                        key: value
                        for key, value in alert.get("labels", {}).items()
                        if not key.startswith("__")
                    },
                }
                for alert in alerts[:MAX_SERIES]
            ],
            "note": "state Normal means the rule is evaluated and not firing",
        }
