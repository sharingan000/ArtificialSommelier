import asyncio
import json
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from pydantic import SecretStr

from src.agents.observability import ObservabilityClient
from src.agents.operator import (
    CheckArguments,
    LogsArguments,
    MetricsArguments,
    NoArguments,
    OperatorTools,
    SubmitTaskArguments,
    TaskArguments,
    TraceArguments,
    build_operator,
    operator_prompt,
)
from src.agents.tools import ToolError, ToolResult
from src.pipeline.broker import QueueFullError, TaskMessage
from src.web.settings import Settings
from tests.agent_fakes import ScriptedModel

TRACE_ID: str = "0af7651916cd43dd8448eb211c80319c"


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("test-only"),
        rabbitmq_url=SecretStr("amqp://ops:secret@rabbitmq:5672/"),
        grafana_password=SecretStr("grafana-secret"),
    )


def tempo_trace() -> dict[str, Any]:
    def span(name: str, start: int, end: int, attributes: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(end),
            "status": {"code": "STATUS_CODE_ERROR" if name == "db.save_result" else "UNSET"},
            "attributes": [
                {"key": key, "value": {"stringValue": value}} for key, value in attributes.items()
            ],
            "events": [{"name": "exception"}],
        }

    return {
        "batches": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "app"}}]
                },
                "scopeSpans": [{"spans": [span("POST /api/v1/tasks", 1_000_000, 3_000_000, {})]}],
            },
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": "worker"}}]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            span(
                                "db.save_result",
                                5_000_000,
                                9_000_000,
                                {"task.id": "abc", "secret.attribute": "hidden"},
                            )
                        ]
                    }
                ],
            },
        ]
    }


def handler(request: httpx2.Request) -> httpx2.Response:
    path = request.url.path
    if path == "/api/v1/query":
        return httpx2.Response(
            200,
            json={
                "data": {
                    "resultType": "vector",
                    "result": [{"metric": {"status_code": "503"}, "value": [1, "4"]}],
                }
            },
        )
    if path == "/api/v1/query_range":
        values = [[1_700_000_000 + 30 * i, str(i)] for i in range(10)]
        return httpx2.Response(
            200,
            json={"data": {"resultType": "matrix", "result": [{"metric": {}, "values": values}]}},
        )
    if path == "/loki/api/v1/query_range":
        line = json.dumps(
            {
                "timestamp": "t",
                "level": "ERROR",
                "event": "task_failed",
                "task_id": "abc",
                "password": "never-shown",
                "stacktrace": ["a", "b", "c", "d"],
            }
        )
        return httpx2.Response(
            200,
            json={
                "data": {
                    "resultType": "streams",
                    "result": [{"values": [["2", line], ["1", "plain text line"]]}],
                }
            },
        )
    if path == f"/api/traces/{TRACE_ID}":
        return httpx2.Response(200, json=tempo_trace())
    if path.startswith("/api/queues/"):
        assert request.headers["authorization"].startswith("Basic ")
        return httpx2.Response(
            200,
            json={
                "messages_ready": 3,
                "messages_unacknowledged": 1,
                "consumers": 2,
                "arguments": {"x-max-length": 100},
                "message_stats": {"publish_details": {"rate": 1.23456}},
            },
        )
    if path == "/api/prometheus/grafana/api/v1/alerts":
        return httpx2.Response(
            200,
            json={
                "data": {
                    "alerts": [
                        {
                            "labels": {"alertname": "DLQ", "__internal": "x", "queue": "q.dlq"},
                            "state": "Firing",
                            "activeAt": "now",
                            "value": "1",
                        }
                    ]
                }
            },
        )
    return httpx2.Response(404)


@pytest.fixture
def observability(settings: Settings) -> ObservabilityClient:
    return ObservabilityClient(
        settings, httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )


class TaskStoreStub:
    def __init__(self) -> None:
        self.submitted: list[TaskMessage] = []

    async def find(self, task_id: Any) -> Any:
        return None

    async def submit(self, task: TaskMessage, publish: Any) -> None:
        await publish()
        self.submitted.append(task)


class QueueStub:
    def __init__(self, full: bool = False) -> None:
        self.full = full

    async def publish(self, task: TaskMessage) -> None:
        if self.full:
            raise QueueFullError


async def check(cases: int) -> ToolResult:
    return {"cases": [], "failed_cases": 0, "requested": cases}


def tools_for(
    settings: Settings, observability: ObservabilityClient, queue: QueueStub | None = None
) -> tuple[OperatorTools, TaskStoreStub]:
    store = TaskStoreStub()
    tools = OperatorTools(settings, observability, store, queue or QueueStub(), check)  # type: ignore[arg-type]
    return tools, store


def test_instant_and_range_metrics(settings: Settings, observability: ObservabilityClient) -> None:
    tools, _ = tools_for(settings, observability)

    instant = asyncio.run(tools.metrics(MetricsArguments(promql="up")))
    window = asyncio.run(tools.metrics(MetricsArguments(promql="up", range_minutes=5)))

    assert instant["series"] == [{"labels": {"status_code": "503"}, "value": 4.0}]
    summary = window["series"][0]["window"]
    assert (summary["min"], summary["max"], summary["last"]) == (0.0, 9.0, 9.0)


def test_logs_keep_known_fields_only(
    settings: Settings, observability: ObservabilityClient
) -> None:
    tools, _ = tools_for(settings, observability)

    result = asyncio.run(tools.logs(LogsArguments(logql='{service_name="worker"}')))

    first = result["lines"][0]
    assert first["event"] == "task_failed"
    assert "password" not in first
    assert first["stacktrace_top"] == ["b", "c", "d"]
    assert result["lines"][1] == {"raw": "plain text line"}


def test_trace_is_flattened_with_offsets(
    settings: Settings, observability: ObservabilityClient
) -> None:
    tools, _ = tools_for(settings, observability)

    result = asyncio.run(tools.trace(TraceArguments(trace_id=TRACE_ID.upper())))

    assert [span["service"] for span in result["spans"]] == ["app", "worker"]
    assert result["spans"][1]["offset_ms"] == 4.0
    assert result["spans"][1]["duration_ms"] == 4.0
    assert result["spans"][1]["attributes"] == {"task.id": "abc"}
    assert result["total_ms"] == 8.0


def test_bad_trace_id_and_missing_trace(
    settings: Settings, observability: ObservabilityClient
) -> None:
    with pytest.raises(ToolError, match="hexadecimal"):
        asyncio.run(observability.trace("z" * 32))
    with pytest.raises(ToolError, match="404"):
        asyncio.run(observability.trace("1" * 32))


def test_queues_and_alerts(settings: Settings, observability: ObservabilityClient) -> None:
    tools, _ = tools_for(settings, observability)

    queues = asyncio.run(tools.queues(NoArguments()))
    alerts = asyncio.run(tools.alerts(NoArguments()))

    assert [queue["queue"] for queue in queues["queues"]] == [
        "descriptor-tasks",
        "descriptor-tasks.dlq",
    ]
    assert queues["queues"][0]["publish_rate_per_second"] == 1.235
    assert alerts["alerts"][0]["labels"] == {"alertname": "DLQ", "queue": "q.dlq"}


def test_unreachable_component_is_a_tool_error(settings: Settings) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    client = ObservabilityClient(
        settings, httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))
    )

    with pytest.raises(ToolError, match="Prometheus is unreachable"):
        asyncio.run(client.metrics("up", None, 30))


def test_oversized_answer_is_refused(settings: Settings) -> None:
    def huge(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"[" + b"1," * 1_500_000 + b"1]")

    client = ObservabilityClient(settings, httpx2.AsyncClient(transport=httpx2.MockTransport(huge)))

    with pytest.raises(ToolError, match="narrow the query"):
        asyncio.run(client.metrics("up", None, 30))


def test_long_windows_use_a_coarser_step(settings: Settings) -> None:
    seen: list[str] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.params["step"])
        return handler(request)

    client = ObservabilityClient(
        settings, httpx2.AsyncClient(transport=httpx2.MockTransport(record))
    )
    asyncio.run(client.metrics("up", 360, 5))

    assert seen == ["90"]


def test_unknown_task(settings: Settings, observability: ObservabilityClient) -> None:
    tools, _ = tools_for(settings, observability)

    with pytest.raises(ToolError, match="no task"):
        asyncio.run(tools.task(TaskArguments(task_id=uuid4())))


def test_test_task_is_submitted_or_refused(
    settings: Settings, observability: ObservabilityClient
) -> None:
    tools, store = tools_for(settings, observability)
    full, _ = tools_for(settings, observability, QueueStub(full=True))

    result = asyncio.run(tools.submit(SubmitTaskArguments(text="floral and sweet")))

    assert result["origin"] == "operator"
    assert store.submitted[0].text == "floral and sweet"
    with pytest.raises(ToolError, match="full"):
        asyncio.run(full.submit(SubmitTaskArguments(text="x")))


def test_check_reports_duration(settings: Settings, observability: ObservabilityClient) -> None:
    tools, _ = tools_for(settings, observability)

    result = asyncio.run(tools.check(CheckArguments(cases=2)))

    assert result["requested"] == 2
    assert "duration_s" in result


def test_actions_require_confirmation(
    settings: Settings, observability: ObservabilityClient
) -> None:
    tools, _ = tools_for(settings, observability)
    agent = build_operator(ScriptedModel([]), tools, settings)

    confirmed = {name for name, tool in agent.tools.items() if tool.requires_confirmation}

    assert confirmed == {"replay_dead_letters", "submit_test_task", "check_sommelier"}
    assert "x-max-length 100" in operator_prompt(settings)
    assert "{queue_limit}" not in operator_prompt(settings)
    assert "{route,status_code}" in operator_prompt(settings)
