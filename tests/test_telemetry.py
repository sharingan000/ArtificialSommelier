import json
import logging
import socket
from unittest.mock import MagicMock

import pytest
import requests
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.trace.v1.trace_pb2 import Status
from pydantic import SecretStr

from src.telemetry import exporter_enabled, telemetry
from src.web.logging import bind_task, configure_logging, log_event
from src.web.main import create_app
from src.web.settings import Settings
from tests.conftest import FakeTaskQueue


def task_request_counts(batch: ExportMetricsServiceRequest) -> dict[tuple[str, str], int]:
    instruments = batch.resource_metrics[0].scope_metrics[0].metrics
    counter = next(metric for metric in instruments if metric.name == "sommelier_api_requests")
    counts: dict[tuple[str, str], int] = {}
    for point in counter.sum.data_points:
        attrs = {entry.key: entry.value.string_value for entry in point.attributes}
        counts[(attrs["route"], attrs["status_code"])] = point.as_int
    return counts


def test_api_overload_exports_correlated_signals(
    pool: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    task_queue: FakeTaskQueue,
) -> None:
    payloads: dict[str, bytes] = {}

    def capture(
        session: requests.Session, method: str, url: str, data: bytes, **kwargs: object
    ) -> requests.Response:
        payloads[url] = data
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests.Session, "request", capture)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "60000")
    monkeypatch.setenv(
        "OTEL_RESOURCE_ATTRIBUTES",
        "service.instance.id=test-worker,service.version=1.2.3,deployment.environment.name=testing",
    )
    monkeypatch.setenv("OTEL_SERVICE_NAME", "test-api")
    settings = Settings(_env_file=None, db_password=SecretStr("private"))
    task_queue.is_full = True
    trace_id = "ab" * 16
    parent_id = "cd" * 8
    with TestClient(create_app(settings, task_queue)) as client:
        assert telemetry.metric_provider is not None
        telemetry.metric_provider.force_flush()
        idle_batch = ExportMetricsServiceRequest.FromString(
            payloads["http://collector:4318/v1/metrics"]
        )
        assert task_request_counts(idle_batch) == {
            ("/api/v1/tasks", "202"): 0,
            ("/api/v1/tasks", "503"): 0,
        }
        response = client.post(
            "/api/v1/tasks",
            json={"text": "secret input"},
            headers={"traceparent": f"00-{trace_id}-{parent_id}-01"},
        )
        assert response.status_code == 503

    trace_batch = ExportTraceServiceRequest.FromString(payloads["http://collector:4318/v1/traces"])
    attrs = {
        entry.key: entry.value.string_value
        for entry in trace_batch.resource_spans[0].resource.attributes
    }
    assert attrs["service.name"] == "test-api" and attrs["service.version"] == "1.2.3"
    assert (
        attrs["service.instance.id"] == "test-worker"
        and attrs["deployment.environment.name"] == "testing"
    )
    span = trace_batch.resource_spans[0].scope_spans[0].spans[0]
    assert (span.name, span.trace_id.hex(), span.parent_span_id.hex()) == (
        "POST /api/v1/tasks",
        trace_id,
        parent_id,
    )
    assert span.status.code == Status.STATUS_CODE_ERROR
    assert [event.name for event in span.events] == ["exception"]

    output = capsys.readouterr().out
    assert "secret input" not in output
    events = [json.loads(line) for line in output.splitlines()]
    correlated = [event for event in events if event["event"] in ("task_shed", "http_request")]
    assert len(correlated) == 2
    assert len({event["task_id"] for event in correlated}) == 1
    assert {event["trace_id"] for event in correlated} == {trace_id}
    assert {event["span_id"] for event in correlated} == {span.span_id.hex()}

    metric_batch = ExportMetricsServiceRequest.FromString(
        payloads["http://collector:4318/v1/metrics"]
    )
    instruments = {
        metric.name: metric for metric in metric_batch.resource_metrics[0].scope_metrics[0].metrics
    }
    assert task_request_counts(metric_batch) == {
        ("/api/v1/tasks", "202"): 0,
        ("/api/v1/tasks", "503"): 1,
    }
    assert instruments["sommelier_api_duration_seconds"].histogram.data_points[0].count == 1
    assert (
        instruments["sommelier_queue_limit"].gauge.data_points[0].as_int
        == settings.queue_max_length
    )
    assert instruments["sommelier_process_memory_bytes"].gauge.data_points[0].as_int > 0


def test_compose_discovery_disables_only_missing_collectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def resolve(host: str, port: int | None) -> list[object]:
        if host == "missing":
            raise socket.gaierror()
        return []

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setenv("OTEL_DISCOVER_COLLECTOR", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://missing/v1/traces")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://metrics-collector/v1/metrics")
    assert exporter_enabled("METRICS")
    assert not exporter_enabled("TRACES")
    monkeypatch.setenv("OTEL_METRICS_EXPORTER", "none")
    assert not exporter_enabled("METRICS")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    assert not exporter_enabled("TRACES")


def test_nested_task_context_and_safe_stacktrace(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with bind_task("outer"):
        with bind_task("inner"):
            try:
                raise ValueError("secret connection string")
            except ValueError:
                log_event("task_failed", exc_info=True)
        logging.getLogger("example.driver").warning(
            "failed to reach %s", "secret connection string"
        )
    log_event("batch_finished")
    output = capsys.readouterr().out
    assert "secret connection string" not in output
    failure, library, batch = [json.loads(line) for line in output.splitlines()]
    assert failure["task_id"] == "inner" and failure["error_type"] == "ValueError"
    assert "test_nested_task_context" in failure["stacktrace"][-1]
    assert library["task_id"] == "outer" and library["logger"] == "example.driver"
    assert "task_id" not in batch
