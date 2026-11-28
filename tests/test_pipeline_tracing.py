import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from faststream.rabbit import TestRabbitBroker
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from src.pipeline.broker import RabbitTaskQueue, TaskMessage, task_queue
from src.pipeline.worker import Worker
from src.telemetry import telemetry
from src.web.logging import configure_logging
from src.web.settings import Settings
from tests.test_worker import executor, store, worker

__all__ = ["executor", "store", "worker"]


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(_env_file=None, db_password=SecretStr("test"), inference_delay_seconds=0.0)


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


def test_task_context_crosses_broker_and_executor(
    worker: Worker,
    settings: Settings,
    spans: InMemorySpanExporter,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    publisher = RabbitTaskQueue(settings)
    task = TaskMessage(
        task_id=uuid4(), origin="test", text="floral", submitted_at=datetime.now(UTC)
    )

    async def scenario() -> None:
        async with TestRabbitBroker(worker.broker) as broker:
            publisher.broker = broker
            publisher.queue = await broker.declare_queue(task_queue(settings))
            with telemetry.tracer.start_as_current_span("request"):
                await publisher.publish(task)

    asyncio.run(scenario())
    result: dict[str, ReadableSpan] = {span.name: span for span in spans.get_finished_spans()}
    for child, parent in (
        ("publish", "request"),
        ("process", "publish"),
        ("inference", "process"),
        ("db.save_result", "process"),
    ):
        upstream = result[child].parent
        expected = result[parent].context
        assert upstream is not None and expected is not None
        assert (upstream.trace_id, upstream.span_id) == (expected.trace_id, expected.span_id)
    events: list[dict[str, Any]] = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    processed = next(event for event in events if event["event"] == "task_processed")
    assert processed["task_id"] == str(task.task_id)
    assert processed["trace_id"] == format(result["request"].context.trace_id, "032x")
