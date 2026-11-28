import asyncio
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import httpx2
import pytest
from faststream.exceptions import RejectMessage
from faststream.rabbit import TestRabbitBroker
from pydantic import SecretStr

from src.pipeline import model as model_module
from src.pipeline.broker import TaskMessage
from src.pipeline.model import LoadedModel, ModelInfo, load_from_registry, load_until_ready
from src.pipeline.worker import TaskProcessor, Worker, create_worker
from src.web.logging import configure_logging
from src.web.settings import Settings

INFO = ModelInfo(name="tea-descriptor-extractor", alias="champion", version="2", run_id="run-2")


class FakePredictor:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def predict(self, model_input: list[str]) -> list[dict[str, float]]:
        self.calls.append(model_input)
        return [{"floral": 0.6, "sweet": 0.9} for _ in model_input]


class FakeStore:
    def __init__(self) -> None:
        self.results: dict[Any, dict[str, float]] = {}
        self.error: Exception | None = None
        self.attempts = 0

    async def save_result(
        self, task: TaskMessage, descriptors: dict[str, float], model_version: str
    ) -> bool:
        self.attempts += 1
        if self.error is not None:
            raise self.error
        if task.task_id in self.results:
            return False
        self.results[task.task_id] = descriptors
        return True


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("test-password"),
        mlflow_tracking_uri="http://mlflow.test",
        inference_delay_seconds=0.0,
        retry_delay_seconds=0.0,
        model_retry_seconds=0.01,
    )


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=2) as executor:
        yield executor


@pytest.fixture
def worker(settings: Settings, store: FakeStore, executor: ThreadPoolExecutor) -> Worker:
    worker = Worker(settings, MagicMock())
    model = LoadedModel(info=INFO, predictor=FakePredictor())
    worker.subscribe(TaskProcessor(model, store, executor, settings.inference_delay_seconds))  # type: ignore[arg-type]
    return worker


def make_task(text: str = "floral and sweet") -> TaskMessage:
    return TaskMessage(task_id=uuid4(), origin="test", text=text, submitted_at=datetime.now(UTC))


async def call_health(worker: Worker) -> dict[str, Any]:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await worker.health(scope, receive, send)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
        response = await client.get("/health")
    return dict(response.json())


def test_message_is_scored_and_stored(worker: Worker, store: FakeStore, settings: Settings) -> None:
    task = make_task()

    async def scenario() -> None:
        async with TestRabbitBroker(worker.broker) as broker:
            await broker.publish(task, queue=settings.task_queue)

    asyncio.run(scenario())
    assert store.results == {task.task_id: {"floral": 0.6, "sweet": 0.9}}
    assert worker.processor is not None and worker.processor.processed == 1


def test_redelivery_does_not_duplicate_the_result(
    worker: Worker, store: FakeStore, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    task = make_task()
    configure_logging()

    async def scenario() -> None:
        async with TestRabbitBroker(worker.broker) as broker:
            await broker.publish(task, queue=settings.task_queue)
            await broker.publish(task, queue=settings.task_queue)

    asyncio.run(scenario())
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    processed = [record for record in records if record["event"] == "task_processed"]
    assert len(store.results) == 1
    assert [record["duplicate"] for record in processed] == [False, True]


def test_invalid_payload_never_reaches_the_model(worker: Worker, settings: Settings) -> None:
    async def scenario() -> None:
        async with TestRabbitBroker(worker.broker) as broker:
            with pytest.raises(Exception, match="validation"):
                await broker.publish({"text": ""}, queue=settings.task_queue)

    asyncio.run(scenario())
    assert worker.processor is not None and worker.processor.processed == 0


def test_failure_returns_the_message_to_the_counted_retry_path(
    worker: Worker, store: FakeStore
) -> None:
    store.error = OSError("database down")
    with pytest.raises(RejectMessage) as rejection:
        asyncio.run(worker.handle(make_task()))
    assert rejection.value.extra_options == {"requeue": True}


def test_message_before_startup_is_requeued(settings: Settings) -> None:
    with pytest.raises(RejectMessage) as rejection:
        asyncio.run(Worker(settings, MagicMock()).handle(make_task()))
    assert rejection.value.extra_options == {"requeue": True}


def test_health_answers_while_inference_runs(
    settings: Settings, store: FakeStore, executor: ThreadPoolExecutor
) -> None:
    worker = Worker(settings, MagicMock())
    model = LoadedModel(info=INFO, predictor=FakePredictor())
    worker.processor = TaskProcessor(model, store, executor, inference_delay_seconds=0.5)  # type: ignore[arg-type]

    async def scenario() -> tuple[dict[str, Any], float]:
        processing = asyncio.create_task(worker.processor.process(make_task()))  # type: ignore[union-attr]
        await asyncio.sleep(0.05)
        started = time.perf_counter()
        health = await call_health(worker)
        elapsed = time.perf_counter() - started
        await processing
        return health, elapsed

    health, elapsed = asyncio.run(scenario())
    assert health["in_flight"] == 1
    assert health["model_version"] == "2"
    assert elapsed < 0.2


def test_health_before_startup(settings: Settings) -> None:
    health = asyncio.run(call_health(Worker(settings, MagicMock())))
    assert health["status"] == "starting"
    assert health["prefetch_count"] == settings.worker_concurrency


def test_prefetch_follows_concurrency_unless_overridden(settings: Settings) -> None:
    assert settings.prefetch_count == settings.worker_concurrency == 4
    settings.worker_prefetch = 0
    assert settings.prefetch_count == 0


def test_lifespan_loads_model_once_and_prepares_storage(
    settings: Settings, pool: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = MagicMock(
        side_effect=[ConnectionError("registry down"), LoadedModel(INFO, FakePredictor())]
    )
    worker = Worker(settings, loader)
    configure_logging()

    async def scenario() -> None:
        async with TestRabbitBroker(worker.broker), worker.lifespan():
            health_before_model = await call_health(worker)
            await worker.start_consuming()
            assert worker.processor is not None
            assert worker.processor.model.info == INFO
        assert health_before_model["status"] == "starting"

    asyncio.run(scenario())
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert loader.call_count == 2
    assert events.count("model_load_failed") == 1
    assert {"worker_started", "worker_stopped"} <= set(events)
    pool.close.assert_awaited_once()


def test_consuming_requires_open_resources(settings: Settings) -> None:
    with pytest.raises(RuntimeError, match="resources"):
        asyncio.run(Worker(settings, MagicMock()).start_consuming())


def test_worker_requires_tracking_uri(settings: Settings) -> None:
    settings.mlflow_tracking_uri = None
    with pytest.raises(ValueError, match="APP_MLFLOW_TRACKING_URI"):
        create_worker(settings)


def test_worker_factory_exposes_health_route(settings: Settings) -> None:
    application = create_worker(settings, MagicMock())
    assert [path for path, _ in application.routes] == ["/health"]


def test_slow_model_load_is_retried(settings: Settings) -> None:
    settings.model_load_timeout_seconds = 0.05
    loaded = LoadedModel(info=INFO, predictor=FakePredictor())
    attempts: list[float] = []

    def slow_then_ready(_: Settings) -> LoadedModel:
        attempts.append(time.perf_counter())
        if len(attempts) == 1:
            time.sleep(0.2)
        return loaded

    assert asyncio.run(load_until_ready(settings, slow_then_ready)) is loaded
    assert len(attempts) == 2


def test_registry_loader_resolves_alias_before_loading(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MagicMock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(version=7, run_id="run-7")
    monkeypatch.setattr(model_module, "MlflowClient", MagicMock(return_value=client))
    load = MagicMock(return_value=FakePredictor())
    monkeypatch.setattr(model_module, "pyfunc", SimpleNamespace(load_model=load))
    monkeypatch.setattr(model_module.mlflow, "set_tracking_uri", MagicMock())

    loaded = load_from_registry(settings)

    client.get_model_version_by_alias.assert_called_once_with(
        "tea-descriptor-extractor", "champion"
    )
    load.assert_called_once_with("models:/tea-descriptor-extractor/7")
    assert loaded.info == ModelInfo(
        name="tea-descriptor-extractor", alias="champion", version="7", run_id="run-7"
    )


def test_registry_loader_requires_tracking_uri(settings: Settings) -> None:
    settings.mlflow_tracking_uri = None
    with pytest.raises(ValueError, match="APP_MLFLOW_TRACKING_URI"):
        load_from_registry(settings)
