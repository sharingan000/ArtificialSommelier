"""FastStream worker that turns queued descriptor tasks into stored results.

The worker is an ASGI application started by uvicorn. One process consumes the
task queue and answers GET /health. Inference runs in a thread pool of
`worker_concurrency` threads, and the channel prefetch equals that size, so the
broker hands the worker exactly as many messages as it can process at once and
the rest of the backlog stays in the bounded queue.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from datetime import UTC, datetime
from time import perf_counter

from faststream import AckPolicy
from faststream.asgi import AsgiFastStream, AsgiResponse
from faststream.exceptions import RejectMessage
from faststream.rabbit import Channel, RabbitBroker
from faststream.rabbit.annotations import RabbitMessage
from faststream.rabbit.subscriber import RabbitSubscriber
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import ValidationError
from starlette.types import Receive, Scope, Send

from src.pipeline.broker import TaskMessage, dead_letter_queue, task_queue
from src.pipeline.model import LoadedModel, ModelLoader, load_from_registry, load_until_ready
from src.pipeline.storage import TaskStore, close_pool, create_pool
from src.telemetry import telemetry
from src.web.logging import bind_task, configure_logging, log_event
from src.web.settings import Settings


class TaskProcessor:
    """Runs one task: inference in the bounded thread pool, then an idempotent result write."""

    def __init__(
        self,
        model: LoadedModel,
        store: TaskStore,
        executor: ThreadPoolExecutor,
        inference_delay_seconds: float,
    ) -> None:
        self.model = model
        self.store = store
        self.executor = executor
        self.inference_delay_seconds = inference_delay_seconds
        self.in_flight = 0
        self.processed = 0

    def infer(self, text: str) -> dict[str, float]:
        """Blocking inference with the configured extra cost; runs in a pool thread.

        Args:
            text: str - description to score

        Return:
            dict[str, float]: descriptor scores
        """
        attributes = {
            "model.alias": self.model.info.alias,
            "model.version": self.model.info.version,
        }
        with telemetry.tracer.start_as_current_span("inference", attributes=attributes):
            started = perf_counter()
            try:
                time.sleep(self.inference_delay_seconds)
                return self.model.predictor.predict([text])[0]
            finally:
                telemetry.metrics.inference_duration.record(perf_counter() - started)

    async def process(self, task: TaskMessage) -> bool:
        loop = asyncio.get_running_loop()
        self.in_flight += 1
        telemetry.metrics.worker_in_flight.add(1)
        try:
            descriptors = await loop.run_in_executor(
                self.executor, copy_context().run, self.infer, task.text
            )
            with telemetry.tracer.start_as_current_span("db.save_result"):
                stored = await self.store.save_result(task, descriptors, self.model.info.version)
        finally:
            self.in_flight -= 1
            telemetry.metrics.worker_in_flight.add(-1)
        self.processed += 1
        return stored


class Worker:
    """One subscriber on the task queue, created only once the model is loaded."""

    def __init__(self, settings: Settings, model_loader: ModelLoader) -> None:
        self.settings = settings
        self.model_loader = model_loader
        self.processor: TaskProcessor | None = None
        self.store: TaskStore | None = None
        self.executor: ThreadPoolExecutor | None = None
        self.broker = RabbitBroker(
            settings.rabbitmq_url.get_secret_value(),
            graceful_timeout=settings.graceful_timeout_seconds,
            log_level=logging.DEBUG,
        )

    def subscribe(self, processor: TaskProcessor) -> RabbitSubscriber:
        self.processor = processor
        subscriber = self.broker.subscriber(
            task_queue(self.settings),
            channel=Channel(prefetch_count=self.settings.prefetch_count),
            ack_policy=AckPolicy.REJECT_ON_ERROR,
        )
        subscriber(self.receive)
        return subscriber

    async def start_consuming(self) -> None:
        """Load the model, then subscribe; until then /health reports `starting`.

        Runs after the broker has started, so the subscriber is started here and not
        twice. No message is taken before the model is ready.
        """
        if self.store is None or self.executor is None:
            raise RuntimeError("worker resources are not open")
        model = await load_until_ready(self.settings, self.model_loader)
        processor = TaskProcessor(
            model, self.store, self.executor, self.settings.inference_delay_seconds
        )
        await self.subscribe(processor).start()
        log_event(
            "worker_started",
            queue=self.settings.task_queue,
            prefetch_count=self.settings.prefetch_count,
            concurrency=self.settings.worker_concurrency,
            model_version=model.info.version,
        )

    async def receive(self, message: RabbitMessage) -> None:
        headers = message.headers
        attempt = int(headers.get("x-delivery-count", 0)) + 1
        with telemetry.tracer.start_as_current_span(
            "process",
            context=propagate.extract(headers),
            kind=SpanKind.CONSUMER,
            attributes={"delivery.attempt": attempt},
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if attempt > 1:
                telemetry.metrics.worker_redeliveries.add(1)
            try:
                task = TaskMessage.model_validate(await message.decode())
            except (ValidationError, ValueError):
                error = ValueError("task validation failed")
                span.record_exception(error)
                span.set_status(StatusCode.ERROR)
                with bind_task(str(message.correlation_id)):
                    self.dead_letter(attempt, "invalid_payload")
                raise error from None
            span.set_attribute("task.id", str(task.task_id))
            if attempt == 1 and str(headers.get("sent_at_ns", "")).isdigit():
                elapsed = (time.time_ns() - int(headers["sent_at_ns"])) / 1e9
                span.set_attribute("messaging.publish_to_receive_seconds", elapsed)
            with bind_task(str(task.task_id)):
                await self.handle(task, attempt)

    def dead_letter(self, attempt: int, reason: str) -> None:
        telemetry.metrics.worker_tasks.add(1, {"result": "dlq"})
        trace.get_current_span().add_event("dead_letter", {"reason": reason})
        log_event("task_dead_letter", level=logging.ERROR, attempt=attempt, reason=reason)

    async def handle(self, task: TaskMessage, attempt: int = 1) -> None:
        if self.processor is None:
            raise RejectMessage(requeue=True)
        started = perf_counter()
        try:
            stored = await self.processor.process(task)
        except Exception as error:
            span = trace.get_current_span()
            span.record_exception(error)
            span.set_status(StatusCode.ERROR)
            log_event(
                "task_failed",
                level=logging.ERROR,
                attempt=attempt,
                error_type=type(error).__name__,
                exc_info=True,
            )
            if attempt > self.settings.delivery_limit:
                self.dead_letter(attempt, "delivery_limit")
                raise RejectMessage(requeue=False) from error
            telemetry.metrics.worker_tasks.add(1, {"result": "error"})
            await asyncio.sleep(self.settings.retry_delay_seconds)
            raise RejectMessage(requeue=True) from error
        telemetry.metrics.worker_tasks.add(1, {"result": "ok"})
        log_event(
            "task_processed",
            attempt=attempt,
            duplicate=not stored,
            duration_ms=round((perf_counter() - started) * 1000, 3),
            latency_ms=round((datetime.now(UTC) - task.submitted_at).total_seconds() * 1000, 3),
        )

    async def shutdown_started(self) -> None:
        log_event("worker_stopping", in_flight=self.processor.in_flight if self.processor else 0)

    async def health(self, scope: Scope, receive: Receive, send: Send) -> None:
        processor = self.processor
        body = {
            "status": "ok" if processor else "starting",
            "in_flight": processor.in_flight if processor else 0,
            "processed": processor.processed if processor else 0,
            "prefetch_count": self.settings.prefetch_count,
            "model_version": processor.model.info.version if processor else None,
        }
        response = AsgiResponse(
            json.dumps(body).encode(), 200, {"content-type": "application/json"}
        )
        await response(scope, receive, send)

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Open the database, the broker connection and the inference threads.

        The model is loaded afterwards by start_consuming, so /health answers while
        the registry is unavailable. FastStream stops the broker inside this context,
        waiting up to `graceful_timeout_seconds` for messages already taken, so the
        pool and the threads are closed only after those messages are acknowledged.
        """
        telemetry.start("worker", self.settings.version, self.settings.inference_delay_seconds)
        pool = await create_pool(self.settings)
        self.store = TaskStore(pool, self.settings.db_timeout_seconds)
        await self.store.ensure_schema()
        await self.broker.connect()
        await self.broker.declare_queue(dead_letter_queue(self.settings))
        self.executor = ThreadPoolExecutor(
            max_workers=self.settings.worker_concurrency, thread_name_prefix="inference"
        )
        try:
            yield
        finally:
            self.executor.shutdown(wait=True)
            await close_pool(pool, self.settings.db_timeout_seconds)
            processed = self.processor.processed if self.processor else 0
            log_event("worker_stopped", processed=processed)
            telemetry.stop()


def create_worker(
    settings: Settings | None = None, model_loader: ModelLoader = load_from_registry
) -> AsgiFastStream:
    """Build the worker application for `uvicorn --factory`.

    Args:
        settings: Settings | None - explicit configuration or settings from the environment
        model_loader: ModelLoader - blocking function that fetches the serving model

    Return:
        AsgiFastStream: consumer of the task queue with a GET /health route
    """
    configuration = settings if settings is not None else Settings()
    if configuration.mlflow_tracking_uri is None:
        raise ValueError("APP_MLFLOW_TRACKING_URI is required by the worker")
    configure_logging()
    worker = Worker(configuration, model_loader)
    return AsgiFastStream(
        worker.broker,
        asgi_routes=[("/health", worker.health)],
        lifespan=worker.lifespan,
        after_startup=[worker.start_consuming],
        on_shutdown=[worker.shutdown_started],
    )
