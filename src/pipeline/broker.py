"""RabbitMQ topology and the publishing side of the descriptor task pipeline.

The API and the batch source publish TaskMessage objects to one bounded quorum
queue, and the worker consumes it. Every party declares the queues with the same
arguments because RabbitMQ refuses a redeclaration with different ones. A full
queue answers a publish with basic.nack (x-overflow: reject-publish); this is the
overload signal that RabbitTaskQueue turns into QueueFullError.
"""

import asyncio
import math
from datetime import datetime
from time import time_ns
from typing import Annotated, Protocol
from uuid import UUID

from aio_pika import RobustQueue
from aio_pika.exceptions import AMQPError, ChannelInvalidStateError, DeliveryError, PublishError
from faststream.rabbit import Channel, QueueType, RabbitBroker, RabbitQueue
from faststream.rabbit.schemas.queue import QuorumQueueArgs
from opentelemetry import propagate
from opentelemetry.trace import SpanKind
from pydantic import BaseModel, Field, StringConstraints

from src.telemetry import telemetry
from src.web.settings import Settings

BROKER_ERRORS: tuple[type[Exception], ...] = (
    AMQPError,
    ChannelInvalidStateError,
    OSError,
    TimeoutError,
)

TaskText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class TaskMessage(BaseModel):
    task_id: UUID
    origin: str = Field(min_length=1)
    text: TaskText
    submitted_at: datetime


class QueueFullError(Exception):
    """The broker refused the message because the task queue reached its length limit."""


class QueueUnavailableError(Exception):
    """The broker is unreachable or did not confirm the message in time."""


class TaskQueue(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def publish(self, task: TaskMessage) -> None: ...

    async def retry_after_seconds(self) -> int: ...

    async def ping(self) -> bool: ...


def dead_letter_queue(settings: Settings) -> RabbitQueue:
    return RabbitQueue(f"{settings.task_queue}.dlq", durable=True, queue_type=QueueType.QUORUM)


def task_queue(settings: Settings) -> RabbitQueue:
    """Bounded quorum queue whose rejected and exhausted messages go to the DLQ.

    Quorum queues count `basic.reject(requeue=True)` and consumer channel loss as
    failed deliveries and dead-letter a message after `x-delivery-limit` of them.
    `x-max-length` counts only ready messages, so a bounded prefetch is what keeps
    the backlog inside the broker where the limit can see it. A zero limit leaves
    the queue unbounded for the comparison experiment.

    Args:
        settings: Settings - queue name, length limit and delivery limit

    Return:
        RabbitQueue: declaration shared by the API, the source and the worker
    """
    arguments: QuorumQueueArgs = {
        "x-overflow": "reject-publish",
        "x-delivery-limit": settings.delivery_limit,
        "x-dead-letter-exchange": "",
        "x-dead-letter-routing-key": dead_letter_queue(settings).name,
        "x-dead-letter-strategy": "at-least-once",
    }
    if settings.queue_max_length:
        arguments["x-max-length"] = settings.queue_max_length
    return RabbitQueue(
        settings.task_queue, durable=True, queue_type=QueueType.QUORUM, arguments=arguments
    )


async def declare_topology(broker: RabbitBroker, settings: Settings) -> RobustQueue:
    """Declare the DLQ and the task queue, recreating them if they were deleted.

    FastStream caches declared queues and does not contact the broker again, so each
    queue is redeclared explicitly; the declaration is idempotent.

    Args:
        broker: RabbitBroker - connected broker
        settings: Settings - queue names and arguments

    Return:
        RobustQueue: the task queue, whose declare() also reports its counters
    """
    for queue in (dead_letter_queue(settings), task_queue(settings)):
        declared = await broker.declare_queue(queue)
        await declared.declare()
    return declared


class RabbitTaskQueue:
    """Publishes tasks with publisher confirms and maps broker answers to exceptions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.broker = RabbitBroker(
            settings.rabbitmq_url.get_secret_value(),
            default_channel=Channel(on_return_raises=True),
            logger=None,
        )
        self.queue: RobustQueue | None = None

    async def start(self) -> None:
        try:
            async with asyncio.timeout(self.settings.publish_timeout_seconds):
                await self.broker.connect()
                self.queue = await declare_topology(self.broker, self.settings)
        except BROKER_ERRORS as error:
            raise QueueUnavailableError from error

    async def stop(self) -> None:
        await self.broker.stop()

    async def publish(self, task: TaskMessage) -> None:
        """Publish one persistent task and wait for the broker's confirmation.

        A message the broker cannot route (the queue was deleted) is returned rather
        than refused and would otherwise count as delivered. It is reported as an
        unavailable queue, and the next attempt declares the topology again.

        Args:
            task: TaskMessage - task to enqueue

        Return:
            None: the broker stored the message in the queue
        """
        try:
            async with asyncio.timeout(self.settings.publish_timeout_seconds):
                if self.queue is None:
                    await self.start()
                with telemetry.tracer.start_as_current_span(
                    "publish", kind=SpanKind.PRODUCER, attributes={"task.id": str(task.task_id)}
                ):
                    headers = {"sent_at_ns": str(time_ns())}
                    propagate.inject(headers)
                    await self.broker.publish(
                        task,
                        queue=self.settings.task_queue,
                        persist=True,
                        message_id=str(task.task_id),
                        correlation_id=str(task.task_id),
                        headers={**headers},
                    )
        except PublishError as error:
            self.queue = None
            raise QueueUnavailableError from error
        except DeliveryError as error:
            raise QueueFullError from error
        except BROKER_ERRORS as error:
            raise QueueUnavailableError from error

    async def retry_after_seconds(self) -> int:
        """Estimate when the backlog that caused a refusal will have been processed.

        The drain time is ready messages divided by the throughput of the attached
        workers: consumers x worker_concurrency / inference_delay_seconds. Without
        consumers nothing drains, so the answer is the time a restarted worker
        needs to load the model.

        Return:
            int: whole seconds for the Retry-After header, at least one
        """
        startup_seconds = math.ceil(self.settings.model_load_timeout_seconds)
        if self.queue is None:
            return startup_seconds
        try:
            state = await self.queue.declare(timeout=self.settings.publish_timeout_seconds)
        except BROKER_ERRORS:
            return startup_seconds
        if not state.consumer_count:
            return startup_seconds
        throughput = state.consumer_count * self.settings.worker_concurrency
        drain_seconds = (state.message_count or 0) * self.settings.inference_delay_seconds
        return max(1, math.ceil(drain_seconds / throughput))

    async def ping(self) -> bool:
        return await self.broker.ping(timeout=self.settings.publish_timeout_seconds)
