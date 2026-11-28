"""The operator agent: questions about the running pipeline and three approved actions.

Read tools query Prometheus, Loki, Tempo, the RabbitMQ management API, PostgreSQL
and Grafana. Actions are marked requires_confirmation, so the runner stops and a
person approves the stored arguments before anything changes. Only this agent can
touch the broker; it is reachable with the operator token, never from the user chat.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

import aio_pika
from aio_pika.abc import AbstractConnection, AbstractIncomingMessage, AbstractQueue
from aio_pika.exceptions import AMQPError, DeliveryError
from pydantic import BaseModel, Field

from src.agents.llm import ChatModel
from src.agents.observability import ObservabilityClient
from src.agents.runner import AgentRunner
from src.agents.tools import Tool, ToolError, ToolResult
from src.pipeline.broker import (
    QueueFullError,
    QueueUnavailableError,
    TaskMessage,
    TaskQueue,
    dead_letter_queue,
)
from src.pipeline.storage import TaskStore
from src.telemetry import telemetry
from src.web.settings import Settings

OPERATOR_PROMPT_VERSION: str = "operator-2026-11-28.3"
OPERATOR_PROMPT: str = (Path(__file__).parent / "prompts" / "operator.txt").read_text(
    encoding="utf-8"
)
REPLAY_HEADER: str = "x-sommelier-replays"
CheckRunner = Callable[[int], Awaitable[ToolResult]]


class MetricsArguments(BaseModel):
    promql: str = Field(min_length=1, max_length=500)
    range_minutes: int | None = Field(default=None, ge=1, le=360)
    step_seconds: int = Field(default=30, ge=5, le=600)


class LogsArguments(BaseModel):
    logql: str = Field(min_length=1, max_length=500)
    minutes: int = Field(default=15, ge=1, le=360)
    limit: int = Field(default=20, ge=1, le=50)


class TraceArguments(BaseModel):
    trace_id: str = Field(min_length=32, max_length=32)


class NoArguments(BaseModel):
    pass


class TaskArguments(BaseModel):
    task_id: UUID


class ReplayArguments(BaseModel):
    limit: int = Field(default=10, ge=1, le=50)


class SubmitTaskArguments(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class CheckArguments(BaseModel):
    cases: int = Field(default=3, ge=1, le=5)


def operator_prompt(settings: Settings) -> str:
    return OPERATOR_PROMPT.format(
        queue_limit=settings.queue_max_length,
        delivery_limit=settings.delivery_limit,
        llm_rpm=settings.llm_requests_per_minute,
        llm_concurrency=settings.llm_max_concurrency,
    )


def replay_count(message: AbstractIncomingMessage) -> int:
    value = (message.headers or {}).get(REPLAY_HEADER, 0)
    return value if isinstance(value, int) else 0


def replay_headers(message: AbstractIncomingMessage) -> dict[str, Any]:
    headers = {
        key: value for key, value in (message.headers or {}).items() if not key.startswith("x-")
    }
    headers[REPLAY_HEADER] = replay_count(message) + 1
    return headers


class OperatorTools:
    def __init__(
        self,
        settings: Settings,
        observability: ObservabilityClient,
        task_store: TaskStore,
        task_queue: TaskQueue,
        check_sommelier: CheckRunner,
    ) -> None:
        self.settings = settings
        self.observability = observability
        self.task_store = task_store
        self.task_queue = task_queue
        self.check_sommelier = check_sommelier

    async def metrics(self, arguments: MetricsArguments) -> ToolResult:
        result: ToolResult = await self.observability.metrics(
            arguments.promql, arguments.range_minutes, arguments.step_seconds
        )
        return result

    async def logs(self, arguments: LogsArguments) -> ToolResult:
        result: ToolResult = await self.observability.logs(
            arguments.logql, arguments.minutes, arguments.limit
        )
        return result

    async def trace(self, arguments: TraceArguments) -> ToolResult:
        result: ToolResult = await self.observability.trace(arguments.trace_id.lower())
        return result

    async def queues(self, arguments: NoArguments) -> ToolResult:
        names = (self.settings.task_queue, dead_letter_queue(self.settings).name)
        states = await asyncio.gather(*(self.observability.queue(name) for name in names))
        return {"queues": list(states), "checked_at": datetime.now(UTC).isoformat()}

    async def task(self, arguments: TaskArguments) -> ToolResult:
        record = await self.task_store.find(arguments.task_id)
        if record is None:
            raise ToolError("no task with this id in PostgreSQL")
        return record.model_dump(mode="json")

    async def alerts(self, arguments: NoArguments) -> ToolResult:
        result: ToolResult = await self.observability.alerts()
        return result

    async def replay(self, arguments: ReplayArguments) -> ToolResult:
        """Move dead letters back to the task queue, oldest first, without losing any.

        Each message is published with publisher confirms and acknowledged in the DLQ
        only after the broker accepted the copy, so a crash in between can duplicate a
        task (the result table is idempotent) but cannot lose one. A message that could
        not be placed is returned with nack, which RabbitMQ 4 does not count as a failed
        delivery. A broker failure stops the replay and the result still reports what
        was moved before it. The original traceparent is kept, so the new attempt
        continues the task's trace.

        Args:
            arguments: ReplayArguments - maximum number of messages to move

        Return:
            ToolResult: moved count, why the replay stopped and the task ids moved
        """
        moved: list[dict[str, Any]] = []
        try:
            connection = await aio_pika.connect(
                self.settings.rabbitmq_url.get_secret_value(),
                timeout=self.settings.publish_timeout_seconds,
            )
        except (AMQPError, OSError, TimeoutError) as error:
            raise ToolError(f"RabbitMQ is unreachable ({type(error).__name__})") from error
        with telemetry.tracer.start_as_current_span(
            "replay dead letters", attributes={"replay.limit": arguments.limit}
        ) as span:
            try:
                async with connection:
                    stopped = await self.move(connection, arguments.limit, moved)
            except (AMQPError, OSError, TimeoutError) as error:
                stopped = f"broker_error:{type(error).__name__}"
            span.set_attribute("replay.moved", len(moved))
            span.set_attribute("replay.stopped", stopped)
        return {"moved": len(moved), "messages": moved, "stopped_because": stopped}

    async def move(
        self, connection: AbstractConnection, limit: int, moved: list[dict[str, Any]]
    ) -> str:
        """Move up to limit dead letters, appending each moved message to moved.

        Args:
            connection: AbstractConnection - open broker connection
            limit: int - maximum number of messages
            moved: list[dict[str, Any]] - receives task id and earlier replay count per message

        Return:
            str: why the replay stopped
        """
        channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
        dlq = await channel.get_queue(dead_letter_queue(self.settings).name, ensure=True)
        work = await channel.get_queue(self.settings.task_queue, ensure=True)
        for _ in range(limit):
            if await self.task_queue_full(work):
                return "task_queue_full"
            message = await dlq.get(no_ack=False, fail=False, timeout=5)
            if message is None:
                return "dlq_empty"
            copy = aio_pika.Message(
                body=message.body,
                headers=replay_headers(message),
                content_type=message.content_type,
                message_id=message.message_id,
                correlation_id=message.correlation_id,
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            )
            try:
                await channel.default_exchange.publish(
                    copy,
                    routing_key=self.settings.task_queue,
                    mandatory=True,
                    timeout=self.settings.publish_timeout_seconds,
                )
            except DeliveryError:
                await message.nack(requeue=True)
                return "task_queue_full_or_unroutable"
            except (AMQPError, OSError, TimeoutError):
                with suppress(AMQPError, OSError, TimeoutError):
                    await message.nack(requeue=True)
                raise
            await message.ack()
            moved.append(
                {
                    "task_id": str(message.message_id or message.correlation_id),
                    "replays_before": replay_count(message),
                }
            )
        return "limit_reached"

    async def task_queue_full(self, work: AbstractQueue) -> bool:
        """Check the task queue before taking a dead letter, so it is rarely put back.

        Args:
            work: AbstractQueue - the task queue, declared passively

        Return:
            bool: True when its ready messages reached the configured length limit
        """
        if not self.settings.queue_max_length:
            return False
        state = await work.declare()
        return (state.message_count or 0) >= self.settings.queue_max_length

    async def submit(self, arguments: SubmitTaskArguments) -> ToolResult:
        task = TaskMessage(
            task_id=uuid4(),
            origin="operator",
            text=arguments.text,
            submitted_at=datetime.now(UTC),
        )
        try:
            await self.task_store.submit(task, lambda: self.task_queue.publish(task))
        except QueueFullError as error:
            raise ToolError("the task queue is full; the broker refused the task") from error
        except QueueUnavailableError as error:
            raise ToolError("RabbitMQ is unavailable") from error
        return {"task_id": str(task.task_id), "status": "pending", "origin": "operator"}

    async def check(self, arguments: CheckArguments) -> ToolResult:
        started = perf_counter()
        result = await self.check_sommelier(arguments.cases)
        result["duration_s"] = round(perf_counter() - started, 2)
        return result

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "query_metrics",
                "Evaluate PromQL in Prometheus. Without range_minutes returns current values; "
                "with it returns min, max, mean and last per series over that window.",
                MetricsArguments,
                self.metrics,
            ),
            Tool(
                "search_logs",
                "Run LogQL against Loki over the last N minutes; returns newest lines first "
                "with event, level, service, task_id, trace_id and error fields.",
                LogsArguments,
                self.logs,
            ),
            Tool(
                "get_trace",
                "Fetch one trace from Tempo: spans per service with offsets and durations.",
                TraceArguments,
                self.trace,
            ),
            Tool(
                "queue_status",
                "Current depth, unacknowledged messages and consumers of the task queue and DLQ.",
                NoArguments,
                self.queues,
            ),
            Tool(
                "get_task",
                "Status, result and timestamps of one descriptor task from PostgreSQL.",
                TaskArguments,
                self.task,
            ),
            Tool(
                "firing_alerts",
                "Pending and firing Grafana alerts.",
                NoArguments,
                self.alerts,
            ),
            Tool(
                "replay_dead_letters",
                "ACTION. Move up to `limit` messages from the DLQ back to the task queue.",
                ReplayArguments,
                self.replay,
                requires_confirmation=True,
                summary=lambda a: f"Переотправить до {a.limit} сообщений из DLQ в очередь задач",
            ),
            Tool(
                "submit_test_task",
                "ACTION. Queue one descriptor task with the given description text.",
                SubmitTaskArguments,
                self.submit,
                requires_confirmation=True,
                summary=lambda a: f"Поставить тестовую задачу с текстом «{a.text[:80]}»",
            ),
            Tool(
                "check_sommelier",
                "ACTION. Run the sommelier agent on fixed requests with hard exclusions and "
                "check that no recommended tea violates them. Spends the LLM budget.",
                CheckArguments,
                self.check,
                requires_confirmation=True,
                summary=lambda a: f"Проверить сомелье на {a.cases} контрольных запросах",
            ),
        ]


def build_operator(model: ChatModel, tools: OperatorTools, settings: Settings) -> AgentRunner:
    return AgentRunner(
        name="operator",
        model=model,
        system_prompt=operator_prompt(settings),
        prompt_version=OPERATOR_PROMPT_VERSION,
        tools=tools.tools(),
        max_steps=settings.agent_max_steps,
    )
