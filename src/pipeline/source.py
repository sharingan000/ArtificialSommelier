"""Batch source: scores the descriptions of a catalogue file through the task queue.

The file is read in row batches and exactly one task is in flight at a time, so
memory does not grow with the backlog; pyarrow still decodes one parquet row group
at a time, which bounds memory by the row group size of the input. A publish
refused by the full queue is retried after an exponential, jittered delay: the
broker's refusal is the overload signal, and the source's rate settles at the
workers' combined throughput without a configured rate. Task ids derive from the
batch id and the row key, so rerunning a batch with the same id stores nothing twice.
"""

import argparse
import asyncio
import logging
import random
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import monotonic
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pyarrow.parquet as pq

from src.pipeline.broker import (
    QueueFullError,
    QueueUnavailableError,
    RabbitTaskQueue,
    TaskMessage,
    TaskQueue,
)
from src.telemetry import telemetry
from src.web.logging import bind_task, configure_logging, log_event
from src.web.settings import PROJECT_ROOT, Settings

DEFAULT_CATALOGUE: Path = PROJECT_ROOT / "data" / "processed" / "tea_catalog.parquet"
READ_BATCH_ROWS: int = 256
TEXT_LIMIT: int = 5000
PROGRESS_INTERVAL_SECONDS: float = 1.0


@dataclass(frozen=True)
class Backoff:
    """Delays between refused attempts: doubling from initial to maximum, with jitter.

    The maximum must stay well below the time workers need to drain the full
    queue (100 messages at 20 per second take 5 s), otherwise the queue empties
    while the source sleeps and workers idle.
    """

    initial_seconds: float = 0.05
    maximum_seconds: float = 0.5

    def delays(self) -> Iterator[float]:
        delay = self.initial_seconds
        while True:
            yield random.uniform(delay / 2, delay)
            delay = min(delay * 2, self.maximum_seconds)


@dataclass
class SourceStats:
    published: int = 0
    rejected: int = 0
    unavailable: int = 0


def read_descriptions(path: Path, limit: int | None) -> Iterator[tuple[str, str]]:
    """Stream (row key, text) pairs without loading the whole file.

    Args:
        path: Path - parquet file with tea_id, name and description columns
        limit: int | None - maximum number of non-empty descriptions to yield

    Return:
        Iterator[tuple[str, str]]: row key and the text the model scores
    """
    produced = 0
    columns = ["tea_id", "name", "description"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=READ_BATCH_ROWS, columns=columns):
        for row in batch.to_pylist():
            parts = (row["name"], row["description"])
            text = " ".join(part for part in parts if part)[:TEXT_LIMIT].strip()
            if not text:
                continue
            yield str(row["tea_id"]), text
            produced += 1
            if produced == limit:
                return


def build_task(task_id: UUID, origin: str, text: str) -> TaskMessage:
    return TaskMessage(task_id=task_id, origin=origin, text=text, submitted_at=datetime.now(UTC))


async def publish_with_backpressure(
    queue: TaskQueue, make_task: Callable[[], TaskMessage], backoff: Backoff, stats: SourceStats
) -> None:
    """Publish one task, waiting out every refusal; never drops the task.

    The task is rebuilt for each attempt so that `submitted_at` marks the moment
    the broker accepted it.

    Args:
        queue: TaskQueue - publisher that raises on a full or unreachable broker
        make_task: Callable[[], TaskMessage] - builds the message for one attempt
        backoff: Backoff - delays between refused attempts
        stats: SourceStats - counters updated in place
    """
    for delay in backoff.delays():
        try:
            await queue.publish(make_task())
        except QueueFullError:
            stats.rejected += 1
            telemetry.metrics.source_refused.add(1)
            reason = "queue_full"
        except QueueUnavailableError:
            stats.unavailable += 1
            reason = "broker_unavailable"
        else:
            telemetry.metrics.source_published.add(1)
            stats.published += 1
            return
        with telemetry.tracer.start_as_current_span("source.wait", attributes={"reason": reason}):
            log_event("source_wait", level=logging.WARNING, reason=reason, delay_seconds=delay)
            started = monotonic()
            await asyncio.sleep(delay)
            telemetry.metrics.source_wait.add(monotonic() - started)


async def report_progress(stats: SourceStats) -> None:
    started = monotonic()
    previous = 0
    while True:
        await asyncio.sleep(PROGRESS_INTERVAL_SECONDS)
        log_event(
            "source_progress",
            elapsed_seconds=round(monotonic() - started, 3),
            published=stats.published,
            rejected=stats.rejected,
            unavailable=stats.unavailable,
            publish_rate=round((stats.published - previous) / PROGRESS_INTERVAL_SECONDS, 1),
        )
        previous = stats.published


async def run_source(
    queue: TaskQueue, descriptions: Iterator[tuple[str, str]], batch_id: str
) -> SourceStats:
    stats = SourceStats()
    origin = f"batch:{batch_id}"
    reporter = asyncio.create_task(report_progress(stats))
    try:
        for row_key, text in descriptions:
            task_id = uuid5(NAMESPACE_URL, f"artificial-sommelier:{batch_id}:{row_key}")
            make_task = partial(build_task, task_id, origin, text)
            with (
                bind_task(str(task_id)),
                telemetry.tracer.start_as_current_span(
                    "source.task", attributes={"task.id": str(task_id)}
                ),
            ):
                await publish_with_backpressure(queue, make_task, Backoff(), stats)
                log_event("source_published")
    finally:
        reporter.cancel()
    return stats


async def main(arguments: argparse.Namespace) -> None:
    settings = Settings()
    telemetry.start("source", settings.version, settings.inference_delay_seconds)
    configure_logging()
    queue = RabbitTaskQueue(settings)
    log_event("source_started", batch_id=arguments.batch_id, queue=settings.task_queue)
    try:
        stats = await run_source(
            queue, read_descriptions(arguments.path, arguments.limit), arguments.batch_id
        )
        log_event("source_finished", batch_id=arguments.batch_id, **vars(stats))
    finally:
        try:
            await queue.stop()
        finally:
            telemetry.stop()


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish catalogue descriptions as tasks")
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT_CATALOGUE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-id", default=uuid4().hex[:8])
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_arguments(sys.argv[1:])))
