import asyncio
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import pytest

from src.pipeline.broker import QueueFullError, QueueUnavailableError, TaskMessage
from src.pipeline.source import (
    Backoff,
    SourceStats,
    parse_arguments,
    publish_with_backpressure,
    read_descriptions,
    run_source,
)
from tests.conftest import FakeTaskQueue


class FlakyQueue(FakeTaskQueue):
    """Refuses the first attempts the way a full or restarting broker does."""

    def __init__(self, refusals: list[type[Exception]]) -> None:
        super().__init__()
        self.refusals = refusals
        self.attempts = 0

    async def publish(self, task: TaskMessage) -> None:
        self.attempts += 1
        if self.refusals:
            raise self.refusals.pop(0)
        await super().publish(task)


def make_task() -> TaskMessage:
    return TaskMessage(
        task_id=uuid4(), origin="test", text="floral", submitted_at=datetime.now(UTC)
    )


def test_backoff_doubles_up_to_the_maximum_with_jitter() -> None:
    delays = list(islice(Backoff(initial_seconds=0.1, maximum_seconds=0.4).delays(), 5))
    upper_bounds = [0.1, 0.2, 0.4, 0.4, 0.4]
    for delay, upper in zip(delays, upper_bounds, strict=True):
        assert upper / 2 <= delay <= upper


def test_refused_task_is_retried_until_accepted() -> None:
    queue = FlakyQueue([QueueFullError, QueueFullError, QueueUnavailableError])
    stats = SourceStats()
    backoff = Backoff(initial_seconds=0.001, maximum_seconds=0.002)

    asyncio.run(publish_with_backpressure(queue, make_task, backoff, stats))

    assert len(queue.published) == 1
    assert (stats.published, stats.rejected, stats.unavailable) == (1, 2, 1)


def test_full_queue_is_not_polled_in_a_busy_loop() -> None:
    queue = FakeTaskQueue()
    queue.is_full = True
    attempts = 0

    async def count_attempts(task: TaskMessage) -> None:
        nonlocal attempts
        attempts += 1
        raise QueueFullError

    queue.publish = count_attempts  # type: ignore[method-assign]
    backoff = Backoff(initial_seconds=0.05, maximum_seconds=0.1)

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):
                await publish_with_backpressure(queue, make_task, backoff, SourceStats())

    started = perf_counter()
    asyncio.run(scenario())
    assert perf_counter() - started >= 0.45
    assert attempts <= 12


def test_descriptions_are_streamed_with_limit_and_length_bound(tmp_path: Path) -> None:
    path = tmp_path / "catalog.parquet"
    pd.DataFrame(
        {
            "tea_id": ["a", "b", "c", "d"],
            "name": ["Oolong", None, "Long", "Extra"],
            "description": ["creamy", None, "x" * 6000, "floral"],
        }
    ).to_parquet(path)

    rows = list(read_descriptions(path, limit=2))

    assert rows[0] == ("a", "Oolong creamy")
    assert rows[1][0] == "c" and len(rows[1][1]) == 5000
    assert len(list(read_descriptions(path, limit=None))) == 3


def test_rerun_of_a_batch_reuses_task_ids() -> None:
    descriptions = [("a", "creamy"), ("b", "floral")]
    first, second = FakeTaskQueue(), FakeTaskQueue()

    stats = asyncio.run(run_source(first, iter(descriptions), "batch-1"))
    asyncio.run(run_source(second, iter(descriptions), "batch-1"))

    assert stats.published == 2
    assert [task.task_id for task in first.published] == [task.task_id for task in second.published]
    assert {task.origin for task in first.published} == {"batch:batch-1"}


def test_command_line_defaults_to_the_catalogue() -> None:
    arguments = parse_arguments(["--limit", "10"])
    assert arguments.path.name == "tea_catalog.parquet"
    assert arguments.limit == 10
    assert arguments.batch_id
