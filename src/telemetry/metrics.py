from collections.abc import Iterable

import psutil
from opentelemetry.metrics import CallbackOptions, Meter, Observation


class PipelineMetrics:
    def __init__(self, meter: Meter, inference_delay: float) -> None:
        self.api_requests = meter.create_counter("sommelier_api_requests")
        self.api_duration = meter.create_histogram(
            "sommelier_api_duration_seconds",
            explicit_bucket_boundaries_advisory=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1, 5),
        )
        self.source_published = meter.create_counter("sommelier_source_published")
        self.source_refused = meter.create_counter("sommelier_source_refused")
        self.source_wait = meter.create_counter("sommelier_source_wait_seconds")
        self.worker_tasks = meter.create_counter("sommelier_worker_tasks")
        self.worker_redeliveries = meter.create_counter("sommelier_worker_redeliveries")
        self.worker_in_flight = meter.create_up_down_counter("sommelier_worker_in_flight")
        typical = max(0.001, inference_delay)
        boundaries = tuple(
            typical * factor for factor in (0.25, 0.5, 1, 1.05, 1.1, 1.25, 1.5, 2, 5, 10)
        )
        self.inference_duration = meter.create_histogram(
            "sommelier_inference_duration_seconds", explicit_bucket_boundaries_advisory=boundaries
        )
        self.queue_limit = meter.create_gauge("sommelier_queue_limit")
        meter.create_observable_gauge("sommelier_process_memory_bytes", callbacks=[self.memory])

    @staticmethod
    def memory(options: CallbackOptions) -> Iterable[Observation]:
        return (Observation(psutil.Process().memory_info().rss),)


LLM_DURATION_BUCKETS: tuple[float, ...] = (0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60)
LLM_WAIT_BUCKETS: tuple[float, ...] = (0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 40)


class AgentMetrics:
    def __init__(self, meter: Meter) -> None:
        self.llm_requests = meter.create_counter("sommelier_llm_requests")
        self.llm_tokens = meter.create_counter("sommelier_llm_tokens")
        self.llm_duration = meter.create_histogram(
            "sommelier_llm_duration_seconds",
            explicit_bucket_boundaries_advisory=LLM_DURATION_BUCKETS,
        )
        self.llm_wait = meter.create_histogram(
            "sommelier_llm_wait_seconds", explicit_bucket_boundaries_advisory=LLM_WAIT_BUCKETS
        )
        self.agent_turns = meter.create_counter("sommelier_agent_turns")
        self.agent_turn_duration = meter.create_histogram(
            "sommelier_agent_turn_duration_seconds",
            explicit_bucket_boundaries_advisory=LLM_DURATION_BUCKETS,
        )
        self.tool_calls = meter.create_counter("sommelier_agent_tool_calls")
