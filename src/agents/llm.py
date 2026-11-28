"""Client of the course LLM gateway with the gateway's own limits enforced locally.

The gateway accepts 20 requests per minute and two concurrent requests per key.
Exceeding either costs a 429 and a retry, so every call first takes a slot from
GatewayLimiter. A caller that would wait longer than llm_max_wait_seconds is
refused at once with LLMUnavailableError and a retry hint: the API turns that
into 503 + Retry-After, the same load shedding the task API uses for a full queue.
"""

import asyncio
import logging
import math
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic, perf_counter
from typing import Any, Literal, Protocol

import openai
from openai import AsyncOpenAI
from opentelemetry.trace import SpanKind, StatusCode

from src.telemetry import telemetry
from src.web.logging import log_event
from src.web.settings import Settings

Message = dict[str, Any]
FailureReason = Literal[
    "not_configured", "busy", "rate_limited", "upstream_error", "timeout", "rejected"
]
PRIVILEGED_AGENTS: frozenset[str] = frozenset({"operator"})
WINDOW_SECONDS: float = 60.0
RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    openai.RateLimitError,
    openai.InternalServerError,
    openai.APIConnectionError,
    openai.APITimeoutError,
)


class LLMUnavailableError(Exception):
    def __init__(self, reason: FailureReason, retry_after_seconds: int) -> None:
        super().__init__(reason)
        self.reason: FailureReason = reason
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class Completion:
    message: Message
    finish_reason: str
    input_tokens: int
    output_tokens: int


class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def configured(self) -> bool: ...

    async def complete(
        self,
        *,
        agent: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int = 1500,
    ) -> Completion: ...


@dataclass
class RequestWindow:
    """Sliding one-minute window of request start times."""

    per_minute: int
    clock: Callable[[], float] = monotonic
    starts: deque[float] = field(default_factory=deque)

    def delay(self) -> float:
        now = self.clock()
        while self.starts and now - self.starts[0] >= WINDOW_SECONDS:
            self.starts.popleft()
        if len(self.starts) < self.per_minute:
            return 0.0
        return WINDOW_SECONDS - (now - self.starts[0])

    def record(self, at: float | None = None) -> None:
        self.starts.append(self.clock() if at is None else at)


class GatewayLimiter:
    """Concurrency and request-rate limits of one gateway key, shared by all agents.

    Public agents (the anonymous sommelier chat and its label reader) may use at
    most concurrency - 1 slots and per_minute - reserved_per_minute requests, so
    the operator agent still gets an answer while users saturate the gateway.
    """

    def __init__(
        self,
        concurrency: int,
        per_minute: int,
        max_wait_seconds: float,
        reserved_per_minute: int = 0,
    ) -> None:
        self.semaphore = asyncio.Semaphore(concurrency)
        self.public_semaphore = asyncio.Semaphore(max(1, concurrency - 1))
        self.window = RequestWindow(per_minute)
        self.public_window = RequestWindow(max(1, per_minute - reserved_per_minute))
        self.window_lock = asyncio.Lock()
        self.max_wait_seconds = max_wait_seconds

    def retry_hint(self, public: bool) -> int:
        delay = max(self.window.delay(), self.public_window.delay() if public else 0.0)
        return max(1, math.ceil(delay))

    @asynccontextmanager
    async def slot(self, agent: str = "operator") -> AsyncIterator[float]:
        """Wait for a concurrency slot and a free place in the rate windows.

        Args:
            agent: str - caller; every agent except the operator counts as public

        Return:
            float: seconds spent waiting, yielded while the slot is held
        """
        public = agent not in PRIVILEGED_AGENTS
        started = monotonic()
        async with AsyncExitStack() as stack:
            try:
                async with asyncio.timeout(self.max_wait_seconds):
                    if public:
                        await self.public_semaphore.acquire()
                        stack.callback(self.public_semaphore.release)
                    await self.semaphore.acquire()
                    stack.callback(self.semaphore.release)
            except TimeoutError as error:
                raise LLMUnavailableError("busy", self.retry_hint(public)) from error
            async with self.window_lock:
                delay = max(self.window.delay(), self.public_window.delay() if public else 0.0)
                if monotonic() - started + delay > self.max_wait_seconds:
                    raise LLMUnavailableError("busy", max(1, math.ceil(delay)))
                start_at = monotonic() + delay
                self.window.record(start_at)
                if public:
                    self.public_window.record(start_at)
            if delay > 0:
                await asyncio.sleep(delay)
            yield monotonic() - started


def backoff_seconds(error: Exception, attempt: int) -> float:
    if isinstance(error, openai.APIStatusError):
        header = error.response.headers.get("retry-after")
        if header is not None:
            try:
                return min(30.0, max(0.5, float(header)))
            except ValueError:
                pass
    return float(min(30, 2**attempt))


def failure_reason(error: Exception) -> FailureReason:
    if isinstance(error, openai.RateLimitError):
        return "rate_limited"
    if isinstance(error, openai.APITimeoutError):
        return "timeout"
    if isinstance(error, openai.APIStatusError) and error.status_code < 500:
        return "rejected"
    return "upstream_error"


class GatewayChatModel:
    """OpenAI-compatible chat completions through the shared GatewayLimiter."""

    def __init__(
        self,
        settings: Settings,
        limiter: GatewayLimiter | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings
        self.limiter = limiter or GatewayLimiter(
            settings.llm_max_concurrency,
            settings.llm_requests_per_minute,
            settings.llm_max_wait_seconds,
            settings.llm_reserved_operator_per_minute,
        )
        self.client = client
        if client is None and settings.llm_configured:
            assert settings.llm_api_key is not None
            self.client = AsyncOpenAI(
                api_key=settings.llm_api_key.get_secret_value(),
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=0,
            )

    @property
    def model_name(self) -> str:
        return self.settings.llm_model

    @property
    def configured(self) -> bool:
        return self.client is not None

    async def complete(
        self,
        *,
        agent: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int = 1500,
    ) -> Completion:
        """Run one chat completion, retrying transient gateway failures.

        Args:
            agent: str - agent name for metrics, spans and logs
            messages: list[Message] - OpenAI chat messages
            tools: list[dict[str, Any]] | None - function tools the model may call
            json_mode: bool - request a JSON object response
            max_tokens: int - completion budget

        Return:
            Completion: assistant message with token usage
        """
        if self.client is None:
            self.count(agent, "not_configured")
            raise LLMUnavailableError("not_configured", 0)
        request: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self.attempt(agent, request, attempt)
            except RETRYABLE_ERRORS as error:
                reason = failure_reason(error)
                log_event(
                    "llm_call_failed",
                    level=logging.WARNING,
                    agent=agent,
                    attempt=attempt,
                    reason=reason,
                    error_type=type(error).__name__,
                )
                if attempt > self.settings.llm_max_retries:
                    retry_after = math.ceil(backoff_seconds(error, attempt))
                    raise LLMUnavailableError(reason, retry_after) from error
                await asyncio.sleep(backoff_seconds(error, attempt))
            except openai.APIStatusError as error:
                log_event(
                    "llm_call_failed",
                    level=logging.ERROR,
                    agent=agent,
                    reason="rejected",
                    status_code=error.status_code,
                )
                raise LLMUnavailableError("rejected", 0) from error

    async def attempt(self, agent: str, request: dict[str, Any], attempt: int) -> Completion:
        try:
            async with self.limiter.slot(agent) as wait_seconds:
                return await self.call(agent, request, attempt, wait_seconds)
        except LLMUnavailableError:
            self.count(agent, "busy")
            log_event("llm_request_shed", level=logging.WARNING, agent=agent)
            raise

    async def call(
        self, agent: str, request: dict[str, Any], attempt: int, wait_seconds: float
    ) -> Completion:
        assert self.client is not None
        telemetry.agents.llm_wait.record(wait_seconds, {"agent": agent})
        started = perf_counter()
        with telemetry.tracer.start_as_current_span(
            f"chat {request['model']}",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "openai",
                "gen_ai.request.model": request["model"],
                "gen_ai.request.max_tokens": request["max_tokens"],
                "sommelier.agent": agent,
                "llm.attempt": attempt,
                "llm.wait_seconds": round(wait_seconds, 3),
            },
        ) as span:
            try:
                response = await self.client.chat.completions.create(**request)
            except Exception as error:
                span.record_exception(error)
                span.set_status(StatusCode.ERROR, type(error).__name__)
                self.count(agent, failure_reason(error))
                raise
            finally:
                telemetry.agents.llm_duration.record(perf_counter() - started, {"agent": agent})
            choice = response.choices[0]
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            span.set_attribute("gen_ai.response.finish_reasons", [str(choice.finish_reason)])
            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        self.count(agent, "ok")
        telemetry.agents.llm_tokens.add(input_tokens, {"agent": agent, "kind": "input"})
        telemetry.agents.llm_tokens.add(output_tokens, {"agent": agent, "kind": "output"})
        message: Message = {"role": "assistant", "content": choice.message.content or ""}
        if choice.message.tool_calls:
            message["tool_calls"] = [
                call.model_dump(include={"id", "type", "function"})
                for call in choice.message.tool_calls
            ]
        return Completion(
            message=message,
            finish_reason=str(choice.finish_reason),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    @staticmethod
    def count(agent: str, outcome: str) -> None:
        telemetry.agents.llm_requests.add(1, {"agent": agent, "outcome": outcome})
