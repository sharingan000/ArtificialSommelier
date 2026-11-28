import asyncio
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from src.agents.llm import GatewayChatModel, GatewayLimiter, LLMUnavailableError, RequestWindow
from src.web.settings import Settings


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password="test-only",
        llm_base_url="https://gateway.example/v1",
        llm_api_key="test-key",
        llm_max_retries=1,
        llm_max_wait_seconds=1,
    )


def response(content: str = "ok", tool_calls: list[Any] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=3),
    )


def api_error(error: type[openai.APIStatusError], status: int, retry: str = "0") -> Exception:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    reply = httpx2.Response(status, request=request, headers={"retry-after": retry})
    return error("failure", response=reply, body=None)


class FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.requests: list[dict[str, Any]] = []

    async def create(self, **request: Any) -> Any:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def model_with(settings: Settings, outcomes: list[Any]) -> tuple[GatewayChatModel, FakeCompletions]:
    completions = FakeCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return GatewayChatModel(settings, client=client), completions  # type: ignore[arg-type]


def test_window_waits_for_the_oldest_request() -> None:
    now = [100.0]
    window = RequestWindow(per_minute=2, clock=lambda: now[0])
    window.record()
    now[0] = 110.0
    window.record()

    assert window.delay() == pytest.approx(50.0)
    now[0] = 161.0
    assert window.delay() == 0.0


def test_limiter_sheds_when_the_wait_would_be_too_long() -> None:
    async def scenario() -> None:
        limiter = GatewayLimiter(concurrency=1, per_minute=1, max_wait_seconds=0.5)
        async with limiter.slot():
            pass
        with pytest.raises(LLMUnavailableError) as error:
            async with limiter.slot():
                pass
        assert error.value.reason == "busy"
        assert error.value.retry_after_seconds >= 59

    asyncio.run(scenario())


def test_limiter_bounds_concurrency() -> None:
    async def scenario() -> None:
        limiter = GatewayLimiter(concurrency=1, per_minute=100, max_wait_seconds=0.05)
        async with limiter.slot():
            with pytest.raises(LLMUnavailableError):
                async with limiter.slot():
                    pass

    asyncio.run(scenario())


def test_completion_maps_tool_calls_and_usage(settings: Settings) -> None:
    call = SimpleNamespace(
        model_dump=lambda include: {
            "id": "c1",
            "type": "function",
            "function": {"name": "search_teas", "arguments": "{}"},
        }
    )
    model, completions = model_with(settings, [response("", [call])])
    tools = [{"type": "function", "function": {"name": "search_teas"}}]

    completion = asyncio.run(
        model.complete(agent="sommelier", messages=[{"role": "user", "content": "hi"}], tools=tools)
    )

    assert completion.message["tool_calls"][0]["function"]["name"] == "search_teas"
    assert (completion.input_tokens, completion.output_tokens) == (11, 3)
    assert completions.requests[0]["tool_choice"] == "auto"
    assert completions.requests[0]["temperature"] == 0


def test_rate_limit_is_retried(settings: Settings) -> None:
    model, completions = model_with(
        settings, [api_error(openai.RateLimitError, 429, "0.5"), response("second")]
    )

    completion = asyncio.run(model.complete(agent="operator", messages=[], json_mode=True))

    assert completion.message["content"] == "second"
    assert len(completions.requests) == 2
    assert completions.requests[0]["response_format"] == {"type": "json_object"}


def test_exhausted_retries_report_the_reason(settings: Settings) -> None:
    model, _ = model_with(
        settings,
        [api_error(openai.RateLimitError, 429, "0.5"), api_error(openai.RateLimitError, 429, "7")],
    )

    with pytest.raises(LLMUnavailableError) as error:
        asyncio.run(model.complete(agent="operator", messages=[]))

    assert error.value.reason == "rate_limited"
    assert error.value.retry_after_seconds == 7


def test_client_errors_are_not_retried(settings: Settings) -> None:
    model, completions = model_with(settings, [api_error(openai.BadRequestError, 400)])

    with pytest.raises(LLMUnavailableError) as error:
        asyncio.run(model.complete(agent="operator", messages=[]))

    assert error.value.reason == "rejected"
    assert len(completions.requests) == 1


def test_timeout_is_retried_within_the_budget(settings: Settings) -> None:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    model, completions = model_with(
        settings, [openai.APITimeoutError(request=request), response("after a hang")]
    )

    completion = asyncio.run(model.complete(agent="operator", messages=[]))

    assert completion.message["content"] == "after a hang"
    assert len(completions.requests) == 2


def test_repeated_timeouts_are_reported(settings: Settings) -> None:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    model, completions = model_with(
        settings, [openai.APITimeoutError(request=request), openai.APITimeoutError(request=request)]
    )

    with pytest.raises(LLMUnavailableError) as error:
        asyncio.run(model.complete(agent="operator", messages=[]))

    assert error.value.reason == "timeout"
    assert len(completions.requests) == 2


def test_missing_configuration_is_reported(clean_app_environment: None) -> None:
    model = GatewayChatModel(Settings(_env_file=None, db_password="test-only"))

    with pytest.raises(LLMUnavailableError) as error:
        asyncio.run(model.complete(agent="sommelier", messages=[]))

    assert error.value.reason == "not_configured"
