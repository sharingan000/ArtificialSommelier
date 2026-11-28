import asyncio
from uuid import UUID

import pytest
from pydantic import SecretStr

from src.agents.llm import GatewayLimiter, LLMUnavailableError
from src.agents.runner import repaired
from src.agents.service import AgentService, trimmed
from src.agents.store import ConversationBusyError
from src.agents.tools import Tool, ToolResult
from src.web.settings import Settings
from tests.agent_fakes import (
    MemoryAgentStore,
    ScriptedModel,
    StaticCatalog,
    make_index,
    text,
    tool_call,
)


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("test-only"),
        agent_turn_timeout_seconds=2,
        operator_token=SecretStr("token"),
    )


class OperatorStub:
    """Operator toolbox with one confirmable action that records its runs."""

    def __init__(self) -> None:
        self.runs = 0
        self.release = asyncio.Event()
        self.release.set()

    async def replay(self, arguments: object) -> ToolResult:
        await self.release.wait()
        self.runs += 1
        return {"moved": 1}

    def tools(self) -> list[Tool]:
        from src.agents.operator import ReplayArguments

        return [
            Tool(
                "replay_dead_letters",
                "replay",
                ReplayArguments,
                self.replay,
                requires_confirmation=True,
                summary=lambda a: f"replay {a.limit}",
            )
        ]


def service_with(
    settings: Settings, model: ScriptedModel
) -> tuple[AgentService, MemoryAgentStore, OperatorStub]:
    store = MemoryAgentStore()
    operator = OperatorStub()
    service = AgentService(settings, model, store, StaticCatalog(make_index()), None)  # type: ignore[arg-type]
    service.operator_tools = operator  # type: ignore[assignment]
    return service, store, operator


def test_action_result_survives_llm_failure(settings: Settings) -> None:
    model = ScriptedModel([tool_call("replay_dead_letters", {"limit": 2}, "c1")])
    service, store, operator = service_with(settings, model)

    async def scenario() -> None:
        proposed = await service.operator(None, "replay please")
        assert proposed.pending_action is not None
        model.completions.append(LLMUnavailableError("busy", 9))
        reply = await service.decide(proposed.pending_action.action_id, True)
        assert reply.outcome == "action_done_llm_unavailable"
        assert operator.runs == 1
        stored = store.conversations[proposed.conversation_id]
        assert stored.messages[-1]["role"] == "tool"
        assert proposed.conversation_id not in store.busy
        model.completions.append(text("next answer"))
        follow_up = await service.operator(proposed.conversation_id, "and now?")
        assert follow_up.reply == "next answer"

    asyncio.run(scenario())


def test_second_turn_on_a_busy_conversation_is_refused_at_once(settings: Settings) -> None:
    model = ScriptedModel([tool_call("replay_dead_letters", {"limit": 1}, "c1"), text("done")])
    service, store, operator = service_with(settings, model)

    async def scenario() -> None:
        proposed = await service.operator(None, "replay")
        assert proposed.pending_action is not None
        operator.release.clear()
        approval = asyncio.create_task(service.decide(proposed.pending_action.action_id, True))
        await asyncio.sleep(0.05)
        with pytest.raises(ConversationBusyError):
            await service.operator(proposed.conversation_id, "meanwhile")
        operator.release.set()
        reply = await approval
        assert reply.reply == "done"
        assert operator.runs == 1

    asyncio.run(scenario())


def test_turn_deadline_releases_the_conversation(settings: Settings) -> None:
    class SlowModel(ScriptedModel):
        async def complete(self, **kwargs: object) -> object:  # type: ignore[override]
            await asyncio.sleep(10)
            return text("late")

    model = SlowModel([])
    service, store, _ = service_with(settings, model)

    async def scenario() -> None:
        with pytest.raises(LLMUnavailableError) as error:
            await service.sommelier(None, "чай", None)
        assert error.value.reason == "timeout"
        assert not store.busy

    asyncio.run(scenario())


def test_unconfigured_model_creates_no_conversation(settings: Settings) -> None:
    class Unconfigured(ScriptedModel):
        @property
        def configured(self) -> bool:
            return False

    service, store, _ = service_with(settings, Unconfigured([]))

    with pytest.raises(LLMUnavailableError):
        asyncio.run(service.sommelier(None, "чай", None))
    assert store.conversations == {}


def test_smoke_check_reports_violations(settings: Settings) -> None:
    model = ScriptedModel(
        [
            tool_call("search_teas", {"wanted": [{"descriptor": "floral"}], "limit": 3}),
            text("ok"),
        ]
    )
    service, _, _ = service_with(settings, model)

    report = asyncio.run(service.check_sommelier(1))

    assert report["cases"][0]["must_exclude"] == ["smoky"]
    assert report["cases"][0]["violations"] == ["Campfire Black"]
    assert report["failed_cases"] == 1


def test_trimming_keeps_turn_boundaries_and_the_latest_turn() -> None:
    history = []
    for turn in range(6):
        history += [
            {"role": "user", "content": f"q{turn}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{turn}",
                        "type": "function",
                        "function": {"name": "x", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{turn}", "content": "r" * 3000},
            {"role": "assistant", "content": f"a{turn}"},
        ]
    history.append({"role": "user", "content": "latest"})

    result = trimmed(history, 2000)

    assert result[0]["role"] == "user"
    assert result[-1]["content"] == "latest"
    assert all(len(str(m["content"])) < 500 for m in result if m["role"] == "tool")
    assert trimmed(history[-1:], 10) == history[-1:]


def test_repair_answers_only_abandoned_calls() -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
    broken = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "user", "content": "again"},
    ]

    fixed = repaired(broken)

    assert [m["role"] for m in fixed] == ["user", "assistant", "tool", "user"]
    assert "not_completed" in fixed[2]["content"]
    assert repaired(fixed) == fixed


def test_public_agents_leave_requests_for_the_operator() -> None:
    async def scenario() -> None:
        limiter = GatewayLimiter(
            concurrency=2, per_minute=3, max_wait_seconds=0.05, reserved_per_minute=1
        )
        for _ in range(2):
            async with limiter.slot("sommelier"):
                pass
        with pytest.raises(LLMUnavailableError):
            async with limiter.slot("sommelier"):
                pass
        async with limiter.slot("operator"):
            pass

    asyncio.run(scenario())


def test_public_agents_leave_a_concurrent_slot_for_the_operator() -> None:
    async def scenario() -> None:
        limiter = GatewayLimiter(concurrency=2, per_minute=100, max_wait_seconds=0.05)
        async with limiter.slot("sommelier"):
            with pytest.raises(LLMUnavailableError):
                async with limiter.slot("label_reader"):
                    pass
            async with limiter.slot("operator"):
                pass

    asyncio.run(scenario())


def test_conversation_ids_are_uuids(settings: Settings) -> None:
    model = ScriptedModel([text("hello")])
    service, _, _ = service_with(settings, model)

    reply = asyncio.run(service.sommelier(None, "привет", None))

    assert isinstance(reply.conversation_id, UUID)


def test_waiting_public_call_does_not_block_the_operator() -> None:
    async def scenario() -> None:
        limiter = GatewayLimiter(
            concurrency=2, per_minute=10, max_wait_seconds=120, reserved_per_minute=9
        )
        async with limiter.slot("sommelier"):
            pass

        async def public_waits() -> None:
            async with limiter.slot("sommelier"):
                pass

        waiting = asyncio.create_task(public_waits())
        await asyncio.sleep(0.05)
        async with asyncio.timeout(0.5), limiter.slot("operator"):
            pass
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    asyncio.run(scenario())
