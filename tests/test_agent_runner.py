import asyncio
import json

from pydantic import BaseModel, Field

from src.agents.llm import LLMUnavailableError
from src.agents.runner import AgentRunner
from src.agents.tools import Tool, ToolError, ToolResult, inline_schema
from tests.agent_fakes import ScriptedModel, text, tool_call


class EchoArguments(BaseModel):
    value: int = Field(ge=0)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    async def echo(self, arguments: EchoArguments) -> ToolResult:
        self.calls.append(arguments.value)
        if arguments.value == 13:
            raise ToolError("thirteen is unlucky")
        if arguments.value == 99:
            raise RuntimeError("database exploded")
        return {"echo": arguments.value}


def runner(model: ScriptedModel, recorder: Recorder, max_steps: int = 4) -> AgentRunner:
    return AgentRunner(
        name="test",
        model=model,
        system_prompt="system",
        prompt_version="test-1",
        tools=[
            Tool("echo", "Echo a number", EchoArguments, recorder.echo),
            Tool(
                "dangerous",
                "Needs approval",
                EchoArguments,
                recorder.echo,
                requires_confirmation=True,
                summary=lambda a: f"do {a.value}",
            ),
        ],
        max_steps=max_steps,
    )


def tool_messages(history: list[dict[str, object]]) -> list[dict[str, object]]:
    return [json.loads(str(m["content"])) for m in history if m["role"] == "tool"]


def test_tool_result_is_fed_back_until_text_answer() -> None:
    model = ScriptedModel([tool_call("echo", {"value": 4}), text("done")])
    recorder = Recorder()

    result = asyncio.run(runner(model, recorder).run([{"role": "user", "content": "go"}]))

    assert result.reply == "done"
    assert result.outcome == "answered"
    assert recorder.calls == [4]
    assert tool_messages(result.history) == [{"echo": 4}]
    assert model.requests[0]["messages"][0] == {"role": "system", "content": "system"}
    assert (result.input_tokens, result.output_tokens) == (20, 10)


def test_invalid_and_unknown_calls_return_errors_to_the_model() -> None:
    model = ScriptedModel(
        [
            tool_call("echo", {"value": -1}, "a"),
            tool_call("missing", {}, "b"),
            tool_call("echo", "{not json", "c"),
            text("recovered"),
        ]
    )
    recorder = Recorder()

    result = asyncio.run(runner(model, recorder).run([{"role": "user", "content": "go"}]))

    errors = [message["error"] for message in tool_messages(result.history)]
    assert "value" in errors[0]
    assert "unknown tool" in errors[1]
    assert "not valid JSON" in errors[2]
    assert recorder.calls == []
    assert result.reply == "recovered"


def test_tool_failures_are_reported_not_raised() -> None:
    model = ScriptedModel(
        [tool_call("echo", {"value": 13}, "a"), tool_call("echo", {"value": 99}, "b"), text("ok")]
    )

    result = asyncio.run(runner(model, Recorder()).run([{"role": "user", "content": "go"}]))

    errors = [message["error"] for message in tool_messages(result.history)]
    assert errors[0] == "thirteen is unlucky"
    assert "RuntimeError" in errors[1]
    assert [call.outcome for call in result.calls] == ["error", "error"]


def test_action_waits_for_approval_and_runs_stored_arguments() -> None:
    recorder = Recorder()
    model = ScriptedModel([tool_call("dangerous", {"value": 7}), text("approved and done")])
    agent = runner(model, recorder)

    proposed = asyncio.run(agent.run([{"role": "user", "content": "do it"}]))

    assert proposed.outcome == "pending_action"
    assert proposed.pending is not None
    assert proposed.pending.summary == "do 7"
    assert recorder.calls == []

    finished = asyncio.run(agent.resume(proposed.history, proposed.pending, approved=True))

    assert recorder.calls == [7]
    assert finished.reply == "approved and done"
    assert tool_messages(finished.history)[-1] == {"echo": 7}


def test_rejected_action_is_not_run() -> None:
    recorder = Recorder()
    model = ScriptedModel([tool_call("dangerous", {"value": 7}), text("understood")])
    agent = runner(model, recorder)
    proposed = asyncio.run(agent.run([{"role": "user", "content": "do it"}]))
    assert proposed.pending is not None

    finished = asyncio.run(agent.resume(proposed.history, proposed.pending, approved=False))

    assert recorder.calls == []
    assert tool_messages(finished.history)[-1]["status"] == "rejected"


def test_step_limit_forces_a_final_answer() -> None:
    model = ScriptedModel(
        [tool_call("echo", {"value": 1}), tool_call("echo", {"value": 2}), text("partial answer")]
    )

    result = asyncio.run(
        runner(model, Recorder(), max_steps=2).run([{"role": "user", "content": "x"}])
    )

    assert result.outcome == "step_limit"
    assert result.reply == "partial answer"
    assert model.requests[-1]["tools"] is None


def test_llm_failure_propagates() -> None:
    model = ScriptedModel([LLMUnavailableError("busy", 4)])

    try:
        asyncio.run(runner(model, Recorder()).run([{"role": "user", "content": "x"}]))
    except LLMUnavailableError as error:
        assert error.retry_after_seconds == 4
    else:
        raise AssertionError("expected LLMUnavailableError")


def test_schema_inlines_references_and_drops_titles() -> None:
    class Inner(BaseModel):
        name: str

    class Outer(BaseModel):
        items: list[Inner]

    schema = inline_schema(Outer.model_json_schema())

    assert "$defs" not in schema
    assert "title" not in json.dumps(schema)
    assert schema["properties"]["items"]["items"]["properties"]["name"]["type"] == "string"
