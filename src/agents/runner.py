"""The tool-calling loop shared by both agents.

One turn sends the conversation to the model, runs the tools it asks for and
repeats until the model answers in text or the step budget runs out. A tool that
changes the system (requires_confirmation) is never run inside the loop: the turn
stops with a PendingAction, and the loop resumes only after a person approves or
rejects exactly those stored arguments.
"""

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal
from uuid import UUID, uuid4

from opentelemetry.trace import StatusCode

from src.agents.llm import ChatModel, LLMUnavailableError, Message
from src.agents.tools import Tool, ToolError, ToolResult, encode_result
from src.telemetry import telemetry
from src.web.logging import log_event

TurnOutcome = Literal["answered", "pending_action", "step_limit"]
STEP_LIMIT_NOTE: str = (
    "[service] The tool budget for this turn is exhausted. Answer the user now with the "
    "results you already have and say what you could not check."
)


def repaired(messages: list[Message]) -> list[Message]:
    """Answer tool calls that were left without a result, so the history stays valid.

    A tool call without a tool message makes OpenAI-compatible servers reject the
    whole conversation. Such a gap can only come from an interrupted turn; it gets a
    synthetic result instead of breaking every later message.

    Args:
        messages: list[Message] - stored conversation

    Return:
        list[Message]: the same messages with synthetic results inserted where missing
    """
    result: list[Message] = []
    open_calls: list[str] = []

    def close() -> None:
        for call_id in open_calls:
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": encode_result({"status": "not_completed"}),
                }
            )
        open_calls.clear()

    for message in messages:
        if message.get("role") == "tool":
            if message.get("tool_call_id") in open_calls:
                open_calls.remove(str(message.get("tool_call_id")))
            result.append(message)
            continue
        close()
        result.append(message)
        if message.get("role") == "assistant":
            open_calls.extend(str(call.get("id")) for call in message.get("tool_calls") or [])
    close()
    return result


@dataclass(frozen=True)
class PendingAction:
    action_id: UUID
    tool: str
    tool_call_id: str
    arguments: dict[str, Any]
    summary: str


@dataclass
class ToolCallRecord:
    name: str
    outcome: Literal["ok", "error", "pending"]
    duration_ms: float
    result: ToolResult | None = None


@dataclass
class TurnResult:
    reply: str
    history: list[Message]
    outcome: TurnOutcome
    pending: PendingAction | None = None
    calls: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class AgentRunner:
    def __init__(
        self,
        name: str,
        model: ChatModel,
        system_prompt: str,
        prompt_version: str,
        tools: list[Tool],
        max_steps: int,
    ) -> None:
        self.name = name
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_version = prompt_version
        self.tools = {tool.name: tool for tool in tools}
        self.schemas = [tool.schema() for tool in tools]
        self.max_steps = max_steps

    async def run(self, history: list[Message]) -> TurnResult:
        """Continue a conversation whose last message is the user's.

        Args:
            history: list[Message] - stored conversation without the system prompt

        Return:
            TurnResult: the reply, the extended history and the tools that ran
        """
        return await self.traced(list(history), [])

    async def act(
        self, pending: PendingAction, approved: bool
    ) -> tuple[Message, list[ToolCallRecord]]:
        """Run or reject a stored action without asking the model anything.

        Args:
            pending: PendingAction - the stored action, run with its stored arguments
            approved: bool - whether the person approved it

        Return:
            tuple[Message, list[ToolCallRecord]]: the tool message answering the call
        """
        calls: list[ToolCallRecord] = []
        if approved:
            tool = self.tools[pending.tool]
            arguments = tool.arguments.model_validate(pending.arguments)
            result = await self.execute(tool, arguments, calls)
        else:
            result = {"status": "rejected", "detail": "The operator rejected this action."}
            calls.append(ToolCallRecord(pending.tool, "error", 0.0, result))
        message: Message = {
            "role": "tool",
            "tool_call_id": pending.tool_call_id,
            "content": encode_result(result),
        }
        return message, calls

    async def resume(
        self, history: list[Message], pending: PendingAction, approved: bool
    ) -> TurnResult:
        """Finish a turn that stopped on an action, after a person's decision.

        Args:
            history: list[Message] - conversation ending with the tool call awaiting approval
            pending: PendingAction - the stored action, run with its stored arguments
            approved: bool - whether the person approved it

        Return:
            TurnResult: the model's account of what happened
        """
        message, calls = await self.act(pending, approved)
        return await self.traced([*history, message], calls)

    async def proceed(self, history: list[Message], calls: list[ToolCallRecord]) -> TurnResult:
        return await self.traced(list(history), list(calls))

    async def traced(self, messages: list[Message], calls: list[ToolCallRecord]) -> TurnResult:
        started = perf_counter()
        outcome = "error"
        with telemetry.tracer.start_as_current_span(
            f"agent {self.name}",
            attributes={"sommelier.agent": self.name, "agent.prompt_version": self.prompt_version},
        ) as span:
            try:
                result = await self.loop(messages, calls)
            except Exception as error:
                span.record_exception(error)
                span.set_status(StatusCode.ERROR, type(error).__name__)
                outcome = "llm_unavailable" if isinstance(error, LLMUnavailableError) else "error"
                raise
            else:
                outcome = result.outcome
                span.set_attribute("agent.steps", result.steps)
                span.set_attribute("agent.outcome", result.outcome)
                span.set_attribute("agent.tools", [call.name for call in result.calls])
                return result
            finally:
                duration = perf_counter() - started
                telemetry.agents.agent_turns.add(1, {"agent": self.name, "outcome": outcome})
                telemetry.agents.agent_turn_duration.record(duration, {"agent": self.name})
                log_event(
                    "agent_turn_finished",
                    level=logging.INFO if outcome != "error" else logging.ERROR,
                    agent=self.name,
                    prompt_version=self.prompt_version,
                    outcome=outcome,
                    tools=[call.name for call in calls],
                    duration_ms=round(duration * 1000, 3),
                )

    async def loop(self, messages: list[Message], calls: list[ToolCallRecord]) -> TurnResult:
        """Alternate model calls and tool runs until a text answer, an action or the step limit.

        Args:
            messages: list[Message] - history without the system prompt, extended in place
            calls: list[ToolCallRecord] - tool runs of this turn, extended in place

        Return:
            TurnResult: the reply, the history after the turn and token usage
        """
        messages[:] = repaired(messages)
        system: Message = {"role": "system", "content": self.system_prompt}
        input_tokens = output_tokens = 0
        for step in range(1, self.max_steps + 1):
            completion = await self.model.complete(
                agent=self.name, messages=[system, *messages], tools=self.schemas
            )
            input_tokens += completion.input_tokens
            output_tokens += completion.output_tokens
            messages.append(completion.message)
            tool_calls = completion.message.get("tool_calls") or []
            if not tool_calls:
                return TurnResult(
                    reply=str(completion.message.get("content") or ""),
                    history=messages,
                    outcome="answered",
                    calls=calls,
                    steps=step,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            pending = await self.handle_calls(tool_calls, messages, calls)
            if pending is not None:
                return TurnResult(
                    reply=str(completion.message.get("content") or ""),
                    history=messages,
                    outcome="pending_action",
                    pending=pending,
                    calls=calls,
                    steps=step,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
        completion = await self.model.complete(
            agent=self.name,
            messages=[system, *messages, {"role": "user", "content": STEP_LIMIT_NOTE}],
        )
        messages.append(completion.message)
        return TurnResult(
            reply=str(completion.message.get("content") or ""),
            history=messages,
            outcome="step_limit",
            calls=calls,
            steps=self.max_steps + 1,
            input_tokens=input_tokens + completion.input_tokens,
            output_tokens=output_tokens + completion.output_tokens,
        )

    async def handle_calls(
        self,
        tool_calls: list[dict[str, Any]],
        messages: list[Message],
        calls: list[ToolCallRecord],
    ) -> PendingAction | None:
        """Answer every tool call of one assistant message, holding back an action.

        Args:
            tool_calls: list[dict[str, Any]] - calls from the assistant message
            messages: list[Message] - history that receives the tool results
            calls: list[ToolCallRecord] - tool runs of this turn

        Return:
            PendingAction | None: the first action awaiting approval, if any
        """
        pending: PendingAction | None = None
        for call in tool_calls:
            call_id = str(call.get("id") or "")
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            tool = self.tools.get(name)
            result: ToolResult
            if tool is None:
                result = {"error": f"unknown tool {name!r}; use only the listed tools"}
                calls.append(ToolCallRecord(name or "unknown", "error", 0.0, result))
                self.count(name or "unknown", "unknown_tool")
            else:
                try:
                    arguments = tool.parse(str(function.get("arguments") or "{}"))
                except ToolError as error:
                    result = {"error": str(error)}
                    calls.append(ToolCallRecord(name, "error", 0.0, result))
                    self.count(name, "invalid_arguments")
                else:
                    if tool.requires_confirmation:
                        if pending is None:
                            pending = PendingAction(
                                action_id=uuid4(),
                                tool=name,
                                tool_call_id=call_id,
                                arguments=arguments.model_dump(mode="json"),
                                summary=tool.describe(arguments),
                            )
                            calls.append(ToolCallRecord(name, "pending", 0.0))
                            self.count(name, "pending")
                            continue
                        result = {"error": "only one action can await confirmation at a time"}
                        calls.append(ToolCallRecord(name, "error", 0.0, result))
                    else:
                        result = await self.execute(tool, arguments, calls)
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": encode_result(result)}
            )
        return pending

    async def execute(self, tool: Tool, arguments: Any, calls: list[ToolCallRecord]) -> ToolResult:
        started = perf_counter()
        with telemetry.tracer.start_as_current_span(
            f"tool {tool.name}", attributes={"sommelier.agent": self.name, "tool.name": tool.name}
        ) as span:
            try:
                result = await tool.handler(arguments)
                outcome: Literal["ok", "error"] = "ok"
            except ToolError as error:
                result = {"error": str(error)}
                outcome = "error"
                span.set_status(StatusCode.ERROR, "tool_error")
            except Exception as error:
                span.record_exception(error)
                span.set_status(StatusCode.ERROR, type(error).__name__)
                log_event(
                    "tool_call_failed",
                    level=logging.ERROR,
                    exc_info=True,
                    agent=self.name,
                    tool=tool.name,
                )
                result = {"error": f"tool failed with {type(error).__name__}; try another way"}
                outcome = "error"
        duration_ms = round((perf_counter() - started) * 1000, 3)
        calls.append(ToolCallRecord(tool.name, outcome, duration_ms, result))
        self.count(tool.name, outcome)
        return result

    def count(self, tool: str, outcome: str) -> None:
        telemetry.agents.tool_calls.add(1, {"agent": self.name, "tool": tool, "outcome": outcome})
