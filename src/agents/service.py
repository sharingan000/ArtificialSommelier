"""Conversation turns for both agents: history, photos, approvals and persistence."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from src.agents.label_reader import LabelReader, LabelReading, validate_image
from src.agents.llm import ChatModel, LLMUnavailableError, Message
from src.agents.operator import OPERATOR_PROMPT_VERSION, OperatorTools, build_operator
from src.agents.runner import PendingAction, ToolCallRecord, TurnResult
from src.agents.sommelier import SommelierTools, build_sommelier
from src.agents.store import AgentName, AgentStore, Conversation
from src.agents.tools import ToolResult, encode_result
from src.recommend.catalog import CatalogProvider
from src.recommend.ranking import CatalogIndex
from src.web.settings import Settings

RANKING_TOOLS: frozenset[str] = frozenset({"search_teas", "find_similar"})
TOOL_KEEP: int = 400
LEASE_MARGIN_SECONDS: float = 30.0
SMOKE_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("что-нибудь цветочное и сладкое, но точно без дыма", ("smoky",)),
    ("ягодный чай, только гибискус исключите полностью", ("hibiscus",)),
    ("пряный чай, но никакого имбиря", ("ginger",)),
    ("сладкий фруктовый чай, цитрусовых не надо совсем", ("citrus",)),
    ("шу пуэр, землистый, без камфоры", ("camphor",)),
)


class ServiceUnavailableError(Exception):
    def __init__(self, reason: str, retry_after_seconds: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after_seconds = retry_after_seconds


class ConversationNotFoundError(Exception):
    """The conversation does not exist or belongs to the other agent."""


class ActionNotPendingError(Exception):
    """The action was already decided or never existed."""


class ActionView(BaseModel):
    action_id: UUID
    tool: str
    summary: str


class ToolCallView(BaseModel):
    name: str
    outcome: str
    duration_ms: float


class AgentReply(BaseModel):
    conversation_id: UUID
    reply: str
    outcome: str
    teas: list[dict[str, Any]] = []
    photo: LabelReading | None = None
    pending_action: ActionView | None = None
    tools: list[ToolCallView] = []
    prompt_version: str
    model: str


def tool_message(call_id: str, result: ToolResult) -> Message:
    return {"role": "tool", "tool_call_id": call_id, "content": encode_result(result)}


def message_size(message: Message) -> int:
    return len(json.dumps(message, ensure_ascii=False))


def trimmed(messages: list[Message], budget_chars: int) -> list[Message]:
    """Fit a conversation into a character budget without breaking tool call pairs.

    Tool results of earlier turns are shortened first, since the model has already
    summarised them in its answers. Whole early turns are then dropped, always at a
    user message, and the latest turn is always kept.

    Args:
        messages: list[Message] - conversation ending with the new user message
        budget_chars: int - approximate size limit of the serialised history

    Return:
        list[Message]: the conversation to send and store
    """
    user_positions = [i for i, message in enumerate(messages) if message.get("role") == "user"]
    last_user = user_positions[-1] if user_positions else 0
    shortened: list[Message] = []
    for position, message in enumerate(messages):
        content = str(message.get("content") or "")
        if message.get("role") == "tool" and position < last_user and len(content) > TOOL_KEEP:
            message = {**message, "content": content[:TOOL_KEEP] + " ...[shortened]"}
        shortened.append(message)
    total = sum(message_size(message) for message in shortened)
    start = 0
    for position in user_positions:
        if total <= budget_chars or position == last_user:
            break
        if position > start:
            total -= sum(message_size(message) for message in shortened[start:position])
            start = position
    if total > budget_chars and last_user > start:
        start = last_user
    return shortened[start:]


def last_teas(result: TurnResult) -> list[dict[str, Any]]:
    for call in reversed(result.calls):
        if call.name in RANKING_TOOLS and call.outcome == "ok" and call.result:
            teas: list[dict[str, Any]] = call.result.get("teas", [])
            return teas
    return []


class AgentService:
    def __init__(
        self,
        settings: Settings,
        model: ChatModel,
        store: AgentStore,
        catalog: CatalogProvider,
        operator_tools: OperatorTools | None,
    ) -> None:
        self.settings = settings
        self.model = model
        self.store = store
        self.catalog = catalog
        self.operator_tools = operator_tools
        self.reader = LabelReader(model)

    async def index(self) -> CatalogIndex:
        index = await self.catalog.get()
        if index is None:
            raise ServiceUnavailableError("catalog_not_indexed", int(self.catalog.retry_seconds))
        return index

    @asynccontextmanager
    async def leased(
        self, conversation_id: UUID | None, agent: AgentName
    ) -> AsyncIterator[Conversation]:
        """Hold a conversation for one turn and release it whatever happens."""
        lease = self.lease_seconds()
        if conversation_id is None:
            conversation = await self.store.start(agent, lease)
        else:
            found = await self.store.acquire(conversation_id, agent, lease)
            if found is None:
                raise ConversationNotFoundError
            conversation = found
        try:
            yield conversation
        finally:
            await self.store.release(conversation)

    @asynccontextmanager
    async def deadline(self) -> AsyncIterator[None]:
        scope = asyncio.timeout(self.settings.agent_turn_timeout_seconds)
        try:
            async with scope:
                yield
        except TimeoutError as error:
            if scope.expired():
                raise LLMUnavailableError("timeout", 10) from error
            raise

    def lease_seconds(self) -> float:
        return self.settings.agent_turn_timeout_seconds + LEASE_MARGIN_SECONDS

    def require_model(self) -> None:
        if not self.model.configured:
            raise LLMUnavailableError("not_configured", 0)

    def sommelier_tools(self, conversation_id: UUID | None) -> SommelierTools:
        async def save(tea_id: str, verdict: str, reason: str) -> UUID:
            return await self.store.save_feedback(conversation_id, tea_id, verdict, reason)

        return SommelierTools(self.index, save)

    async def sommelier(
        self, conversation_id: UUID | None, text: str, image: str | None
    ) -> AgentReply:
        """Answer one user message, reading an attached package photo first.

        Args:
            conversation_id: UUID | None - existing conversation or None to start one
            text: str - the user's message
            image: str | None - optional image data URL

        Return:
            AgentReply: reply, recommended teas and what was read from the photo
        """
        self.require_model()
        index = await self.index()
        image_url = validate_image(image) if image else None
        async with self.leased(conversation_id, "sommelier") as conversation, self.deadline():
            reading: LabelReading | None = None
            content = text
            if image_url is not None:
                reading = await self.reader.read(image_url, index)
                content = f"{text}\n\n[photo] {reading.model_dump_json()}"
            runner = build_sommelier(
                self.model,
                self.sommelier_tools(conversation.conversation_id),
                index,
                self.settings.agent_max_steps,
            )
            history = trimmed(
                [*conversation.messages, {"role": "user", "content": content}],
                self.settings.agent_history_chars,
            )
            result = await runner.run(history)
            await self.store.save(conversation, result.history)
        return self.reply(conversation.conversation_id, result, runner.prompt_version, reading)

    async def check_sommelier(self, cases: int) -> ToolResult:
        """Run the sommelier on fixed requests and verify hard exclusions in its picks.

        Args:
            cases: int - how many smoke cases to run

        Return:
            ToolResult: per case the teas returned, violations and the exclusions it used
        """
        index = await self.index()
        reports: list[dict[str, Any]] = []
        for query, excluded in SMOKE_CASES[:cases]:
            runner = build_sommelier(
                self.model, self.sommelier_tools(None), index, self.settings.agent_max_steps
            )
            result = await runner.run([{"role": "user", "content": query}])
            teas = last_teas(result)
            violations = [
                tea["name"] for tea in teas if index.is_excluded(tea["tea_id"], list(excluded))
            ]
            reports.append(
                {
                    "query": query,
                    "must_exclude": list(excluded),
                    "teas_returned": len(teas),
                    "violations": violations,
                    "tools": [call.name for call in result.calls],
                }
            )
        failed = sum(1 for report in reports if report["violations"] or not report["teas_returned"])
        return {
            "cases": reports,
            "failed_cases": failed,
            "profile_model_version": index.model_version,
        }

    def operator_runner_tools(self) -> OperatorTools:
        if self.operator_tools is None:
            raise ServiceUnavailableError("operator_disabled", 60)
        return self.operator_tools

    async def operator(self, conversation_id: UUID | None, text: str) -> AgentReply:
        """Answer an operator question; a new message supersedes an undecided action.

        Args:
            conversation_id: UUID | None - existing conversation or None to start one
            text: str - the operator's message

        Return:
            AgentReply: reply and, if proposed, the action awaiting approval
        """
        tools = self.operator_runner_tools()
        self.require_model()
        async with self.leased(conversation_id, "operator") as conversation:
            messages = list(conversation.messages)
            stale = await self.store.pending_action(conversation.conversation_id)
            if stale is not None and await self.store.decide(stale.action_id, "superseded"):
                messages.append(
                    tool_message(
                        stale.tool_call_id,
                        {"status": "superseded", "detail": "not approved before the next message"},
                    )
                )
                conversation = await self.store.save(
                    conversation, messages, extend_seconds=self.lease_seconds()
                )
            runner = build_operator(self.model, tools, self.settings)
            history = trimmed(
                [*messages, {"role": "user", "content": text}], self.settings.agent_history_chars
            )
            async with self.deadline():
                result = await runner.run(history)
            await self.store.save(conversation, result.history, result.pending)
        return self.reply(conversation.conversation_id, result, runner.prompt_version)

    async def decide(self, action_id: UUID, approved: bool) -> AgentReply:
        """Run or reject a proposed action, store its result, then let the agent explain it.

        The result is saved before the model is asked to explain it. If the model is
        unavailable at that point, the reply reports the stored result directly, and
        the conversation stays valid for the next message.

        Args:
            action_id: UUID - action proposed earlier in an operator conversation
            approved: bool - the person's decision

        Return:
            AgentReply: the agent's account of the result
        """
        tools = self.operator_runner_tools()
        proposed = await self.store.find_action(action_id)
        if proposed is None or proposed.status != "pending":
            raise ActionNotPendingError
        async with self.leased(proposed.conversation_id, "operator") as conversation:
            action = await self.store.decide(action_id, "approved" if approved else "rejected")
            if action is None:
                raise ActionNotPendingError
            runner = build_operator(self.model, tools, self.settings)
            calls: list[ToolCallRecord] = []
            try:
                async with self.deadline():
                    message, calls = await runner.act(action.pending(), approved)
            except LLMUnavailableError:
                message = tool_message(
                    action.tool_call_id,
                    {"status": "timeout", "detail": "the action did not finish in time"},
                )
            history = [*conversation.messages, message]
            conversation = await self.store.save(
                conversation, history, extend_seconds=self.lease_seconds()
            )
            try:
                async with self.deadline():
                    result = await runner.proceed(history, calls)
            except LLMUnavailableError:
                return self.unexplained(
                    conversation.conversation_id, action.summary, message, calls, approved
                )
            await self.store.save(conversation, result.history, result.pending)
        return self.reply(conversation.conversation_id, result, runner.prompt_version)

    def unexplained(
        self,
        conversation_id: UUID,
        summary: str,
        message: Message,
        calls: list[ToolCallRecord],
        approved: bool,
    ) -> AgentReply:
        verdict = "выполнено" if approved else "отклонено"
        return AgentReply(
            conversation_id=conversation_id,
            reply=(
                f"Действие «{summary}» {verdict}, но языковая модель сейчас недоступна, "
                f"поэтому без пояснений. Результат: {str(message['content'])[:600]}"
            ),
            outcome="action_done_llm_unavailable",
            tools=[
                ToolCallView(name=call.name, outcome=call.outcome, duration_ms=call.duration_ms)
                for call in calls
            ],
            prompt_version=OPERATOR_PROMPT_VERSION,
            model=self.model.model_name,
        )

    def reply(
        self,
        conversation_id: UUID,
        result: TurnResult,
        prompt_version: str,
        reading: LabelReading | None = None,
    ) -> AgentReply:
        pending: PendingAction | None = result.pending
        return AgentReply(
            conversation_id=conversation_id,
            reply=result.reply,
            outcome=result.outcome,
            teas=last_teas(result),
            photo=reading,
            pending_action=(
                ActionView(action_id=pending.action_id, tool=pending.tool, summary=pending.summary)
                if pending is not None
                else None
            ),
            tools=[
                ToolCallView(name=call.name, outcome=call.outcome, duration_ms=call.duration_ms)
                for call in result.calls
            ],
            prompt_version=prompt_version,
            model=self.model.model_name,
        )
