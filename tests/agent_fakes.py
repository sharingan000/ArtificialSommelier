import json
from typing import Any
from uuid import UUID, uuid4

from src.agents.llm import Completion, LLMUnavailableError, Message
from src.agents.runner import PendingAction
from src.agents.store import AgentName, Conversation, ConversationBusyError, Decision, StoredAction
from src.recommend.ranking import CatalogIndex, IndexedTea, TeaCard

Profile = tuple[str, str, str, set[str], bool]
PROFILES: dict[str, Profile] = {
    "shop-a:osmanthus-oolong": ("Osmanthus Oolong", "shop-a", "oolong", {"osmanthus", "sweet"}, 1),
    "shop-b:jasmine-green": ("Jasmine Green", "shop-b", "green", {"jasmine", "fresh"}, 1),
    "shop-c:floral-white": ("Floral White Peony", "shop-c", "white", {"floral", "honey"}, 1),
    "shop-a:smoky-lapsang": ("Lapsang Souchong", "shop-a", "black", {"smoky", "pine"}, 1),
    "shop-b:campfire-black": ("Campfire Black", "shop-b", "black", {"campfire", "floral"}, 1),
    "shop-c:ripe-cake": ("Ripe Puerh Cake", "shop-c", "puerh_ripe", {"earthy", "chocolate"}, 1),
    "shop-d:raw-cake": ("Raw Puerh Cake", "shop-d", "puerh_raw", {"bitter", "floral"}, 0),
    "shop-a:earl-grey": ("Earl Grey", "shop-a", "black", {"bergamot"}, 1),
    "shop-a:earl-grey-tin": ("Earl Grey, Tin of 20", "shop-a", "black", {"bergamot"}, 1),
    "shop-a:earl-grey-cream": ("Cream Earl Grey", "shop-a", "black", {"bergamot", "creamy"}, 1),
    "shop-e:bergamot-oolong": ("Bergamot Oolong", "shop-e", "oolong", {"bergamot"}, 1),
    "shop-e:plain": ("Plain Tea", "shop-e", "green", set(), 1),
}


def make_index(version: str = "5") -> CatalogIndex:
    teas = [
        IndexedTea(
            card=TeaCard(
                tea_id=tea_id,
                name=name,
                brand=None,
                category=category,
                vendor_site=shop,
                price=10.0,
                price_currency="USD",
                grams=50.0,
                in_stock=bool(in_stock),
                source_url=f"https://{shop}.example/{tea_id}",
            ),
            descriptors=frozenset(descriptors),
            description=f"{name} with {', '.join(sorted(descriptors))} notes.",
        )
        for tea_id, (name, shop, category, descriptors, in_stock) in PROFILES.items()
    ]
    return CatalogIndex(teas, version)


def text(content: str) -> Completion:
    return Completion({"role": "assistant", "content": content}, "stop", 10, 5)


def tool_call(name: str, arguments: dict[str, Any] | str, call_id: str = "call-1") -> Completion:
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return Completion(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": payload},
                }
            ],
        },
        "tool_calls",
        10,
        5,
    )


def assert_valid_protocol(messages: list[Message]) -> None:
    """Fail like an OpenAI-compatible server when a tool call has no result."""
    open_calls: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "tool":
            assert message.get("tool_call_id") in open_calls, "tool result without a call"
            open_calls.discard(str(message.get("tool_call_id")))
            continue
        assert not open_calls, f"unanswered tool calls before {role}: {open_calls}"
        if role == "assistant":
            open_calls = {str(call["id"]) for call in message.get("tool_calls") or []}
    assert not open_calls or messages[-1].get("role") == "assistant", "unanswered tool calls"


class ScriptedModel:
    """Chat model that replays prepared completions and records what it was sent."""

    def __init__(self, completions: list[Completion | Exception]) -> None:
        self.completions = list(completions)
        self.requests: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "scripted"

    @property
    def configured(self) -> bool:
        return True

    async def complete(
        self,
        *,
        agent: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int = 1500,
    ) -> Completion:
        assert_valid_protocol(messages)
        self.requests.append(
            {"agent": agent, "messages": messages, "tools": tools, "json_mode": json_mode}
        )
        if not self.completions:
            raise LLMUnavailableError("busy", 3)
        completion = self.completions.pop(0)
        if isinstance(completion, Exception):
            raise completion
        return completion


class MemoryAgentStore:
    """In-memory stand-in for AgentStore with the same revision and decision rules."""

    def __init__(self) -> None:
        self.conversations: dict[UUID, Conversation] = {}
        self.actions: dict[UUID, StoredAction] = {}
        self.feedback: list[tuple[UUID | None, str, str, str]] = []
        self.busy: set[UUID] = set()

    async def ensure_schema(self) -> None:
        return None

    async def start(self, agent: AgentName, lease_seconds: float) -> Conversation:
        conversation = Conversation(
            conversation_id=uuid4(), agent=agent, messages=[], revision=0, lease_token=uuid4()
        )
        self.conversations[conversation.conversation_id] = conversation
        self.busy.add(conversation.conversation_id)
        return conversation.model_copy(deep=True)

    async def acquire(
        self, conversation_id: UUID, agent: AgentName, lease_seconds: float
    ) -> Conversation | None:
        conversation = await self.load(conversation_id, agent)
        if conversation is None:
            return None
        if conversation_id in self.busy:
            raise ConversationBusyError
        self.busy.add(conversation_id)
        token = uuid4()
        self.conversations[conversation_id] = self.conversations[conversation_id].model_copy(
            update={"lease_token": token}
        )
        return conversation.model_copy(update={"lease_token": token})

    async def release(self, conversation: Conversation) -> None:
        current = self.conversations[conversation.conversation_id]
        if current.lease_token == conversation.lease_token:
            self.busy.discard(conversation.conversation_id)
            self.conversations[conversation.conversation_id] = current.model_copy(
                update={"lease_token": None}
            )

    async def find_action(self, action_id: UUID) -> StoredAction | None:
        return self.actions.get(action_id)

    async def load(self, conversation_id: UUID, agent: AgentName) -> Conversation | None:
        conversation = self.conversations.get(conversation_id)
        if conversation is None or conversation.agent != agent:
            return None
        return conversation.model_copy(deep=True)

    async def save(
        self,
        conversation: Conversation,
        messages: list[Message],
        pending: PendingAction | None = None,
        extend_seconds: float = 0.0,
    ) -> Conversation:
        current = self.conversations[conversation.conversation_id]
        if current.revision != conversation.revision:
            raise ConversationBusyError
        if current.lease_token != conversation.lease_token:
            raise ConversationBusyError
        stored = current.model_copy(
            update={"messages": list(messages), "revision": current.revision + 1}
        )
        self.conversations[conversation.conversation_id] = stored
        if pending is not None:
            self.actions[pending.action_id] = StoredAction(
                action_id=pending.action_id,
                conversation_id=conversation.conversation_id,
                tool=pending.tool,
                tool_call_id=pending.tool_call_id,
                arguments=pending.arguments,
                summary=pending.summary,
                status="pending",
                created_at="2026-11-28T00:00:00Z",  # type: ignore[arg-type]
            )
        return stored.model_copy(deep=True)

    async def pending_action(self, conversation_id: UUID) -> StoredAction | None:
        return next(
            (
                action
                for action in self.actions.values()
                if action.conversation_id == conversation_id and action.status == "pending"
            ),
            None,
        )

    async def decide(self, action_id: UUID, status: Decision) -> StoredAction | None:
        action = self.actions.get(action_id)
        if action is None or action.status != "pending":
            return None
        self.actions[action_id] = action.model_copy(update={"status": status})
        return self.actions[action_id]

    async def save_feedback(
        self, conversation_id: UUID | None, tea_id: str, verdict: str, reason: str
    ) -> UUID:
        self.feedback.append((conversation_id, tea_id, verdict, reason))
        return uuid4()


class StaticCatalog:
    def __init__(self, index: CatalogIndex | None) -> None:
        self.index = index
        self.retry_seconds = 30.0

    async def get(self) -> CatalogIndex | None:
        return self.index
