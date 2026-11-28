"""Conversations, actions awaiting approval and tea feedback in PostgreSQL.

The server keeps the history, so a client can neither forge earlier tool results
nor approve an action that the model never proposed. A turn first takes a lease
on its conversation (busy_until with a lease_token); a second turn or an approval
arriving meanwhile is refused at once, before it calls the model or runs an action.
Only the holder of the token can save, extend or release the lease, it expires on
its own if the process dies, and each save also checks the revision.
"""

import json
from datetime import datetime
from typing import Any, Literal
from uuid import UUID, uuid4

import asyncpg
from pydantic import BaseModel

from src.agents.llm import Message
from src.agents.runner import PendingAction

SCHEMA_LOCK_KEY: int = 4_242_003

SCHEMA: str = """
CREATE TABLE IF NOT EXISTS agent_conversations (
    conversation_id uuid PRIMARY KEY,
    agent text NOT NULL,
    messages jsonb NOT NULL DEFAULT '[]'::jsonb,
    revision integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS agent_actions (
    action_id uuid PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES agent_conversations ON DELETE CASCADE,
    tool text NOT NULL,
    tool_call_id text NOT NULL,
    arguments jsonb NOT NULL,
    summary text NOT NULL,
    status text NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'superseded')),
    created_at timestamptz NOT NULL DEFAULT now(),
    decided_at timestamptz
);
ALTER TABLE agent_conversations ADD COLUMN IF NOT EXISTS busy_until timestamptz;
ALTER TABLE agent_conversations ADD COLUMN IF NOT EXISTS lease_token uuid;
CREATE UNIQUE INDEX IF NOT EXISTS agent_actions_one_pending
    ON agent_actions (conversation_id) WHERE status = 'pending';
CREATE TABLE IF NOT EXISTS tea_feedback (
    feedback_id uuid PRIMARY KEY,
    conversation_id uuid REFERENCES agent_conversations ON DELETE SET NULL,
    tea_id text NOT NULL REFERENCES teas ON DELETE CASCADE,
    verdict text NOT NULL CHECK (verdict IN ('liked', 'disliked')),
    reason text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now()
);
"""

AgentName = Literal["sommelier", "operator"]
Decision = Literal["approved", "rejected", "superseded"]


class ConversationBusyError(Exception):
    """Another turn changed the conversation first."""


class Conversation(BaseModel):
    conversation_id: UUID
    agent: str
    messages: list[Message]
    revision: int
    lease_token: UUID | None = None


class StoredAction(BaseModel):
    action_id: UUID
    conversation_id: UUID
    tool: str
    tool_call_id: str
    arguments: dict[str, Any]
    summary: str
    status: str
    created_at: datetime

    def pending(self) -> PendingAction:
        return PendingAction(
            action_id=self.action_id,
            tool=self.tool,
            tool_call_id=self.tool_call_id,
            arguments=self.arguments,
            summary=self.summary,
        )


class AgentStore:
    def __init__(self, pool: asyncpg.Pool, timeout_seconds: float) -> None:
        self.pool = pool
        self.timeout_seconds = timeout_seconds

    async def ensure_schema(self) -> None:
        async with (
            self.pool.acquire(timeout=self.timeout_seconds) as connection,
            connection.transaction(),
        ):
            await connection.execute("SELECT pg_advisory_xact_lock($1)", SCHEMA_LOCK_KEY)
            await connection.execute(SCHEMA)

    async def start(self, agent: AgentName, lease_seconds: float) -> Conversation:
        conversation_id = uuid4()
        token = uuid4()
        await self.pool.execute(
            "INSERT INTO agent_conversations (conversation_id, agent, busy_until, lease_token) "
            "VALUES ($1, $2, now() + make_interval(secs => $3), $4)",
            conversation_id,
            agent,
            lease_seconds,
            token,
            timeout=self.timeout_seconds,
        )
        return Conversation(
            conversation_id=conversation_id,
            agent=agent,
            messages=[],
            revision=0,
            lease_token=token,
        )

    async def acquire(
        self, conversation_id: UUID, agent: AgentName, lease_seconds: float
    ) -> Conversation | None:
        """Lease a conversation for one turn.

        Args:
            conversation_id: UUID - conversation to continue
            agent: AgentName - the agent that owns it
            lease_seconds: float - how long the turn may hold it

        Return:
            Conversation | None: its state, None if it does not exist;
            ConversationBusyError if another turn holds it
        """
        row = await self.pool.fetchrow(
            "UPDATE agent_conversations SET busy_until = now() + make_interval(secs => $3), "
            "lease_token = $4 WHERE conversation_id = $1 AND agent = $2 "
            "AND (busy_until IS NULL OR busy_until < now()) "
            "RETURNING conversation_id, agent, messages, revision, lease_token",
            conversation_id,
            agent,
            lease_seconds,
            uuid4(),
            timeout=self.timeout_seconds,
        )
        if row is not None:
            return self.conversation(row)
        if await self.load(conversation_id, agent) is not None:
            raise ConversationBusyError
        return None

    async def release(self, conversation: Conversation) -> None:
        await self.pool.execute(
            "UPDATE agent_conversations SET busy_until = NULL, lease_token = NULL "
            "WHERE conversation_id = $1 AND lease_token = $2",
            conversation.conversation_id,
            conversation.lease_token,
            timeout=self.timeout_seconds,
        )

    async def load(self, conversation_id: UUID, agent: AgentName) -> Conversation | None:
        row = await self.pool.fetchrow(
            "SELECT conversation_id, agent, messages, revision FROM agent_conversations "
            "WHERE conversation_id = $1 AND agent = $2",
            conversation_id,
            agent,
            timeout=self.timeout_seconds,
        )
        return None if row is None else self.conversation(row)

    @staticmethod
    def conversation(row: asyncpg.Record) -> Conversation:
        return Conversation(
            conversation_id=row["conversation_id"],
            agent=row["agent"],
            messages=json.loads(row["messages"]),
            revision=row["revision"],
            lease_token=row.get("lease_token"),
        )

    async def save(
        self,
        conversation: Conversation,
        messages: list[Message],
        pending: PendingAction | None = None,
        extend_seconds: float = 0.0,
    ) -> Conversation:
        """Store a turn and the action it proposed, if any, atomically.

        The lease is not released here; the turn releases it once, when it ends.

        Args:
            conversation: Conversation - state the turn started from, with its lease token
            messages: list[Message] - full history after the turn
            pending: PendingAction | None - action that now awaits a decision
            extend_seconds: float - renew the lease for this long; a checkpoint inside a turn

        Return:
            Conversation: the stored state; ConversationBusyError if the lease or revision moved
        """
        async with (
            self.pool.acquire(timeout=self.timeout_seconds) as connection,
            connection.transaction(),
        ):
            revision = await connection.fetchval(
                "UPDATE agent_conversations SET messages = $2::jsonb, revision = revision + 1, "
                "updated_at = now(), busy_until = CASE WHEN $5 > 0 "
                "THEN now() + make_interval(secs => $5) ELSE busy_until END "
                "WHERE conversation_id = $1 AND revision = $3 "
                "AND lease_token IS NOT DISTINCT FROM $4 RETURNING revision",
                conversation.conversation_id,
                json.dumps(messages, ensure_ascii=False),
                conversation.revision,
                conversation.lease_token,
                float(extend_seconds),
            )
            if revision is None:
                raise ConversationBusyError
            if pending is not None:
                await connection.execute(
                    "INSERT INTO agent_actions (action_id, conversation_id, tool, tool_call_id, "
                    "arguments, summary, status) VALUES ($1, $2, $3, $4, $5::jsonb, $6, 'pending')",
                    pending.action_id,
                    conversation.conversation_id,
                    pending.tool,
                    pending.tool_call_id,
                    json.dumps(pending.arguments, ensure_ascii=False),
                    pending.summary,
                )
        return conversation.model_copy(update={"messages": messages, "revision": int(revision)})

    async def find_action(self, action_id: UUID) -> StoredAction | None:
        row = await self.pool.fetchrow(
            "SELECT * FROM agent_actions WHERE action_id = $1",
            action_id,
            timeout=self.timeout_seconds,
        )
        return None if row is None else self.action(row)

    async def pending_action(self, conversation_id: UUID) -> StoredAction | None:
        row = await self.pool.fetchrow(
            "SELECT * FROM agent_actions WHERE conversation_id = $1 AND status = 'pending'",
            conversation_id,
            timeout=self.timeout_seconds,
        )
        return None if row is None else self.action(row)

    async def decide(self, action_id: UUID, status: Decision) -> StoredAction | None:
        """Move a pending action to its final status exactly once.

        Args:
            action_id: UUID - action to decide
            status: Decision - approved, rejected or superseded by a new message

        Return:
            StoredAction | None: the action, or None if it was not pending any more
        """
        row = await self.pool.fetchrow(
            "UPDATE agent_actions SET status = $2, decided_at = now() "
            "WHERE action_id = $1 AND status = 'pending' RETURNING *",
            action_id,
            status,
            timeout=self.timeout_seconds,
        )
        return None if row is None else self.action(row)

    async def save_feedback(
        self, conversation_id: UUID | None, tea_id: str, verdict: str, reason: str
    ) -> UUID:
        feedback_id = uuid4()
        await self.pool.execute(
            "INSERT INTO tea_feedback (feedback_id, conversation_id, tea_id, verdict, reason) "
            "VALUES ($1, $2, $3, $4, $5)",
            feedback_id,
            conversation_id,
            tea_id,
            verdict,
            reason,
            timeout=self.timeout_seconds,
        )
        return feedback_id

    @staticmethod
    def action(row: asyncpg.Record) -> StoredAction:
        return StoredAction(**{**dict(row), "arguments": json.loads(row["arguments"])})
