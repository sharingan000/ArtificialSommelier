import asyncio
from collections.abc import Awaitable, Callable
from uuid import uuid4

import asyncpg
import pytest

from src.agents.runner import PendingAction
from src.agents.store import AgentStore, ConversationBusyError
from src.pipeline.storage import close_pool, create_pool
from src.recommend.catalog import CatalogProvider, CatalogStore, ProfileRow
from src.recommend.ranking import TeaCard
from src.web.settings import Settings

pytestmark = pytest.mark.integration


def card(tea_id: str, name: str) -> TeaCard:
    return TeaCard(
        tea_id=tea_id,
        name=name,
        brand=None,
        category="oolong",
        vendor_site="it.example",
        price=None,
        price_currency=None,
        grams=None,
        in_stock=True,
        source_url=f"https://it.example/{tea_id}",
    )


def with_stores(
    scenario: Callable[[asyncpg.Pool, CatalogStore, AgentStore], Awaitable[None]],
) -> None:
    async def run() -> None:
        settings = Settings()
        pool = await create_pool(settings)
        try:
            catalog = CatalogStore(pool, settings.db_timeout_seconds)
            agents = AgentStore(pool, settings.db_timeout_seconds)
            await catalog.ensure_schema()
            await agents.ensure_schema()
            await scenario(pool, catalog, agents)
        finally:
            await close_pool(pool, settings.db_timeout_seconds)

    asyncio.run(run())


def test_profiles_are_versioned_and_loaded_by_version() -> None:
    model = f"it-model-{uuid4().hex[:8]}"
    first, second = f"it:{uuid4().hex}", f"it:{uuid4().hex}"

    async def scenario(pool: asyncpg.Pool, catalog: CatalogStore, agents: AgentStore) -> None:
        teas = [card(first, "Osmanthus Oolong"), card(second, "Milk Oolong")]
        try:
            await catalog.save(
                teas,
                {first: "osmanthus", second: "milky"},
                [ProfileRow(first, {"osmanthus": 1.0}), ProfileRow(second, {"milky": 1.0})],
                model,
                "5",
            )
            await catalog.save(teas, {}, [ProfileRow(first, {"floral": 1.0})], model, "6")
            assert await catalog.latest_version(model) == "6"
            older = await catalog.load_index(model, "5")
            assert older.by_id[first].descriptors == frozenset({"osmanthus"})
            assert older.by_id[second].description == "milky"
            provider = CatalogProvider(catalog, model, "5")
            loaded = await provider.get()
            assert loaded is not None and loaded.model_version == "5"
            assert await provider.get() is loaded
            assert (await catalog.load_index(f"{model}-missing")).teas == []
        finally:
            await pool.execute("DELETE FROM teas WHERE tea_id = ANY($1::text[])", [first, second])

    with_stores(scenario)


def test_leases_are_exclusive_owned_and_expire() -> None:
    async def scenario(pool: asyncpg.Pool, catalog: CatalogStore, agents: AgentStore) -> None:
        first = await agents.start("sommelier", 30)
        try:
            with pytest.raises(ConversationBusyError):
                await agents.acquire(first.conversation_id, "sommelier", 30)
            await agents.release(first)
            results = await asyncio.gather(
                *(agents.acquire(first.conversation_id, "sommelier", 30) for _ in range(10)),
                return_exceptions=True,
            )
            holders = [r for r in results if not isinstance(r, Exception)]
            assert len(holders) == 1
            holder = holders[0]
            assert holder is not None
            await agents.release(first)
            with pytest.raises(ConversationBusyError):
                await agents.acquire(first.conversation_id, "sommelier", 30)
            extended = await agents.save(holder, [], extend_seconds=60)
            remaining = await pool.fetchval(
                "SELECT extract(epoch FROM busy_until - now()) FROM agent_conversations "
                "WHERE conversation_id = $1",
                first.conversation_id,
            )
            assert remaining > 50
            await pool.execute(
                "UPDATE agent_conversations SET busy_until = now() - interval '1 second' "
                "WHERE conversation_id = $1",
                first.conversation_id,
            )
            taken = await agents.acquire(first.conversation_id, "sommelier", 30)
            assert taken is not None
            with pytest.raises(ConversationBusyError):
                await agents.save(extended, [])
            assert await agents.acquire(uuid4(), "sommelier", 30) is None
        finally:
            await pool.execute(
                "DELETE FROM agent_conversations WHERE conversation_id = $1",
                first.conversation_id,
            )

    with_stores(scenario)


def test_conversation_revisions_actions_and_feedback() -> None:
    tea_id = f"it:{uuid4().hex}"

    async def scenario(pool: asyncpg.Pool, catalog: CatalogStore, agents: AgentStore) -> None:
        await catalog.save([card(tea_id, "Feedback Tea")], {}, [], "it-feedback", "1")
        conversation = await agents.start("operator", 30)
        try:
            action = PendingAction(uuid4(), "replay_dead_letters", "call-1", {"limit": 2}, "do it")
            saved = await agents.save(conversation, [{"role": "user", "content": "hi"}], action)
            assert saved.revision == 1
            with pytest.raises(ConversationBusyError):
                await agents.save(conversation, [])
            reloaded = await agents.load(conversation.conversation_id, "operator")
            assert reloaded is not None and reloaded.revision == 1
            assert await agents.load(conversation.conversation_id, "sommelier") is None
            pending = await agents.pending_action(conversation.conversation_id)
            assert pending is not None and pending.arguments == {"limit": 2}
            first, second = await asyncio.gather(
                agents.decide(action.action_id, "approved"),
                agents.decide(action.action_id, "approved"),
            )
            assert [first is None, second is None].count(True) == 1
            await agents.save_feedback(conversation.conversation_id, tea_id, "liked", "мягкий")
            reason = await pool.fetchval(
                "SELECT reason FROM tea_feedback WHERE tea_id = $1", tea_id
            )
            assert reason == "мягкий"
        finally:
            await pool.execute(
                "DELETE FROM agent_conversations WHERE conversation_id = $1",
                conversation.conversation_id,
            )
            await pool.execute("DELETE FROM teas WHERE tea_id = $1", tea_id)

    with_stores(scenario)
