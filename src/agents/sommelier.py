"""The user-facing sommelier agent and its catalogue tools.

Every tool reads the catalogue index except save_feedback, which only records the
user's own reaction. Nothing here can reach the task queue, the dead letters or
the observability stack: those belong to the operator agent, so a prompt
injection in a user message or a package photo has nothing dangerous to call.
"""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, get_args
from uuid import UUID

from pydantic import BaseModel, Field

from src.agents.llm import ChatModel
from src.agents.runner import AgentRunner
from src.agents.tools import Tool, ToolError, ToolResult
from src.recommend.ranking import (
    CatalogIndex,
    Category,
    Preferences,
    RankedTea,
    Ranking,
    WeightedDescriptor,
    ancestors,
)

SOMMELIER_PROMPT_VERSION: str = "sommelier-2026-11-28.7"
SOMMELIER_PROMPT: str = (Path(__file__).parent / "prompts" / "sommelier.txt").read_text(
    encoding="utf-8"
)
CATEGORIES: tuple[str, ...] = get_args(Category)

IndexSource = Callable[[], Awaitable[CatalogIndex]]
FeedbackSink = Callable[[str, str, str], Awaitable[UUID]]


class SearchArguments(BaseModel):
    wanted: list[WeightedDescriptor] = Field(default_factory=list, max_length=8)
    avoid: list[str] = Field(default_factory=list, max_length=8)
    exclude: list[str] = Field(default_factory=list, max_length=20)
    categories: list[Category] = Field(default_factory=list, max_length=6)
    shops: list[str] = Field(default_factory=list, max_length=5)
    limit: int = Field(default=3, ge=1, le=5)


class SimilarArguments(BaseModel):
    tea_id: str = Field(min_length=1, max_length=300)
    more: list[str] = Field(default_factory=list, max_length=6)
    less: list[str] = Field(default_factory=list, max_length=6)
    exclude: list[str] = Field(default_factory=list, max_length=20)
    limit: int = Field(default=3, ge=1, le=5)


class TeaArguments(BaseModel):
    tea_id: str = Field(min_length=1, max_length=300)


class NameArguments(BaseModel):
    name: str = Field(min_length=2, max_length=120)


class FeedbackArguments(BaseModel):
    tea_id: str = Field(min_length=1, max_length=300)
    verdict: Literal["liked", "disliked"]
    reason: str = Field(default="", max_length=300)


def price_label(price: float | None, currency: str | None, grams: float | None) -> str | None:
    if price is None:
        return None
    label = f"{price:g} {currency or ''}".strip()
    return f"{label} / {grams:g} g" if grams else label


def card(item: RankedTea) -> ToolResult:
    tea = item.tea
    return {
        "tea_id": tea.tea_id,
        "name": tea.name,
        "brand": tea.brand,
        "category": tea.category,
        "shop": tea.vendor_site,
        "price": price_label(tea.price, tea.price_currency, tea.grams),
        "in_stock": tea.in_stock,
        "url": tea.source_url,
        "score": item.score,
        "matched": item.matched,
        "missing": item.missing,
        "avoided_present": item.avoided_present,
    }


def resolve_conflicts(
    index: CatalogIndex, preferences: Preferences
) -> tuple[Preferences, dict[str, list[str]]]:
    """Settle a note that is both wished for and disliked in one request.

    An exclusion wins over a wish, including a wish for a narrower note (jasmine when
    floral is excluded), because nothing matching it can be recommended. A note that is
    both wished and softly avoided ("a little smoke is fine") stays a wish and leaves
    avoid, since a penalty would turn the wish around.

    Args:
        index: CatalogIndex - vocabulary and hierarchy
        preferences: Preferences - arguments chosen by the model

    Return:
        tuple[Preferences, dict[str, list[str]]]: settled preferences and what was changed
    """
    excluded = set(index.resolved(preferences.exclude))
    kept = []
    dropped: list[str] = []
    for item in preferences.wanted:
        descriptor = index.resolve(item.descriptor)
        family = {descriptor, *ancestors(descriptor)} if descriptor else set()
        if family & excluded:
            dropped.append(item.descriptor)
        else:
            kept.append(item)
    wished = set(index.resolved(item.descriptor for item in kept))
    avoid = [term for term in preferences.avoid if index.resolve(term) not in wished]
    released = [term for term in preferences.avoid if index.resolve(term) in wished]
    conflicts: dict[str, list[str]] = {}
    if dropped:
        conflicts["dropped_from_wanted_because_excluded"] = dropped
    if released:
        conflicts["kept_as_wish_not_avoided"] = released
    return preferences.model_copy(update={"wanted": kept, "avoid": avoid}), conflicts


def ranking_result(ranking: Ranking, ignored: dict[str, list[str]]) -> ToolResult:
    result: ToolResult = {
        "teas": [card(item) for item in ranking.items],
        "candidates_considered": ranking.candidates,
        "excluded_by_constraints": ranking.excluded,
        "profile_model_version": ranking.model_version,
    }
    if ignored:
        result["ignored_terms"] = {
            term: {"closest_vocabulary_terms": hints} for term, hints in ignored.items()
        }
    if not ranking.items:
        result["note"] = "no tea satisfies these constraints; suggest relaxing one of them"
    return result


def sommelier_prompt(index: CatalogIndex, template: str = SOMMELIER_PROMPT) -> str:
    return template.format(
        teas=len(index.teas),
        vocabulary=", ".join(sorted(index.vocabulary)),
        categories=", ".join(CATEGORIES),
    )


class SommelierTools:
    def __init__(self, index_source: IndexSource, save_feedback: FeedbackSink) -> None:
        self.index_source = index_source
        self.save_feedback_sink = save_feedback

    async def index(self) -> CatalogIndex:
        return await self.index_source()

    async def tea(self, tea_id: str) -> CatalogIndex:
        index = await self.index()
        if tea_id not in index.by_id:
            raise ToolError(f"unknown tea_id {tea_id!r}; use an id returned by another tool")
        return index

    async def search(self, arguments: SearchArguments) -> ToolResult:
        index = await self.index()
        preferences = Preferences(**arguments.model_dump())
        ignored = index.unknown_terms(index.preference_terms(preferences))
        wanted_terms = [item.descriptor for item in preferences.wanted]
        unknown_only = wanted_terms and all(term in ignored for term in wanted_terms)
        if unknown_only and not preferences.categories:
            raise ToolError(
                "none of the wanted descriptors is in the vocabulary: "
                + "; ".join(f"{term} -> {ignored[term]}" for term in wanted_terms)
            )
        preferences, conflicts = resolve_conflicts(index, preferences)
        ranking = await asyncio.to_thread(index.recommend, preferences)
        result = ranking_result(ranking, ignored)
        if conflicts:
            result["resolved_conflicts"] = conflicts
        return result

    async def similar(self, arguments: SimilarArguments) -> ToolResult:
        index = await self.tea(arguments.tea_id)
        ignored = index.unknown_terms([*arguments.more, *arguments.less, *arguments.exclude])
        ranking = await asyncio.to_thread(
            index.similar,
            arguments.tea_id,
            arguments.more,
            arguments.less,
            arguments.exclude,
            arguments.limit,
        )
        result = ranking_result(ranking, ignored)
        base = index.by_id[arguments.tea_id]
        result["based_on"] = {
            "tea_id": base.card.tea_id,
            "name": base.card.name,
            "descriptors": sorted(base.descriptors),
        }
        return result

    async def get(self, arguments: TeaArguments) -> ToolResult:
        index = await self.tea(arguments.tea_id)
        tea = index.by_id[arguments.tea_id]
        item = RankedTea(tea=tea.card, score=0.0, matched=[], missing=[], avoided_present=[])
        details = card(item)
        for key in ("score", "matched", "missing", "avoided_present"):
            details.pop(key)
        details["descriptors"] = sorted(tea.descriptors)
        details["description_excerpt"] = tea.description[:600]
        return details

    async def by_name(self, arguments: NameArguments) -> ToolResult:
        index = await self.index()
        matches = await asyncio.to_thread(index.find_by_name, arguments.name)
        return {
            "matches": [
                {
                    "tea_id": tea.tea_id,
                    "name": tea.name,
                    "brand": tea.brand,
                    "category": tea.category,
                    "shop": tea.vendor_site,
                    "similarity": similarity,
                }
                for tea, similarity in matches
            ],
            "note": "similarity below 0.6 usually means a different tea",
        }

    async def feedback(self, arguments: FeedbackArguments) -> ToolResult:
        await self.tea(arguments.tea_id)
        feedback_id = await self.save_feedback_sink(
            arguments.tea_id, arguments.verdict, arguments.reason
        )
        return {"saved": True, "feedback_id": str(feedback_id)}

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "search_teas",
                "Rank catalogue teas by flavour descriptors. wanted: descriptors with weights; "
                "avoid: soft dislikes that lower the score; exclude: hard exclusions that remove "
                "teas; categories: tea types; shops: shop domains such as yunnansourcing.",
                SearchArguments,
                self.search,
            ),
            Tool(
                "find_similar",
                "Find teas similar to a catalogue tea, optionally with more or less of some "
                "descriptors and hard exclusions.",
                SimilarArguments,
                self.similar,
            ),
            Tool(
                "get_tea",
                "Details of one catalogue tea: descriptors and a description excerpt.",
                TeaArguments,
                self.get,
            ),
            Tool(
                "find_tea_by_name",
                "Find catalogue teas by a product name, for example one read from a package.",
                NameArguments,
                self.by_name,
            ),
            Tool(
                "save_feedback",
                "Record the user's reaction to a recommended tea with the reason in their words.",
                FeedbackArguments,
                self.feedback,
            ),
        ]


def build_sommelier(
    model: ChatModel,
    tools: SommelierTools,
    index: CatalogIndex,
    max_steps: int,
    prompt: tuple[str, str] = (SOMMELIER_PROMPT_VERSION, SOMMELIER_PROMPT),
) -> AgentRunner:
    version, template = prompt
    return AgentRunner(
        name="sommelier",
        model=model,
        system_prompt=sommelier_prompt(index, template),
        prompt_version=f"{version}+profiles-v{index.model_version}",
        tools=tools.tools(),
        max_steps=max_steps,
    )
