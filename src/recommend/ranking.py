"""Soft ranking of catalogue teas against flavour preferences.

A tea's profile is the set of descriptors the registered extractor found in its
description. The ranker never looks at the text again, so its behaviour depends
only on the profiles and the preferences:

- wanted descriptors are weighted by the user and by inverse document frequency,
  so `osmanthus` counts for more than `sweet`, which a third of the catalogue has;
- the descriptor hierarchy (PARENT) gives full credit when a tea is more specific
  than the request (`jasmine` satisfies `floral`) and partial credit the other way;
- avoided descriptors lower the score, excluded descriptors remove the tea,
  including teas that only have a narrower form of the excluded note.
"""

import difflib
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.descriptor_vocab import PARENT, SYNONYMS, canonical

Category = Literal[
    "puerh_raw",
    "puerh_ripe",
    "puerh",
    "heicha",
    "black",
    "green",
    "oolong",
    "white",
    "yellow",
    "matcha",
    "herbal",
    "rooibos",
    "mate",
    "chai",
    "flavored",
]
CATEGORY_GROUPS: dict[str, frozenset[str]] = {
    "puerh": frozenset({"puerh", "puerh_raw", "puerh_ripe"}),
}
RECALL_WEIGHT: float = 0.65
PRECISION_WEIGHT: float = 0.1
TEXT_WEIGHT: float = 0.25
RICH_PROFILE_IDF: float = 15.0
UNRANKED_CATEGORIES: frozenset[str] = frozenset({"unknown"})
BUNDLE_PENALTY: float = 0.15
YEAR = re.compile(r"^(?:19|20)\d\d$")
PACK_SIZE = re.compile(r"^\d+(?:g|gr|kg|oz|ml|ct|pc|pcs)$")
MERCHANDISE = re.compile(
    r"\b(?:flask|infuser|teapot|kettle|mug|tumbler|bottle|strainer|candle|"
    r"gift card|bath|gaiwan|teaware|scoop|spoon|canister|caddy|tee|t-shirt|incense|"
    r"teacup|carafe|matcha maker|sake set|cutting boards?|essay)\b",
    re.IGNORECASE,
)
BUNDLE = re.compile(
    r"\b(?:gift set|sampler|samplers|assortment|variety (?:box|pack)|collection|discovery|"
    r"set of|bundle|tasting set|starter kit|trio gift|duo gift|flight|explorer set|advent|"
    r"tea wheel|gift combos?)\b",
    re.IGNORECASE,
)
PACKAGING_WORDS: frozenset[str] = frozenset(
    {
        "tea",
        "teas",
        "loose",
        "leaf",
        "bag",
        "bags",
        "teabag",
        "teabags",
        "sachet",
        "sachets",
        "pyramid",
        "pyramids",
        "tin",
        "tins",
        "box",
        "boxes",
        "pouch",
        "pouches",
        "refill",
        "bulk",
        "wrapped",
        "count",
        "ct",
        "pack",
        "packs",
        "of",
        "oz",
        "g",
        "gr",
        "gram",
        "grams",
        "kg",
        "lb",
        "piece",
        "pieces",
        "ht",
        "pc",
        "pcs",
    }
)
AVOID_PENALTY: float = 0.25
PARTIAL_CREDIT: float = 0.4
SIMILAR_MORE_BONUS: float = 0.15
SIMILAR_LESS_PENALTY: float = 0.25
SAME_CATEGORY_BONUS: float = 0.05
NAME_TOKEN = re.compile(r"[a-z0-9]+")
SAME_PRODUCT_OVERLAP: float = 0.6


class WeightedDescriptor(BaseModel):
    descriptor: str = Field(min_length=1, max_length=40)
    weight: float = Field(default=1.0, ge=0.1, le=1.0)


class Preferences(BaseModel):
    wanted: list[WeightedDescriptor] = Field(default_factory=list, max_length=8)
    avoid: list[str] = Field(default_factory=list, max_length=8)
    exclude: list[str] = Field(default_factory=list, max_length=20)
    categories: list[Category] = Field(default_factory=list, max_length=6)
    shops: list[str] = Field(default_factory=list, max_length=5)
    limit: int = Field(default=3, ge=1, le=10)


class TeaCard(BaseModel):
    tea_id: str
    name: str
    brand: str | None
    category: str
    vendor_site: str
    price: float | None
    price_currency: str | None
    grams: float | None
    in_stock: bool
    source_url: str


class RankedTea(BaseModel):
    tea: TeaCard
    score: float
    matched: list[str]
    missing: list[str]
    avoided_present: list[str]


class Ranking(BaseModel):
    items: list[RankedTea]
    candidates: int
    excluded: int
    model_version: str


@dataclass(frozen=True)
class IndexedTea:
    card: TeaCard
    descriptors: frozenset[str]
    description: str = ""


def ancestors(descriptor: str) -> list[str]:
    chain: list[str] = []
    current = PARENT.get(descriptor)
    while current is not None and current not in chain:
        chain.append(current)
        current = PARENT.get(current)
    return chain


def name_overlap(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / min(len(first), len(second))


def normalised_name(name: str) -> str:
    return " ".join(NAME_TOKEN.findall(name.lower()))


def expand_categories(categories: Iterable[str]) -> frozenset[str]:
    """Widen a general type to its members unless a member is named alongside it.

    "puerh" alone means any puerh; "puerh" with "puerh_raw" means raw puerh and
    puerh whose kind the shop did not state, but not ripe puerh.
    """
    requested = set(categories)
    expanded: set[str] = set()
    for category in requested:
        members = CATEGORY_GROUPS.get(category, frozenset({category}))
        expanded |= {category} if requested & (members - {category}) else members
    return frozenset(expanded)


def surface_forms(descriptor: str) -> list[str]:
    """The descriptor and the spellings that SYNONYMS maps to it, for text search."""
    return [descriptor, *sorted(form for form, target in SYNONYMS.items() if target == descriptor)]


def core_name(name: str) -> str:
    """Product name without packaging words and pack sizes, keeping years and lot numbers.

    "Earl Grey Tea Teabag Sachets" and "Earl Grey, Tin of 20" share a core, while
    "Autumn 2019 Jingmai" and "Autumn 2020 Jingmai" remain different products.
    """
    tokens = normalised_name(name).split()
    kept = [
        token
        for position, token in enumerate(tokens)
        if token not in PACKAGING_WORDS
        and not PACK_SIZE.match(token)
        and not (token.isdigit() and pack_count(tokens, position))
    ]
    return " ".join(kept)


def pack_count(tokens: list[str], position: int) -> bool:
    """A number next to a packaging word, such as "tin of 20" or "50 count"."""
    if YEAR.match(tokens[position]):
        return False
    neighbours = tokens[max(0, position - 1) : position] + tokens[position + 1 : position + 2]
    return any(token in PACKAGING_WORDS for token in neighbours)


@dataclass
class CatalogIndex:
    """In-memory profiles of the whole catalogue with the statistics ranking needs."""

    teas: list[IndexedTea]
    model_version: str
    text_weight: float = TEXT_WEIGHT
    by_id: dict[str, IndexedTea] = field(init=False)
    vocabulary: frozenset[str] = field(init=False)
    idf: dict[str, float] = field(init=False)
    closures: dict[str, frozenset[str]] = field(init=False)
    merchandise: frozenset[str] = field(init=False)
    bundles: frozenset[str] = field(init=False)
    text_vectorizer: TfidfVectorizer | None = field(init=False, default=None)
    text_matrix: sparse.csr_matrix | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.by_id = {tea.card.tea_id: tea for tea in self.teas}
        document_frequency = Counter(d for tea in self.teas for d in tea.descriptors)
        self.vocabulary = frozenset(document_frequency) | frozenset(
            parent for d in document_frequency for parent in ancestors(d)
        )
        total = len(self.teas)
        self.idf = {
            d: math.log((total + 1) / (document_frequency.get(d, 0) + 1)) + 1
            for d in self.vocabulary
        }
        self.closures = {
            tea.card.tea_id: frozenset(
                tea.descriptors | {a for d in tea.descriptors for a in ancestors(d)}
            )
            for tea in self.teas
        }
        self.merchandise = frozenset(
            tea.card.tea_id for tea in self.teas if MERCHANDISE.search(tea.card.name)
        )
        self.bundles = frozenset(
            tea.card.tea_id for tea in self.teas if BUNDLE.search(tea.card.name)
        )
        self.build_text_index()

    def build_text_index(self) -> None:
        """TF-IDF over names and descriptions: how strongly a text speaks of a note.

        A profile only says whether a descriptor was found. Text similarity adds how
        prominent it is, so a tea named after osmanthus beats one whose description
        mentions osmanthus in passing.
        """
        documents = [f"{tea.card.name} {tea.description}" for tea in self.teas]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2 if len(documents) >= 50 else 1, sublinear_tf=True
        )
        try:
            self.text_matrix = vectorizer.fit_transform(documents)
        except ValueError:
            return
        self.text_vectorizer = vectorizer

    def text_similarity(self, wanted: dict[str, float]) -> np.ndarray:
        if self.text_vectorizer is None or self.text_matrix is None or not wanted:
            return np.zeros(len(self.teas))
        query = np.zeros(self.text_matrix.shape[1])
        for descriptor, weight in wanted.items():
            forms = self.text_vectorizer.transform(surface_forms(descriptor))
            query += weight * np.asarray(forms.mean(axis=0)).ravel()
        similarity = np.asarray(self.text_matrix @ query).ravel()
        peak = float(similarity.max()) if similarity.size else 0.0
        return similarity / peak if peak > 0 else similarity

    def richness(self, tea: IndexedTea) -> float:
        return min(1.0, sum(self.idf[d] for d in tea.descriptors) / RICH_PROFILE_IDF)

    def resolve(self, term: str) -> str | None:
        """Map a spelling to a descriptor of this index, or None if it is unknown."""
        lowered = term.strip().lower()
        for form in (canonical(lowered), canonical(lowered.removesuffix("s"))):
            if form in self.vocabulary:
                return form
        return None

    def suggestions(self, term: str) -> list[str]:
        return difflib.get_close_matches(term.lower(), sorted(self.vocabulary), n=3, cutoff=0.6)

    def unknown_terms(self, terms: Iterable[str]) -> dict[str, list[str]]:
        return {term: self.suggestions(term) for term in terms if self.resolve(term) is None}

    def preference_terms(self, preferences: Preferences) -> list[str]:
        return [
            *(item.descriptor for item in preferences.wanted),
            *preferences.avoid,
            *preferences.exclude,
        ]

    def resolved(self, terms: Iterable[str]) -> list[str]:
        result: list[str] = []
        for term in terms:
            descriptor = self.resolve(term)
            if descriptor is not None and descriptor not in result:
                result.append(descriptor)
        return result

    def is_excluded(self, tea_id: str, exclude: Sequence[str]) -> bool:
        closure = self.closures[tea_id]
        return any(descriptor in closure for descriptor in exclude)

    def match(self, tea: IndexedTea, descriptor: str) -> float:
        if descriptor in self.closures[tea.card.tea_id]:
            return 1.0
        if any(parent in tea.descriptors for parent in ancestors(descriptor)):
            return PARTIAL_CREDIT
        return 0.0

    def recommend(self, preferences: Preferences) -> Ranking:
        """Rank the catalogue by soft agreement with the preferences.

        Args:
            preferences: Preferences - wanted, avoided and excluded descriptors and categories

        Return:
            Ranking: the best teas with matched and missing descriptors per tea
        """
        wanted: dict[str, float] = {}
        for item in preferences.wanted:
            descriptor = self.resolve(item.descriptor)
            if descriptor is not None:
                wanted[descriptor] = max(wanted.get(descriptor, 0.0), item.weight)
        avoid = self.resolved(preferences.avoid)
        exclude = self.resolved(preferences.exclude)
        categories = expand_categories(preferences.categories)
        shops = [shop.strip().lower() for shop in preferences.shops if shop.strip()]
        total_weight = sum(weight * self.idf[d] for d, weight in wanted.items())
        text = self.text_similarity(wanted)
        scored: list[RankedTea] = []
        excluded = 0
        candidates = 0
        for position, tea in enumerate(self.teas):
            if not self.eligible(tea, categories, shops):
                continue
            if wanted and not tea.descriptors:
                continue
            if self.is_excluded(tea.card.tea_id, exclude):
                excluded += 1
                continue
            candidates += 1
            credits = {d: self.match(tea, d) for d in wanted}
            recall = (
                sum(wanted[d] * self.idf[d] * credit for d, credit in credits.items())
                / total_weight
                if total_weight
                else 0.0
            )
            if wanted and recall == 0:
                continue
            closure = self.closures[tea.card.tea_id]
            avoided_present = [d for d in avoid if d in closure]
            relevance = (
                RECALL_WEIGHT * recall
                + PRECISION_WEIGHT * self.precision(tea, wanted)
                + self.text_weight * float(text[position])
                if wanted
                else 0.5 * self.richness(tea)
            )
            score = (
                relevance
                - AVOID_PENALTY * len(avoided_present)
                - (BUNDLE_PENALTY * relevance if tea.card.tea_id in self.bundles else 0.0)
            )
            scored.append(
                RankedTea(
                    tea=tea.card,
                    score=round(score, 4),
                    matched=[d for d, credit in credits.items() if credit == 1.0],
                    missing=[d for d, credit in credits.items() if credit < 1.0],
                    avoided_present=avoided_present,
                )
            )
        scored.sort(key=lambda item: (-item.score, not item.tea.in_stock, item.tea.tea_id))
        return Ranking(
            items=self.distinct(scored, preferences.limit, cap_shops=not shops),
            candidates=candidates,
            excluded=excluded,
            model_version=self.model_version,
        )

    @staticmethod
    def eligible(tea: IndexedTea, categories: frozenset[str], shops: list[str]) -> bool:
        if categories and tea.card.category not in categories:
            return False
        if not categories and tea.card.category in UNRANKED_CATEGORIES:
            return False
        if MERCHANDISE.search(tea.card.name):
            return False
        return not shops or any(shop in tea.card.vendor_site.lower() for shop in shops)

    def precision(self, tea: IndexedTea, wanted: dict[str, float]) -> float:
        """Share of the tea's own descriptor weight that the request asked for."""
        if not tea.descriptors or not wanted:
            return 0.0
        relevant = sum(
            self.idf[d]
            for d in tea.descriptors
            if d in wanted or any(parent in wanted for parent in ancestors(d))
        )
        return relevant / sum(self.idf[d] for d in tea.descriptors)

    def distinct(
        self, items: list[RankedTea], limit: int, cap_shops: bool = True
    ) -> list[RankedTea]:
        """Pick the best items while skipping packagings of one product and capping each shop.

        The same tea is often listed as loose leaf, a box of sachets and a tin. Two
        listings count as one product when they come from one shop, have the same
        descriptor profile and one name contains most words of the other. Unless the
        user asked for particular shops, no shop takes more than two thirds of the list
        while other shops still offer candidates; otherwise the list is filled up.

        Args:
            items: list[RankedTea] - candidates, best first
            limit: int - list length
            cap_shops: bool - apply the per-shop share

        Return:
            list[RankedTea]: up to limit distinct products, best first
        """
        distinct_items: list[RankedTea] = []
        for item in items:
            tokens = set(normalised_name(item.tea.name).split())
            profile = self.profile_of(item.tea.tea_id)
            core = core_name(item.tea.name)
            duplicate = any(
                other.tea.vendor_site == item.tea.vendor_site
                and (
                    (bool(core) and core == core_name(other.tea.name))
                    or (
                        self.profile_of(other.tea.tea_id) == profile
                        and name_overlap(tokens, set(normalised_name(other.tea.name).split()))
                        >= SAME_PRODUCT_OVERLAP
                    )
                )
                for other in distinct_items
            )
            if not duplicate:
                distinct_items.append(item)
            if len(distinct_items) >= limit * 4:
                break
        shop_cap = max(1, (2 * limit) // 3) if cap_shops else limit
        chosen: list[int] = []
        per_shop: Counter[str] = Counter()
        for position, item in enumerate(distinct_items):
            if len(chosen) < limit and per_shop[item.tea.vendor_site] < shop_cap:
                chosen.append(position)
                per_shop[item.tea.vendor_site] += 1
        for position in range(len(distinct_items)):
            if len(chosen) >= limit:
                break
            if position not in chosen:
                chosen.append(position)
        return [distinct_items[position] for position in sorted(chosen)]

    def profile_of(self, tea_id: str) -> frozenset[str]:
        tea = self.by_id.get(tea_id)
        return tea.descriptors if tea is not None else frozenset()

    def similar(
        self,
        tea_id: str,
        more: Sequence[str] = (),
        less: Sequence[str] = (),
        exclude: Sequence[str] = (),
        limit: int = 3,
    ) -> Ranking:
        """Teas whose profile resembles a given tea, shifted towards or away from notes.

        Args:
            tea_id: str - catalogue tea to start from
            more: Sequence[str] - descriptors the user wants more of
            less: Sequence[str] - descriptors the user wants less of
            exclude: Sequence[str] - descriptors that remove a tea entirely
            limit: int - number of teas to return

        Return:
            Ranking: similar teas; matched lists shared descriptors
        """
        base = self.by_id[tea_id]
        more_terms = self.resolved(more)
        less_terms = self.resolved(less)
        exclude_terms = self.resolved(exclude)
        target = (set(base.descriptors) | set(more_terms)) - set(less_terms)
        target_closure = target | {a for d in target for a in ancestors(d)}
        scored: list[RankedTea] = []
        excluded = 0
        candidates = 0
        base_tokens = set(normalised_name(base.card.name).split())
        for tea in self.teas:
            if tea.card.tea_id == tea_id or not tea.descriptors:
                continue
            if tea.card.category in UNRANKED_CATEGORIES or tea.card.tea_id in self.merchandise:
                continue
            same_product = name_overlap(base_tokens, set(normalised_name(tea.card.name).split()))
            if (
                same_product >= SAME_PRODUCT_OVERLAP
                and tea.card.vendor_site == base.card.vendor_site
            ):
                continue
            if self.is_excluded(tea.card.tea_id, exclude_terms):
                excluded += 1
                continue
            candidates += 1
            closure = self.closures[tea.card.tea_id]
            union = closure | target_closure
            shared = closure & target_closure
            if not shared:
                continue
            similarity = sum(self.idf[d] for d in shared) / sum(self.idf[d] for d in union)
            more_present = [d for d in more_terms if d in closure]
            less_present = [d for d in less_terms if d in closure]
            score = (
                similarity
                + SIMILAR_MORE_BONUS * len(more_present)
                - SIMILAR_LESS_PENALTY * len(less_present)
                - (BUNDLE_PENALTY * similarity if tea.card.tea_id in self.bundles else 0.0)
                + (SAME_CATEGORY_BONUS if tea.card.category == base.card.category else 0.0)
            )
            scored.append(
                RankedTea(
                    tea=tea.card,
                    score=round(score, 4),
                    matched=sorted(shared & (tea.descriptors | set(more_terms))),
                    missing=[d for d in more_terms if d not in closure],
                    avoided_present=less_present,
                )
            )
        scored.sort(key=lambda item: (-item.score, not item.tea.in_stock, item.tea.tea_id))
        return Ranking(
            items=self.distinct(scored, limit),
            candidates=candidates,
            excluded=excluded,
            model_version=self.model_version,
        )

    def find_by_name(self, query: str, limit: int = 5) -> list[tuple[TeaCard, float]]:
        """Catalogue teas whose name or brand resembles a free-text name.

        Args:
            query: str - name as read from a label or typed by the user
            limit: int - number of candidates to return

        Return:
            list[tuple[TeaCard, float]]: candidates with a similarity in [0, 1]
        """
        wanted = normalised_name(query)
        wanted_tokens = set(wanted.split())
        if not wanted_tokens:
            return []
        results: list[tuple[TeaCard, float]] = []
        for tea in self.teas:
            label = normalised_name(f"{tea.card.brand or ''} {tea.card.name}")
            tokens = set(label.split())
            overlap = len(wanted_tokens & tokens) / len(wanted_tokens)
            ratio = difflib.SequenceMatcher(None, wanted, normalised_name(tea.card.name)).ratio()
            similarity = round(0.6 * overlap + 0.4 * ratio, 4)
            if similarity >= 0.35:
                results.append((tea.card, similarity))
        results.sort(key=lambda item: (-item[1], item[0].tea_id))
        return results[:limit]
