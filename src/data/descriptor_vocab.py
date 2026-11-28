"""Canonical forms for flavour descriptors.

Independent annotation of the same texts showed that most disagreement was not
about what the text says but about how to spell it: `fragrant` against
`aromatic`, `grass` against `grassy`, `milk` against `milky`. Forcing annotators
onto a closed list would suppress that noise at the cost of expressiveness, so
instead both sides are mapped onto canonical forms before they are compared.

A second, separate source of false disagreement is specificity. One annotator
writes `dark chocolate` where another writes `chocolate`. These are not
synonyms: the first is a narrower claim that entails the second. PARENT records
that relation so scoring can count such a pair as agreement rather than as one
miss plus one spurious term.
"""

from __future__ import annotations

from collections.abc import Iterable

SYNONYMS: dict[str, str] = {
    "fragrant": "aromatic",
    "perfumed": "perfumy",
    "aroma": "aromatic",
    "grass": "grassy",
    "vegetative": "vegetal",
    "milk": "milky",
    "cream": "creamy",
    "butter": "buttery",
    "smoke": "smoky",
    "astringency": "astringent",
    "acidity": "sour",
    "tartness": "tart",
    "tangy": "tart",
    "bitterness": "bitter",
    "sweetness": "sweet",
    "satin": "silky",
    "unctuous": "viscous",
    "syrupy": "viscous",
    "oily": "viscous",
    "potent": "bold",
    "powerful": "bold",
    "strong": "bold",
    "robust": "bold",
    "punchy": "sharp",
    "brisk": "sharp",
    "hui gan": "huigan",
    "returning sweetness": "huigan",
    "long lasting aftertaste": "long finish",
    "lingering aftertaste": "long finish",
    "lingering finish": "long finish",
    "intense aftertaste": "long finish",
    "smooth finish": "clean finish",
    "light-bodied": "light body",
    "full-bodied": "full body",
    "medium-bodied": "medium body",
    "mouth-coating": "mouth coating",
    "cocao": "cocoa",
    "herbaceous": "herbal",
    "petrichor": "damp earth",
    "wet earth": "damp earth",
    "earth": "earthy",
    "woody": "wood",
    "hardwood": "wood",
    "aged wood": "wood",
    "nut": "nutty",
    "nuts": "nutty",
    "toast": "toasty",
    "malty": "malt",
    "minty": "mint",
    "warm": "warming",
    "cacao": "cocoa",
    "lubricating": "slippery",
    "sticky": "viscous",
    "heavy": "full body",
    "coating": "mouth coating",
    "tropical fruit": "tropical",
}

PARENT: dict[str, str] = {
    "toasty": "roasted",
    "charred": "roasted",
    "campfire": "smoky",
    "ash": "smoky",
    "dark chocolate": "chocolate",
    "cocoa": "chocolate",
    "honeydew melon": "melon",
    "white peach": "peach",
    "stone fruit": "fruity",
    "dark stone fruit": "fruity",
    "dark fruit": "fruity",
    "dried fruit": "fruity",
    "spiced fruit": "fruity",
    "berry": "fruity",
    "blackberry": "berry",
    "blueberry": "berry",
    "strawberry": "berry",
    "raspberry": "berry",
    "cranberry": "berry",
    "bilberry": "berry",
    "elderberry": "berry",
    "orange blossom": "floral",
    "orchid": "floral",
    "jasmine": "floral",
    "rose": "floral",
    "osmanthus": "floral",
    "lavender": "floral",
    "chamomile": "floral",
    "cornflower": "floral",
    "ginger flower": "floral",
    "brown sugar": "sweet",
    "molasses": "sweet",
    "caramel": "sweet",
    "candy": "sweet",
    "nectar": "sweet",
    "sugarcane": "sweet",
    "toffee": "sweet",
    "lingering sweetness": "long finish",
    "sweet aftertaste": "long finish",
    "dry finish": "long finish",
    "sweet finish": "long finish",
    "clean finish": "long finish",
    "baking spice": "spicy",
    "cinnamon": "spicy",
    "clove": "spicy",
    "cardamom": "spicy",
    "nutmeg": "spicy",
    "star anise": "spicy",
    "anise": "spicy",
    "ginger": "spicy",
    "black pepper": "spicy",
    "pink peppercorn": "spicy",
    "turmeric": "spicy",
    "citrus": "fruity",
    "lemon": "citrus",
    "lime": "citrus",
    "orange": "citrus",
    "grapefruit": "citrus",
    "yuzu": "citrus",
    "bergamot": "citrus",
    "orange peel": "citrus",
    "zesty": "citrus",
    "peppermint": "mint",
    "spearmint": "mint",
    "menthol": "mint",
    "pecan": "nutty",
    "almond": "nutty",
    "chestnut": "nutty",
    "apricot": "stone fruit",
    "peach": "stone fruit",
    "plum": "stone fruit",
    "cherry": "stone fruit",
    "apple": "fruity",
    "pear": "fruity",
    "grape": "fruity",
    "raisin": "dried fruit",
    "tropical": "fruity",
    "mango": "tropical",
    "pineapple": "tropical",
    "passion fruit": "tropical",
    "lychee": "fruity",
    "longan": "fruity",
    "citrus peel": "citrus",
    "lemon peel": "lemon",
    "toasted rice": "roasted",
    "oak": "wood",
    "cedar": "wood",
}


def canonical(term: str) -> str:
    """Reduce one descriptor to its canonical spelling.

    Args:
        term: str - descriptor as written by an annotator

    Return:
        str: the canonical form, or the cleaned term when no mapping applies
    """
    cleaned = " ".join(term.strip().lower().split())
    return SYNONYMS.get(cleaned, cleaned)


def expand(term: str) -> set[str]:
    """Return a descriptor together with every broader term it entails.

    Args:
        term: str - descriptor as written by an annotator

    Return:
        set[str]: the canonical term plus its ancestors in PARENT
    """
    current = canonical(term)
    seen = {current}
    while current in PARENT:
        current = canonical(PARENT[current])
        if current in seen:
            break
        seen.add(current)
    return seen


def label_set(terms: Iterable[str]) -> set[str]:
    """Map annotated descriptors onto the canonical label space used for modelling.

    Args:
        terms: Iterable[str] - descriptors as written by an annotator

    Return:
        set[str]: canonical forms of every term together with their broader terms
    """
    labels: set[str] = set()
    for term in terms:
        if term.strip():
            labels |= expand(term)
    return labels


def compare(left: set[str], right: set[str]) -> tuple[int, int, int]:
    """Count agreement between two descriptor sets, tolerating specificity.

    A term matches when the two sides share any canonical form, so `dark
    chocolate` against `chocolate` counts once as agreement rather than as two
    separate errors.

    Args:
        left: set[str] - reference descriptors
        right: set[str] - the other annotator's descriptors

    Return:
        tuple[int, int, int]: matched, right-only, left-only counts
    """
    left_expanded = {term: expand(term) for term in left}
    right_expanded = {term: expand(term) for term in right}
    matched_left: set[str] = set()
    matched_right: set[str] = set()
    for left_term, left_forms in left_expanded.items():
        for right_term, right_forms in right_expanded.items():
            if right_term in matched_right:
                continue
            if left_forms & right_forms:
                matched_left.add(left_term)
                matched_right.add(right_term)
                break
    matched = len(matched_left)
    return matched, len(right) - len(matched_right), len(left) - matched
