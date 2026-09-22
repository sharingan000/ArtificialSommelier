"""Tests for descriptor canonicalisation.

These rules decide what counts as agreement between two annotators, so a silent
change here would move every quality number in the project without any obvious
cause.
"""

from __future__ import annotations

import pytest

from src.data.descriptor_vocab import canonical, compare, expand


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("Fragrant", "aromatic"),
        ("grass", "grassy"),
        ("MILK", "milky"),
        ("  astringency  ", "astringent"),
        ("hui gan", "huigan"),
        ("apricot", "apricot"),
    ],
)
def test_canonical_normalises_spelling(written: str, expected: str) -> None:
    assert canonical(written) == expected


def test_expand_includes_broader_terms() -> None:
    assert "chocolate" in expand("dark chocolate")
    assert "fruity" in expand("blackberry")
    assert "spicy" in expand("cinnamon")


def test_expand_terminates_on_cycles() -> None:
    assert expand("sweet") == {"sweet"}


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"fragrant"}, {"aromatic"}),
        ({"dark chocolate"}, {"chocolate"}),
        ({"honeydew melon"}, {"melon"}),
        ({"toasty"}, {"roasted"}),
    ],
)
def test_equivalent_terms_agree(left: set[str], right: set[str]) -> None:
    matched, right_only, left_only = compare(left, right)
    assert (matched, right_only, left_only) == (1, 0, 0)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"sweet"}, {"bitter"}),
        ({"thick"}, {"thin"}),
        ({"floral"}, {"smoky"}),
        ({"chocolate"}, {"berry"}),
    ],
)
def test_distinct_terms_do_not_agree(left: set[str], right: set[str]) -> None:
    matched, _, _ = compare(left, right)
    assert matched == 0


def test_one_term_cannot_absorb_two() -> None:
    matched, right_only, left_only = compare({"chocolate"}, {"dark chocolate", "cocoa"})
    assert matched == 1
    assert right_only == 1
    assert left_only == 0


def test_empty_sets_agree_without_credit() -> None:
    assert compare(set(), set()) == (0, 0, 0)


def test_counts_are_consistent() -> None:
    left = {"sweet", "floral", "dark chocolate"}
    right = {"sweet", "chocolate", "smoky"}
    matched, right_only, left_only = compare(left, right)
    assert matched + left_only == len(left)
    assert matched + right_only == len(right)
