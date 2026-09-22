"""Tests for catalogue construction.

The filters here decide what is and is not tea. A regression would quietly let
teaware or gift sets back into the catalogue, which happened twice during the
first build, so the known failures are pinned as cases.
"""

from __future__ import annotations

import pytest

from src.data.tea_catalog import (
    classify,
    is_tea,
    pick_variant,
    split_flavor_text,
    strip_html,
)


def product(**overrides: object) -> dict:
    base = {
        "title": "2016 Bulang Raw Pu-erh Tea Cake",
        "product_type": "Raw Pu-erh Tea",
        "tags": [],
        "body_html": "<p>Thick and sweet with camphor notes.</p>",
        "variants": [],
    }
    return base | overrides


@pytest.mark.parametrize(
    "title",
    [
        "Wood Fired Tea Bowl | 03",
        "Harney & Sons Black Empty Tea Tin - 4 oz",
        "Kimono Sash Tea Cozy #2",
        "Hekien Ocha no Jumpei : Matcha Soba Noodles",
        "Earl Grey Crème Candle",
        "Reliquary Incense Burner",
        "Taiwanese Tea Sampler Gift Pack",
        "130ml Qing Hui Duanni Teapot",
    ],
)
def test_known_non_tea_is_rejected(title: str) -> None:
    assert not is_tea(product(title=title, product_type=""))


@pytest.mark.parametrize(
    ("title", "product_type"),
    [
        ("Ceremonial Matcha 150 g Bag", "Matcha"),
        ("Da Hong Pao Wu Yi Rock Oolong Tea", "Oolong Tea"),
        ("Organic Moroccan Mint", "Herbal Tea"),
        ("2018 Censers", "White Tea"),
    ],
)
def test_real_tea_is_accepted(title: str, product_type: str) -> None:
    assert is_tea(product(title=title, product_type=product_type))


def test_matcha_ware_filtered_but_matcha_kept() -> None:
    assert not is_tea(product(title="Matcha Bowl", product_type="matcha ware"))
    assert is_tea(product(title="Uji Matcha", product_type="Matcha"))


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        (("Raw Pu-erh Tea",), "puerh_raw"),
        (("Ripe Puer Tea",), "puerh_ripe"),
        (("Matcha",), "matcha"),
        (("Sencha Green Tea",), "green"),
        (("Tie Guan Yin",), "oolong"),
        (("Rooibos",), "rooibos"),
        (("something unrecognised",), "unknown"),
    ],
)
def test_classify_maps_to_known_categories(sources: tuple[str, ...], expected: str) -> None:
    assert classify(*sources) == expected


def test_strip_html_removes_markup_and_entities() -> None:
    assert strip_html("<p>Sweet &amp; thick</p>") == "Sweet & thick"


def test_split_flavor_text_drops_production_sentences() -> None:
    text = "Thick and sweet with camphor.\nNet Weight: 400 grams.\nUse 5 g per cup."
    kept = split_flavor_text(text)
    assert "camphor" in kept
    assert "400 grams" not in kept
    assert "5 g per cup" not in kept


def test_split_flavor_text_keeps_prose_without_numbers() -> None:
    text = "An elegant white tea with a full bodied smoothness and lingering sweetness."
    assert split_flavor_text(text) == text


def test_pick_variant_uses_largest_priced_variant() -> None:
    variants = [
        {"price": "10.00", "grams": 25, "available": False},
        {"price": "100.00", "grams": 400, "available": True},
    ]
    result = pick_variant(variants)
    assert result["price"] == 100.0
    assert result["grams"] == 400
    assert result["price_per_gram"] == pytest.approx(0.25)
    assert result["in_stock"] is True


def test_pick_variant_handles_missing_prices() -> None:
    result = pick_variant([{"price": None, "grams": 100, "available": False}])
    assert result["price"] is None
    assert result["price_per_gram"] is None
    assert result["in_stock"] is False
