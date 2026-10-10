"""Tests for the descriptor training sample.

The training sample must never overlap the evaluation set, otherwise every
comparison with the dictionary baseline is inflated.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.descriptor_train import (
    FIRST_ANN_ID,
    allocate,
    candidate_pool,
    draw,
    export_batches,
    near_duplicates,
)


def catalog_frame(rows: int = 120) -> pd.DataFrame:
    categories = ["black", "green", "oolong", "unknown"]
    return pd.DataFrame(
        {
            "tea_id": [f"shop:{i}" for i in range(rows)],
            "name": [f"Tea {i}" for i in range(rows)],
            "category": [categories[i % len(categories)] for i in range(rows)],
            "vendor_site": ["shop"] * rows,
            "description_flavor": [f"Sweet and floral number {i}." for i in range(rows)],
        }
    )


def test_pool_excludes_evaluation_ids_texts_and_unknown() -> None:
    catalog = catalog_frame()
    duplicate_text = catalog.loc[[5]].assign(tea_id="other:5", name="Copy")
    catalog = pd.concat([catalog, duplicate_text], ignore_index=True)
    evaluation = catalog.loc[[1, 2]]

    pool = candidate_pool(catalog, evaluation)

    assert not pool["tea_id"].isin(["shop:1", "shop:2"]).any()
    assert "unknown" not in set(pool["category"])
    assert pool["description_flavor"].is_unique


def test_pool_matches_texts_ignoring_case_and_spacing() -> None:
    catalog = catalog_frame(8)
    evaluation = catalog.loc[[0]].assign(
        tea_id="eval:0", description_flavor="  SWEET and   floral number 0. "
    )

    pool = candidate_pool(catalog, evaluation)

    assert "shop:0" not in set(pool["tea_id"])


def test_allocate_respects_size_floor_and_availability() -> None:
    available = pd.Series({"black": 500, "green": 300, "mate": 4})

    quota = allocate(available, size=100, minimum=10)

    assert sum(quota.values()) == 100
    assert quota["mate"] == 4
    assert quota["black"] > quota["green"]


def test_draw_is_deterministic_and_numbered() -> None:
    pool = candidate_pool(catalog_frame(), catalog_frame(0))

    first = draw(pool, size=30, seed=1)
    second = draw(pool, size=30, seed=1)

    pd.testing.assert_frame_equal(first, second)
    assert first["ann_id"].tolist() == list(range(FIRST_ANN_ID, FIRST_ANN_ID + 30))
    assert first["tea_id"].is_unique


def test_export_batches_splits_sample(tmp_path: Path) -> None:
    sample = draw(candidate_pool(catalog_frame(), catalog_frame(0)), size=30, seed=1)

    count = export_batches(sample, tmp_path, batch_size=25)

    assert count == 2
    second = (tmp_path / "train_batch02.md").read_text(encoding="utf-8")
    assert second.count("### ann_id") == 5


def test_near_duplicates_catch_same_tea_from_another_year() -> None:
    references = ["2021 Lumber Slut raw puerh, thick camphor and pine"]
    texts = [
        "2023 Lumber Slut raw puerh, thick camphor and pine",
        "Jasmine green tea with a light floral finish",
    ]

    assert near_duplicates(texts, references, threshold=0.7) == [True, False]
