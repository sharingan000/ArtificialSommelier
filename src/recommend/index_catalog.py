"""Build descriptor profiles of the whole catalogue with a registered extractor.

Usage: python -m src.recommend.index_catalog CATALOG.parquet [--model-version N]

The job loads the model once (by alias, or an explicit version for comparisons),
scores every description in batches and replaces that version's profiles in one
transaction, so the API never sees a half-indexed catalogue.
"""

import argparse
import asyncio
import math
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.pipeline.model import LoadedModel, load_from_registry
from src.pipeline.source import TEXT_LIMIT
from src.pipeline.storage import close_pool, create_pool
from src.recommend.catalog import CatalogStore, ProfileRow
from src.recommend.ranking import TeaCard
from src.telemetry import telemetry
from src.web.logging import configure_logging, log_event
from src.web.settings import Settings

BATCH_SIZE: int = 500


def optional_float(value: object) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)  # type: ignore[arg-type]


def optional_text(value: object) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def read_catalog(path: Path) -> tuple[list[TeaCard], dict[str, str], dict[str, str]]:
    """Read catalogue cards, display descriptions and model input texts.

    Args:
        path: Path - parquet catalogue

    Return:
        tuple[list[TeaCard], dict[str, str], dict[str, str]]: cards, descriptions, model texts
    """
    frame = pd.read_parquet(path)
    cards: list[TeaCard] = []
    descriptions: dict[str, str] = {}
    texts: dict[str, str] = {}
    for row in frame.to_dict("records"):
        tea_id = str(row["tea_id"])
        cards.append(
            TeaCard(
                tea_id=tea_id,
                name=str(row["name"]),
                brand=optional_text(row.get("brand")),
                category=optional_text(row.get("category")) or "unknown",
                vendor_site=str(row["vendor_site"]),
                price=optional_float(row.get("price")),
                price_currency=optional_text(row.get("price_currency")),
                grams=optional_float(row.get("grams")),
                in_stock=bool(row.get("in_stock")),
                source_url=str(row["source_url"]),
            )
        )
        description = optional_text(row.get("description")) or ""
        descriptions[tea_id] = optional_text(row.get("description_flavor")) or description
        parts = (str(row["name"]), description)
        texts[tea_id] = " ".join(part for part in parts if part)[:TEXT_LIMIT].strip()
    return cards, descriptions, texts


def profile(model: LoadedModel, texts: dict[str, str]) -> list[ProfileRow]:
    ids = list(texts)
    rows: list[ProfileRow] = []
    for start in range(0, len(ids), BATCH_SIZE):
        batch = ids[start : start + BATCH_SIZE]
        scores = model.predictor.predict([texts[tea_id] for tea_id in batch])
        rows.extend(
            ProfileRow(tea_id=tea_id, descriptors={d: float(s) for d, s in result.items()})
            for tea_id, result in zip(batch, scores, strict=True)
        )
    return rows


async def index_catalog(settings: Settings, path: Path, model_version: str | None) -> int:
    started = perf_counter()
    cards, descriptions, texts = read_catalog(path)
    model = await asyncio.to_thread(load_from_registry, settings, model_version)
    log_event("catalog_index_started", teas=len(cards), **model.info.model_dump())
    rows = await asyncio.to_thread(profile, model, texts)
    pool = await create_pool(settings)
    try:
        store = CatalogStore(pool, settings.db_timeout_seconds)
        await store.ensure_schema()
        stored = await store.save(cards, descriptions, rows, model.info.name, model.info.version)
    finally:
        await close_pool(pool, settings.db_timeout_seconds)
    log_event(
        "catalog_index_finished",
        teas=len(cards),
        profiles=stored,
        empty_profiles=sum(1 for row in rows if not row.descriptors),
        model_version=model.info.version,
        duration_ms=round((perf_counter() - started) * 1000, 3),
    )
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description="Index catalogue descriptor profiles")
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--model-version", default=None)
    arguments = parser.parse_args()
    settings = Settings()
    configure_logging()
    telemetry.start("indexer", settings.version)
    try:
        asyncio.run(index_catalog(settings, arguments.catalog, arguments.model_version))
    finally:
        telemetry.stop()


if __name__ == "__main__":
    main()
