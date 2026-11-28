import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from pydantic import SecretStr

from src.pipeline.model import LoadedModel, ModelInfo
from src.recommend import index_catalog
from src.recommend.catalog import CatalogProvider, CatalogStore, ProfileRow
from src.recommend.index_catalog import BATCH_SIZE, profile, read_catalog
from src.recommend.ranking import CatalogIndex
from src.web.settings import Settings
from tests.agent_fakes import make_index


class KeywordPredictor:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def predict(self, model_input: list[str]) -> list[dict[str, float]]:
        self.batches.append(len(model_input))
        return [{"floral": 1.0} if "floral" in text else {} for text in model_input]


def loaded(predictor: KeywordPredictor) -> LoadedModel:
    info = ModelInfo(name="tea-descriptor-extractor", alias="none", version="5", run_id="r1")
    return LoadedModel(info=info, predictor=predictor)


@pytest.fixture
def catalog_file(tmp_path: Path) -> Path:
    path = tmp_path / "catalog.parquet"
    pd.DataFrame(
        [
            {
                "tea_id": "a:1",
                "name": "Floral Oolong",
                "brand": "Shop A",
                "category": "oolong",
                "vendor_site": "a.example",
                "price": 12.5,
                "price_currency": "USD",
                "grams": 50.0,
                "in_stock": True,
                "source_url": "https://a.example/1",
                "description": "A floral cup.",
                "description_flavor": "floral and sweet",
            },
            {
                "tea_id": "b:2",
                "name": "Plain Green",
                "brand": None,
                "category": None,
                "vendor_site": "b.example",
                "price": float("nan"),
                "price_currency": None,
                "grams": float("nan"),
                "in_stock": False,
                "source_url": "https://b.example/2",
                "description": None,
                "description_flavor": None,
            },
        ]
    ).to_parquet(path)
    return path


def test_read_catalog_normalises_missing_values(catalog_file: Path) -> None:
    cards, descriptions, texts = read_catalog(catalog_file)

    assert cards[0].price == 12.5 and cards[0].brand == "Shop A"
    assert cards[1].price is None and cards[1].brand is None
    assert cards[1].category == "unknown"
    assert descriptions == {"a:1": "floral and sweet", "b:2": ""}
    assert texts["a:1"] == "Floral Oolong A floral cup."


def test_profiles_are_computed_in_batches() -> None:
    predictor = KeywordPredictor()
    texts = {f"t{i}": "floral" if i % 2 else "plain" for i in range(BATCH_SIZE + 3)}

    rows = profile(loaded(predictor), texts)

    assert predictor.batches == [BATCH_SIZE, 3]
    assert rows[1] == ProfileRow("t1", {"floral": 1.0})
    assert rows[0].descriptors == {}


def test_index_job_stores_profiles_of_the_loaded_version(
    catalog_file: Path, clean_app_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictor = KeywordPredictor()
    saved: dict[str, Any] = {}

    async def save(
        self: CatalogStore, teas: Any, descriptions: Any, rows: Any, name: str, version: str
    ) -> int:
        saved.update(teas=len(teas), rows=list(rows), name=name, version=version)
        return len(saved["rows"])

    pool = MagicMock()
    pool.close = AsyncMock()
    monkeypatch.setattr(
        index_catalog, "load_from_registry", lambda settings, version: loaded(predictor)
    )
    monkeypatch.setattr(index_catalog, "create_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(CatalogStore, "ensure_schema", AsyncMock())
    monkeypatch.setattr(CatalogStore, "save", save)
    settings = Settings(_env_file=None, db_password=SecretStr("unused"))

    stored = asyncio.run(index_catalog.index_catalog(settings, catalog_file, "5"))

    assert stored == 2
    assert saved["version"] == "5"
    assert saved["rows"][0].descriptors == {"floral": 1.0}
    pool.close.assert_awaited_once()


class StubStore:
    def __init__(self, results: list[Any]) -> None:
        self.results = results
        self.calls: list[tuple[str, str | None]] = []

    async def load_index(self, model_name: str, model_version: str | None = None) -> CatalogIndex:
        self.calls.append((model_name, model_version))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_provider_retries_only_after_its_interval() -> None:
    store = StubStore([OSError("down"), make_index("7")])
    provider = CatalogProvider(store, "model", "7", retry_seconds=0.05)  # type: ignore[arg-type]

    async def scenario() -> None:
        assert await provider.get() is None
        assert await provider.get() is None
        await asyncio.sleep(0.06)
        index = await provider.get()
        assert index is not None and index.model_version == "7"
        assert await provider.get() is index

    asyncio.run(scenario())
    assert store.calls == [("model", "7"), ("model", "7")]


def test_provider_reports_an_empty_catalogue() -> None:
    provider = CatalogProvider(StubStore([CatalogIndex([], "none")]), "model")  # type: ignore[arg-type]

    assert asyncio.run(provider.get()) is None


def test_store_builds_the_index_from_rows() -> None:
    record = {
        "tea_id": "a:1",
        "name": "Floral Oolong",
        "brand": None,
        "category": "oolong",
        "vendor_site": "a.example",
        "price": None,
        "price_currency": None,
        "grams": None,
        "in_stock": True,
        "source_url": "https://a.example/1",
        "description": "floral",
        "descriptors": json.dumps({"floral": 1.0, "smoky": 0.0}),
    }
    pool = MagicMock()
    pool.fetchval = AsyncMock(return_value="5")
    pool.fetch = AsyncMock(return_value=[record])
    store = CatalogStore(pool, 1.0)

    index = asyncio.run(store.load_index("model"))

    assert index.model_version == "5"
    assert index.by_id["a:1"].descriptors == frozenset({"floral"})


def test_store_without_profiles_returns_an_empty_index() -> None:
    pool = MagicMock()
    pool.fetchval = AsyncMock(return_value=None)

    index = asyncio.run(CatalogStore(pool, 1.0).load_index("model"))

    assert index.teas == [] and index.model_version == "none"
