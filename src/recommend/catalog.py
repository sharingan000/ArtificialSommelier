"""Catalogue teas and their descriptor profiles in PostgreSQL.

Profiles are keyed by the registered model version that produced them, so the
service and the evaluation can say which extractor stands behind a ranking, and
two versions can be compared on the same catalogue.
"""

import asyncio
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import monotonic

import asyncpg

from src.recommend.ranking import CatalogIndex, IndexedTea, TeaCard
from src.web.logging import log_event

SCHEMA_LOCK_KEY: int = 4_242_002
DESCRIPTION_LIMIT: int = 2000

SCHEMA: str = """
CREATE TABLE IF NOT EXISTS teas (
    tea_id text PRIMARY KEY,
    name text NOT NULL,
    brand text,
    category text NOT NULL,
    vendor_site text NOT NULL,
    price double precision,
    price_currency text,
    grams double precision,
    in_stock boolean NOT NULL,
    source_url text NOT NULL,
    description text NOT NULL DEFAULT '',
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS tea_profiles (
    tea_id text NOT NULL REFERENCES teas ON DELETE CASCADE,
    model_name text NOT NULL,
    model_version text NOT NULL,
    descriptors jsonb NOT NULL,
    indexed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tea_id, model_name, model_version)
);
"""

UPSERT_TEA: str = """
INSERT INTO teas (tea_id, name, brand, category, vendor_site, price, price_currency, grams,
                  in_stock, source_url, description)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
ON CONFLICT (tea_id) DO UPDATE
SET name = EXCLUDED.name, brand = EXCLUDED.brand, category = EXCLUDED.category,
    vendor_site = EXCLUDED.vendor_site, price = EXCLUDED.price,
    price_currency = EXCLUDED.price_currency, grams = EXCLUDED.grams,
    in_stock = EXCLUDED.in_stock, source_url = EXCLUDED.source_url,
    description = COALESCE(NULLIF(EXCLUDED.description, ''), teas.description),
    updated_at = now()
"""

INSERT_PROFILE: str = """
INSERT INTO tea_profiles (tea_id, model_name, model_version, descriptors)
VALUES ($1, $2, $3, $4::jsonb)
"""

LATEST_VERSION: str = """
SELECT model_version FROM tea_profiles
WHERE model_name = $1
GROUP BY model_version
ORDER BY max(indexed_at) DESC
LIMIT 1
"""

SELECT_INDEX: str = """
SELECT t.tea_id, t.name, t.brand, t.category, t.vendor_site, t.price, t.price_currency,
       t.grams, t.in_stock, t.source_url, t.description, p.descriptors
FROM teas t
JOIN tea_profiles p ON p.tea_id = t.tea_id
WHERE p.model_name = $1 AND p.model_version = $2
ORDER BY t.tea_id
"""


@dataclass(frozen=True)
class ProfileRow:
    tea_id: str
    descriptors: dict[str, float]


class CatalogStore:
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

    async def save(
        self,
        teas: Sequence[TeaCard],
        descriptions: dict[str, str],
        profiles: Iterable[ProfileRow],
        model_name: str,
        model_version: str,
    ) -> int:
        """Upsert the catalogue and replace the profiles of one model version atomically.

        Args:
            teas: Sequence[TeaCard] - catalogue rows
            descriptions: dict[str, str] - description text per tea_id
            profiles: Iterable[ProfileRow] - descriptors per tea from the model
            model_name: str - registered model name
            model_version: str - registered model version that produced the profiles

        Return:
            int: number of stored profiles
        """
        rows = [
            (
                tea.tea_id,
                tea.name,
                tea.brand,
                tea.category,
                tea.vendor_site,
                tea.price,
                tea.price_currency,
                tea.grams,
                tea.in_stock,
                tea.source_url,
                descriptions.get(tea.tea_id, "")[:DESCRIPTION_LIMIT],
            )
            for tea in teas
        ]
        profile_rows = [
            (row.tea_id, model_name, model_version, json.dumps(row.descriptors)) for row in profiles
        ]
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.executemany(UPSERT_TEA, rows)
            await connection.execute(
                "DELETE FROM tea_profiles WHERE model_name = $1 AND model_version = $2",
                model_name,
                model_version,
            )
            await connection.executemany(INSERT_PROFILE, profile_rows)
        return len(profile_rows)

    async def latest_version(self, model_name: str) -> str | None:
        version = await self.pool.fetchval(LATEST_VERSION, model_name, timeout=self.timeout_seconds)
        return None if version is None else str(version)

    async def load_index(self, model_name: str, model_version: str | None = None) -> CatalogIndex:
        """Read every profiled tea of one model version into a CatalogIndex.

        Args:
            model_name: str - registered model name
            model_version: str | None - explicit version, or the most recently indexed one

        Return:
            CatalogIndex: ranking index; empty when nothing has been indexed
        """
        version = model_version or await self.latest_version(model_name)
        if version is None:
            return CatalogIndex([], "none")
        records = await self.pool.fetch(SELECT_INDEX, model_name, version)
        teas = [
            IndexedTea(
                card=TeaCard(
                    tea_id=record["tea_id"],
                    name=record["name"],
                    brand=record["brand"],
                    category=record["category"],
                    vendor_site=record["vendor_site"],
                    price=record["price"],
                    price_currency=record["price_currency"],
                    grams=record["grams"],
                    in_stock=record["in_stock"],
                    source_url=record["source_url"],
                ),
                descriptors=frozenset(
                    d for d, score in json.loads(record["descriptors"]).items() if score > 0
                ),
                description=record["description"],
            )
            for record in records
        ]
        return await asyncio.to_thread(CatalogIndex, teas, version)


class CatalogProvider:
    """Loads the index on first use and retries while the catalogue is not indexed yet."""

    def __init__(
        self,
        store: CatalogStore,
        model_name: str,
        model_version: str | None = None,
        retry_seconds: float = 30.0,
    ) -> None:
        self.store = store
        self.model_name = model_name
        self.model_version = model_version
        self.retry_seconds = retry_seconds
        self.index: CatalogIndex | None = None
        self.last_attempt: float | None = None
        self.lock = asyncio.Lock()

    async def get(self) -> CatalogIndex | None:
        if self.index is not None:
            return self.index
        async with self.lock:
            if self.index is not None:
                return self.index
            now = monotonic()
            if self.last_attempt is not None and now - self.last_attempt < self.retry_seconds:
                return None
            self.last_attempt = now
            try:
                index = await self.store.load_index(self.model_name, self.model_version)
            except (OSError, TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as error:
                log_event(
                    "catalog_load_failed", level=logging.WARNING, error_type=type(error).__name__
                )
                return None
            if not index.teas:
                log_event("catalog_not_indexed", level=logging.WARNING, model_name=self.model_name)
                return None
            log_event(
                "catalog_loaded",
                teas=len(index.teas),
                descriptors=len(index.vocabulary),
                model_version=index.model_version,
            )
            self.index = index
            return index
