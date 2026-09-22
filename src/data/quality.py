"""Data quality gate for the tea catalogue.

Each check states an expectation the downstream recommendation work relies on.
A failing check exits non-zero so a build can stop on it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CATALOG: Path = Path(__file__).resolve().parents[2] / "data" / "processed" / "tea_catalog.parquet"

KNOWN_CATEGORIES: frozenset[str] = frozenset(
    {
        "puerh_raw",
        "puerh_ripe",
        "puerh",
        "heicha",
        "matcha",
        "green",
        "oolong",
        "white",
        "yellow",
        "black",
        "chai",
        "rooibos",
        "mate",
        "herbal",
        "flavored",
        "unknown",
    }
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def check(name: str, passed: bool, detail: str) -> CheckResult:
    return CheckResult(name=name, passed=bool(passed), detail=detail)


def run_checks(frame: pd.DataFrame) -> list[CheckResult]:
    """Evaluate every catalogue expectation.

    Args:
        frame: pd.DataFrame - the built tea catalogue

    Return:
        list[CheckResult]: one result per expectation, in reporting order
    """
    size = len(frame)
    unknown_share = (frame["category"] == "unknown").mean()
    largest_category = frame["category"].value_counts(normalize=True).iloc[0]
    largest_vendor = frame["vendor_site"].value_counts(normalize=True).iloc[0]
    short_flavor = (frame["flavor_chars"] < 80).mean()
    duplicate_names = frame["name"].str.lower().str.strip().duplicated().mean()
    priced = frame[frame["price_per_gram"].notna()]
    limits = {"JPY": 20000.0, "KRW": 200000.0}
    ceiling = priced["price_currency"].map(limits).fillna(200.0)
    sane_price = priced["price_per_gram"].between(0.0001, ceiling).mean()
    currency_known = frame["price_currency"].notna().mean()
    return [
        check("catalog_size", size >= 5000, f"{size} позиций, ожидается не меньше 5000"),
        check("id_unique", frame["tea_id"].is_unique, "tea_id уникален"),
        check("name_filled", frame["name"].str.len().gt(0).all(), "название заполнено везде"),
        check(
            "categories_known",
            set(frame["category"]) <= KNOWN_CATEGORIES,
            f"неизвестные категории: {sorted(set(frame['category']) - KNOWN_CATEGORIES)}",
        ),
        check(
            "unknown_share",
            unknown_share <= 0.10,
            f"{unknown_share:.1%} без категории, порог 10%",
        ),
        check(
            "category_balance",
            largest_category <= 0.30,
            f"крупнейшая категория {largest_category:.1%}, порог 30%",
        ),
        check(
            "vendor_balance",
            largest_vendor <= 0.35,
            f"крупнейший магазин {largest_vendor:.1%}, порог 35%",
        ),
        check(
            "description_present",
            frame["description_chars"].ge(50).all(),
            "у всех позиций описание не короче 50 символов",
        ),
        check(
            "flavor_text_usable",
            short_flavor <= 0.15,
            f"{short_flavor:.1%} позиций с вкусовой частью короче 80 символов, порог 15%",
        ),
        check(
            "duplicate_names",
            duplicate_names <= 0.15,
            f"{duplicate_names:.1%} повторов названия между магазинами, порог 15%",
        ),
        check(
            "currency_known",
            currency_known >= 0.99,
            f"{currency_known:.1%} позиций с известной валютой магазина, порог 99%",
        ),
        check(
            "price_sane",
            sane_price >= 0.99,
            f"{sane_price:.1%} цен за грамм в разумных границах своей валюты, порог 99%",
        ),
        check(
            "source_url_present",
            frame["source_url"].str.startswith("https://").all(),
            "у каждой позиции есть ссылка на источник",
        ),
    ]


def main() -> None:
    frame = pd.read_parquet(CATALOG)
    results = run_checks(frame)
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"[{mark}] {result.name:<22} {result.detail}")
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} проверок пройдено")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
