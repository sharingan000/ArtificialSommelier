"""Download tea catalogues from Shopify storefronts into data/raw/tea_vendors.

Each storefront exposes its public catalogue at /products.json with pagination.
The robots.txt of these shops marks product and collection HTML as crawlable.

Run: python scripts/fetch_tea_vendors.py
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

OUT_DIR: Path = Path(__file__).resolve().parents[1] / "data" / "raw" / "tea_vendors"
USER_AGENT: str = "ArtificialSommelier-dataset-survey/0.1"
PAGE_SIZE: int = 250
MAX_PAGES: int = 25
PAUSE_SECONDS: float = 1.5

VENDORS: tuple[str, ...] = (
    "yunnansourcing.com",
    "white2tea.com",
    "teahabitat.com",
    "essenceoftea.com",
    "farmerleaf.com",
    "ippodotea.com",
    "yunomi.life",
    "what-cha.com",
    "eco-cha.com",
    "vahdam.com",
    "teabox.com",
    "goldentipstea.com",
    "artoftea.com",
    "harney.com",
    "thewhistlingkettle.com",
    "pekoetea.co.uk",
    "rishi-tea.com",
    "bellocq.com",
    "kusmitea.com",
    "teaforte.com",
    "davidstea.com",
)


def fetch_page(vendor: str, page: int, attempts: int = 3) -> list[dict] | None:
    """Read one page of a Shopify storefront catalogue.

    Args:
        vendor: str - storefront host name
        page: int - 1-based page number
        attempts: int - how many times to retry a failing request

    Return:
        list[dict] | None: the page's products, or None when every attempt failed
    """
    url = f"https://{vendor}/products.json?limit={PAGE_SIZE}&page={page}"
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
            return payload.get("products", [])
        except Exception as error:
            print(f"  retry {attempt + 1}/{attempts} {vendor} page {page}: {error}")
            time.sleep(4 * (attempt + 1))
    return None


def fetch_meta(vendor: str) -> dict:
    """Read a storefront's shop metadata, which carries its trading currency.

    Args:
        vendor: str - storefront host name

    Return:
        dict: the shop record, or an empty dict when the endpoint is unavailable
    """
    url = f"https://{vendor}/meta.json"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except Exception as error:
        print(f"  meta unavailable for {vendor}: {error}")
        return {}


def fetch_vendor(vendor: str) -> list[dict]:
    products: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        batch = fetch_page(vendor, page)
        if batch is None:
            break
        products.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
        time.sleep(PAUSE_SECONDS)
    return products


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for vendor in VENDORS:
        products = fetch_vendor(vendor)
        target = OUT_DIR / f"{vendor}.json"
        target.write_text(json.dumps(products, ensure_ascii=False), encoding="utf-8")
        meta = fetch_meta(vendor)
        (OUT_DIR / f"{vendor}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        total += len(products)
        print(f"{vendor:<22} {len(products)} products")
    print(f"total {total} products in {OUT_DIR}")


if __name__ == "__main__":
    main()
