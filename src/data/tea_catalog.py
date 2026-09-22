"""Build a normalised tea catalogue from raw Shopify storefront dumps."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "raw" / "tea_vendors"
OUT_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "processed"

NON_TEA_TYPE = re.compile(
    r"tea ?ware|pottery|yixing|jian ?shui|non[- ]tea|accessor|ceramic|book|cloth|tray|"
    r"kettle|gaiwan|cup|mug|pitcher|strainer|infuser|filter|scale|timer|apparel|"
    r"gift|merch|sticker|poster|puzzle|candle|honey|sugar|syrup|bowl|jar|tin$|"
    r"\bset\b|bundle|sampler|table ?top|label|packaging|service|snack|sweet|food|"
    r"seaweed|spoon|coaster|dish|subscription|club|card|apron|towel|stand|"
    r"furniture|glass|iron|bamboo ware|matcha ?ware|storage|lecture|lesson|course|"
    r"\bmat\b|kyusu|chazutsu|houhin|shiboridashi|\bbowl\b|judging",
    re.I,
)
NON_TEA_TITLE = re.compile(
    r"gift card|gift set|teapot|gaiwan|\bcup\b|\bmug\b|strainer|infuser|kettle|tray|"
    r"tongs|scoop|pitcher|cha ?hai|puzzle|sticker|t-shirt|hoodie|tote|apron|"
    r"\bsampler\b|sample (set|pack)|advent calendar|\bcoaster|\bdish\b|\bspoon\b|"
    r"resealable|stand-?up bag|custom printed|\bvarnis|tea set|assorted|"
    r"discovery (box|set)|starter (kit|set)|\bkit\b|teaclub|tea club|parcel|"
    r"subscription|\bbundle\b|duos? for|\bcoffret\b|assortiment|gift box|"
    r"\bfilter bags?\b|\bwhisk\b|chasen|chashaku|\btimer\b|\bscale\b|\bcanister\b|"
    r"\bbowl\b|\bplate\b|\bvase\b|\bjar\b|wood ?fired|\bkiln\b|porcelain|stoneware|"
    r"tea ?mat\b|kyusu|chazutsu|houhin|shiboridashi|\bdojo\b|lesson|"
    r"juice drink|\bsyrup\b|\bcandy\b|\bteapot\b|tea ?pot\b|\bcozy\b|cosy|"
    r"kimono|\bsash\b|\bcaddy\b|\btrivet\b|\bcoaster|\bempty\b|"
    r"\bnoodles?\b|\bsoba\b",
    re.I,
)
TEA_EVIDENCE = re.compile(
    r"\btea\b|\bcha\b|pu-?'?erh|puer|oolong|matcha|sencha|gyokuro|rooibos|tisane|"
    r"herbal|chai|infusion|genmaicha|hojicha|bancha|kukicha|shincha|\bleaf\b|"
    r"\bleaves\b|steep|brew|infuse",
    re.I,
)

CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("puerh_raw", re.compile(r"raw pu-?'?erh|raw puer|sheng|生普", re.I)),
    ("puerh_ripe", re.compile(r"ripe pu-?'?erh|ripe puer|shou|shu pu|熟普", re.I)),
    ("puerh", re.compile(r"pu-?'?erh|puer", re.I)),
    ("heicha", re.compile(r"hei ?cha|dark tea|liu ?bao|fu ?brick", re.I)),
    ("matcha", re.compile(r"matcha", re.I)),
    ("green", re.compile(r"green|sencha|gyokuro|bancha|hojicha|genmaicha|kukicha|longjing", re.I)),
    (
        "oolong",
        re.compile(
            r"oolong|wulong|dan ?cong|dancong|tieguanyin|tie guan|wuyi|yancha|rou ?gui|"
            r"shui ?xian|dong ?ding|alishan|jin ?xuan|gaoshan|mi lan xiang|ya shi|"
            r"xiang(?! ?dong)",
            re.I,
        ),
    ),
    ("white", re.compile(r"white tea|\bwhite\b|silver needle|bai ?mu ?dan|shou ?mei", re.I)),
    ("yellow", re.compile(r"yellow tea|\byellow\b", re.I)),
    ("black", re.compile(r"black tea|\bblack\b|hong ?cha|red tea|assam|darjeeling|ceylon", re.I)),
    ("chai", re.compile(r"chai|masala", re.I)),
    ("rooibos", re.compile(r"rooibos|honeybush", re.I)),
    ("mate", re.compile(r"\bmate\b|yerba|guayusa", re.I)),
    (
        "herbal",
        re.compile(
            r"herbal|tisane|infusion|botanical|fruit tea|caffeine[- ]free|chamomile|"
            r"mint|ginger|hibiscus|lemongrass|wellness|wellbeing|balanc|detox|calm|sleep",
            re.I,
        ),
    ),
    ("flavored", re.compile(r"flavou?red|blend|scented|earl grey|jasmine", re.I)),
)

PRODUCTION_MARKERS = re.compile(
    r"(net weight|product name|production quantity|produced by|packaging|"
    r"shipping|free delivery|dimensions|\bsku\b|item number|barcode|"
    r"water temp\w*|brewing (guide|instruction|method)|steeping (guide|instruction)|"
    r"how to (brew|steep|prepare)|use \d+ ?g|\d+ ?g per|per (cup|serving|pot)|"
    r"\d+ ?(ml|oz|g|grams|gr)\b|\d+ ?°|\d+ ?(seconds|sec|minutes|min)\b|"
    r"best (before|by)|store in|keep (away|refrigerated)|shelf life|"
    r"subscribe|newsletter|follow us|click here|read more|add to cart|"
    r"©|all rights reserved|return policy)",
    re.I,
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

TAG_NAMESPACES: dict[str, str] = {
    "Region": "region",
    "Sub-Region": "sub_region",
    "Producer": "producer",
    "Year of Production": "harvest_year",
    "Shape": "shape",
    "Storage Type": "storage_type",
    "Tea Type": "vendor_tea_type",
    "Harvest & Season": "harvest_season",
    "Pu-erh Harvest Season": "harvest_season",
}

YEAR_RE = re.compile(r"\b(19[5-9][0-9]|20[0-4][0-9])\b")


def strip_html(raw: str | None) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw or "", flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</p>|</li>|</div>", "\n", text, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"[ \t]+", " ", text).strip()


def split_flavor_text(description: str) -> str:
    """Drop lines that read as production metadata rather than flavour prose.

    Args:
        description: str - plain-text product description

    Return:
        str: the subset of lines that describe taste, aroma or experience
    """
    kept: list[str] = []
    for chunk in SENTENCE_SPLIT.split(description):
        sentence = chunk.strip()
        if len(sentence) < 20 or PRODUCTION_MARKERS.search(sentence):
            continue
        if sum(char.isdigit() for char in sentence) > len(sentence) * 0.15:
            continue
        kept.append(sentence)
    return " ".join(kept)


def classify(*sources: str | None) -> str:
    haystack = " ".join(s for s in sources if s)
    for name, pattern in CATEGORY_RULES:
        if pattern.search(haystack):
            return name
    return "unknown"


def parse_tags(tags: list[str]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    free: list[str] = []
    for tag in tags:
        key, sep, value = tag.partition("_")
        if sep and key in TAG_NAMESPACES:
            fields.setdefault(TAG_NAMESPACES[key], value)
        else:
            free.append(tag)
    if "harvest_year" not in fields:
        years = [int(m) for tag in free for m in YEAR_RE.findall(tag)]
        if years:
            fields["harvest_year"] = str(max(years))
    return fields | {"free_tags": free}


def pick_variant(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the variant that best represents the product's unit price.

    Args:
        variants: list[dict] - Shopify variant records

    Return:
        dict: price, weight and availability for the largest priced variant
    """
    usable = [v for v in variants if v.get("price") not in (None, "", "0.00")]
    if not usable:
        return {"price": None, "grams": None, "price_per_gram": None, "in_stock": False}
    best = max(usable, key=lambda v: float(v.get("grams") or 0))
    price = float(best["price"])
    grams = float(best.get("grams") or 0) or None
    return {
        "price": price,
        "grams": grams,
        "price_per_gram": round(price / grams, 4) if grams else None,
        "in_stock": any(v.get("available") for v in variants),
    }


@dataclass(frozen=True)
class CatalogRow:
    tea_id: str
    name: str
    vendor_site: str
    brand: str | None
    category: str
    vendor_tea_type: str | None
    description: str
    description_flavor: str
    description_chars: int
    flavor_chars: int
    region: str | None
    sub_region: str | None
    producer: str | None
    harvest_year: int | None
    harvest_season: str | None
    shape: str | None
    storage_type: str | None
    price: float | None
    price_currency: str | None
    grams: float | None
    price_per_gram: float | None
    in_stock: bool
    shop_country: str | None
    n_variants: int
    n_images: int
    free_tags: str
    source_url: str
    published_at: str | None
    retrieved_at: str


def is_tea(product: dict[str, Any]) -> bool:
    """Decide whether a storefront product is a drinkable tea.

    Args:
        product: dict - one Shopify product record

    Return:
        bool: True when the record looks like tea rather than ware, food or a bundle
    """
    product_type = product.get("product_type") or ""
    title = product.get("title") or ""
    if NON_TEA_TYPE.search(product_type) or NON_TEA_TITLE.search(title):
        return False
    if not (product_type or title):
        return False
    haystack = f"{title} {product_type} {' '.join(product.get('tags') or [])}"
    if TEA_EVIDENCE.search(haystack):
        return True
    return bool(TEA_EVIDENCE.search(strip_html(product.get("body_html"))[:600]))


def build_row(
    product: dict[str, Any], vendor_site: str, retrieved_at: str, shop: dict[str, Any]
) -> CatalogRow:
    description = strip_html(product.get("body_html"))
    flavor = split_flavor_text(description)
    tags = parse_tags(product.get("tags") or [])
    variant = pick_variant(product.get("variants") or [])
    year = tags.get("harvest_year")
    return CatalogRow(
        tea_id=f"{vendor_site}:{product.get('handle') or product.get('id')}",
        name=(product.get("title") or "").strip(),
        vendor_site=vendor_site,
        brand=(product.get("vendor") or None),
        category=classify(
            product.get("product_type"),
            tags.get("vendor_tea_type"),
            " ".join(tags["free_tags"]),
            product.get("title"),
        ),
        vendor_tea_type=tags.get("vendor_tea_type") or product.get("product_type") or None,
        description=description,
        description_flavor=flavor,
        description_chars=len(description),
        flavor_chars=len(flavor),
        region=tags.get("region"),
        sub_region=tags.get("sub_region"),
        producer=tags.get("producer"),
        harvest_year=int(year) if year and year.isdigit() else None,
        harvest_season=tags.get("harvest_season"),
        shape=tags.get("shape"),
        storage_type=tags.get("storage_type"),
        price=variant["price"],
        price_currency=shop.get("currency"),
        grams=variant["grams"],
        price_per_gram=variant["price_per_gram"],
        in_stock=variant["in_stock"],
        shop_country=shop.get("country"),
        n_variants=len(product.get("variants") or []),
        n_images=len(product.get("images") or []),
        free_tags="|".join(tags["free_tags"]),
        source_url=f"https://{vendor_site}/products/{product.get('handle', '')}",
        published_at=product.get("published_at"),
        retrieved_at=retrieved_at,
    )


def build(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    retrieved_at = datetime.now(UTC).isoformat()
    rows: list[CatalogRow] = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name.endswith(".meta.json"):
            continue
        products = json.loads(path.read_text(encoding="utf-8"))
        meta_path = path.with_suffix(".meta.json")
        shop = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        rows.extend(build_row(p, path.stem, retrieved_at, shop) for p in products if is_tea(p))
    frame = pd.DataFrame([r.__dict__ for r in rows])
    frame = frame[frame["description_chars"] >= 50]
    frame = frame.drop_duplicates(subset=["vendor_site", "name"])
    return frame.reset_index(drop=True)


def main() -> None:
    frame = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "tea_catalog.parquet"
    frame.to_parquet(target, index=False)
    print(f"{len(frame)} teas -> {target}")


if __name__ == "__main__":
    main()
