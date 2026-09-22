"""Collect community flavour labels for teas from Steepster.

Steepster is the only source found during the 2026-09-22 survey where a tea's
flavour descriptors are recorded as a separate field alongside its prose. Those
pairs are what makes a descriptor extractor measurable, so this scraper keeps the
structured fields and the note previews, and deliberately does not follow the
"Read full tasting note" links: full notes cost twelve times more requests and are
mostly diary entries rather than tasting language.

The run is resumable. Both phases append to their output file and skip work that
is already recorded, so an interrupted run continues where it stopped.

Politeness: robots.txt asks for Crawl-Delay 10, which this script honours. That
sets the wall-clock cost, not the hardware, so there is nothing to gain from
running it on a bigger machine.

Run: python scripts/scrape_steepster.py [--teas 550] [--listing-pages 3]
"""

from __future__ import annotations

import argparse
import html as htmllib
import json
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

BASE = "https://steepster.com"
USER_AGENT = "Mozilla/5.0 (compatible; ArtificialSommelier-research/0.1)"
CRAWL_DELAY = 10.0
OUT_DIR: Path = Path(__file__).resolve().parents[1] / "data" / "raw" / "steepster"
URLS_FILE = OUT_DIR / "urls.txt"
TEAS_FILE = OUT_DIR / "teas.jsonl"

TYPE_FILTERS: tuple[str, ...] = (
    "Black",
    "Green",
    "Oolong",
    "White",
    "Yellow",
    "Matcha",
    "Chai",
    "Flavored",
    "Herbal",
    "Rooibos",
    "Honeybush",
    "Fruit",
    "Spice",
    "Flowering",
    "Purple",
    "Guayusa",
    "Yaupon",
    "Kombucha",
    "Bubble+Tea",
    "Dark%2FHeicha",
    "Pu%27erh",
    "Pu%27erh+%28Sheng%29",
    "Pu%27erh+%28Shou%29",
    "Yerba+Mat%C3%A9",
)

TEA_LINK = re.compile(r"href='(/teas/[^']+/[0-9]+-[^']+)'")
H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
PREVIEW = re.compile(r"<blockquote>\s*(.*?)\s*<a href='[^']*'>Read full", re.S)
RATING = re.compile(r"<span itemprop='ratingValue'>([0-9]+)</span>")
NOTE_TOTAL = re.compile(r"([0-9,]+)\s+[Tt]asting [Nn]otes")


def clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def get(url: str, attempts: int = 4) -> str | None:
    """Fetch a page, retrying with growing backoff on network failures.

    Args:
        url: str - absolute URL to fetch
        attempts: int - how many times to try before giving up

    Return:
        str | None: decoded HTML, or None when every attempt failed
    """
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(f"    retry {attempt + 1}/{attempts}: {type(error).__name__}", flush=True)
            time.sleep(6 * (attempt + 1))
    return None


def dl_field(page: str, label: str) -> str | None:
    """Read one <dt>label</dt><dd>value</dd> pair from the tea description list.

    Steepster marks an unfilled field with class='empty' and the text
    "Not available", so those are reported as None rather than as a value.

    Args:
        page: str - full tea page HTML
        label: str - the <dt> caption to look up

    Return:
        str | None: the value, or None when the field is empty or absent
    """
    match = re.search(rf"<dt>{re.escape(label)}</dt>\s*<dd([^>]*)>(.*?)</dd>", page, re.S)
    if not match or "empty" in match.group(1):
        return None
    return clean(match.group(2)) or None


@dataclass(frozen=True)
class SteepsterTea:
    url: str
    name: str
    tea_type: str | None
    flavors: list[str]
    ingredients: str | None
    caffeine: str | None
    note_previews: list[str]
    note_ratings: list[int]
    notes_total: int | None


def parse_tea(url: str, page: str) -> SteepsterTea:
    heading = H1.search(page)
    flavors = dl_field(page, "Flavors")
    previews = [clean(q) for q in PREVIEW.findall(page)]
    total = NOTE_TOTAL.search(clean(page))
    return SteepsterTea(
        url=url,
        name=clean(heading.group(1)) if heading else "",
        tea_type=dl_field(page, "Tea type"),
        flavors=[f.strip() for f in flavors.split(",") if f.strip()] if flavors else [],
        ingredients=dl_field(page, "Ingredients"),
        caffeine=dl_field(page, "Caffeine"),
        note_previews=[p for p in previews if len(p) > 40],
        note_ratings=[int(r) for r in RATING.findall(page)],
        notes_total=int(total.group(1).replace(",", "")) if total else None,
    )


def collect_urls(listing_pages: int) -> list[str]:
    """Walk the type-filtered listings and record every tea URL seen.

    Args:
        listing_pages: int - how many pages to read per type filter

    Return:
        list[str]: absolute tea URLs, de-duplicated, in discovery order
    """
    known = URLS_FILE.read_text(encoding="utf-8").split() if URLS_FILE.exists() else []
    seen = dict.fromkeys(known)
    for tea_type in TYPE_FILTERS:
        for page_number in range(1, listing_pages + 1):
            page = get(f"{BASE}/teas?{tea_type}=on&page={page_number}")
            time.sleep(CRAWL_DELAY)
            if page is None:
                continue
            found = [BASE + path for path in TEA_LINK.findall(page)]
            before = len(seen)
            seen.update(dict.fromkeys(found))
            print(f"  {tea_type:<24} page {page_number}: +{len(seen) - before}", flush=True)
            if not found:
                break
    URLS_FILE.write_text("\n".join(seen), encoding="utf-8")
    return list(seen)


def read_scraped() -> list[dict]:
    if not TEAS_FILE.exists():
        return []
    lines = TEAS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def scrape_teas(urls: list[str], target_with_flavors: int) -> None:
    """Fetch tea pages until enough of them carry flavour labels.

    Args:
        urls: list[str] - candidate tea URLs
        target_with_flavors: int - stop once this many labelled teas exist
    """
    scraped = read_scraped()
    already = {row["url"] for row in scraped}
    labelled = sum(1 for row in scraped if row["flavors"])
    pending = [u for u in urls if u not in already]
    random.Random(0).shuffle(pending)
    print(
        f"\nalready fetched {len(already)} ({labelled} labelled), pending {len(pending)}",
        flush=True,
    )

    with TEAS_FILE.open("a", encoding="utf-8") as sink:
        for index, url in enumerate(pending, 1):
            if labelled >= target_with_flavors:
                print(f"reached target of {target_with_flavors} labelled teas", flush=True)
                return
            page = get(url)
            time.sleep(CRAWL_DELAY)
            if page is None:
                continue
            tea = parse_tea(url, page)
            sink.write(json.dumps(asdict(tea), ensure_ascii=False) + "\n")
            sink.flush()
            if tea.flavors:
                labelled += 1
            print(
                f"[{index}/{len(pending)}] labelled={labelled:<4} "
                f"{tea.name[:38]:<38} flavors={len(tea.flavors)}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teas", type=int, default=320, help="target count of labelled teas")
    parser.add_argument("--listing-pages", type=int, default=3, help="listing pages per type")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("phase 1: enumerating tea urls", flush=True)
    urls = collect_urls(args.listing_pages)
    print(f"\n{len(urls)} unique tea urls known", flush=True)
    print("phase 2: fetching tea pages", flush=True)
    scrape_teas(urls, args.teas)
    print(f"\ndone -> {TEAS_FILE}", flush=True)


if __name__ == "__main__":
    main()
