"""Turn the Steepster scrape into a descriptor vocabulary and an evaluation set.

Two artefacts come out of here:

- `tea_descriptors.json`: every flavour term the Steepster community attached to a
  tea, with how often it was used. This is the vocabulary a descriptor extractor
  works against, and it is community-authored rather than invented by us.
- `tea_descriptor_eval.parquet`: teas that carry both prose and flavour labels.
  Each row is one (text, expected descriptors) pair, which is what makes an
  extractor measurable. Nothing else in the project carries such labels.

The catalogue in `tea_catalog.parquet` shares almost no products with Steepster
(a 50-tea sample matched 2 percent by name), so these files are not a join onto
the catalogue. They are a vocabulary and a yardstick that apply to it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
SCRAPE: Path = ROOT / "data" / "raw" / "steepster" / "teas.jsonl"
OUT_DIR: Path = ROOT / "data" / "processed"

MIN_TEXT_CHARS = 120
MIN_TERM_USES = 2


def load_scrape(path: Path = SCRAPE) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def normalise_term(term: str) -> str:
    cleaned = re.sub(r"\s+", " ", term.strip().lower())
    return re.sub(r"[^a-z' -]", "", cleaned).strip()


def build_vocabulary(rows: list[dict]) -> dict[str, object]:
    """Count how often each flavour term was applied across scraped teas.

    Args:
        rows: list[dict] - scraped Steepster tea records

    Return:
        dict: the vocabulary payload, terms sorted by descending use
    """
    counter: Counter[str] = Counter()
    for row in rows:
        for raw_term in row.get("flavors") or []:
            term = normalise_term(raw_term)
            if term:
                counter[term] += 1
    kept = {term: n for term, n in counter.most_common() if n >= MIN_TERM_USES}
    return {
        "source": "steepster.com community flavour tags",
        "teas_scraped": len(rows),
        "teas_with_labels": sum(1 for r in rows if r.get("flavors")),
        "terms_total": len(counter),
        "terms_kept": len(kept),
        "min_uses_to_keep": MIN_TERM_USES,
        "terms": kept,
    }


def build_eval_set(rows: list[dict]) -> pd.DataFrame:
    """Pair each labelled tea's prose with the descriptors people assigned to it.

    Args:
        rows: list[dict] - scraped Steepster tea records

    Return:
        pd.DataFrame: one row per labelled tea that also has usable text
    """
    records = []
    for row in rows:
        terms = [normalise_term(t) for t in (row.get("flavors") or [])]
        terms = [t for t in terms if t]
        text = " ".join(row.get("note_previews") or [])
        if not terms or len(text) < MIN_TEXT_CHARS:
            continue
        ratings = row.get("note_ratings") or []
        records.append(
            {
                "steepster_url": row["url"],
                "name": row["name"],
                "tea_type": row.get("tea_type"),
                "text": text,
                "text_chars": len(text),
                "expected_descriptors": terms,
                "n_expected": len(terms),
                "ingredients": row.get("ingredients"),
                "notes_total": row.get("notes_total"),
                "mean_rating": sum(ratings) / len(ratings) if ratings else None,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    rows = load_scrape()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vocabulary = build_vocabulary(rows)
    vocab_path = OUT_DIR / "tea_descriptors.json"
    vocab_path.write_text(json.dumps(vocabulary, ensure_ascii=False, indent=1), encoding="utf-8")

    evaluation = build_eval_set(rows)
    eval_path = OUT_DIR / "tea_descriptor_eval.parquet"
    evaluation.to_parquet(eval_path, index=False)

    print(f"scraped teas:        {vocabulary['teas_scraped']}")
    print(f"with flavour labels: {vocabulary['teas_with_labels']}")
    print(f"vocabulary:          {vocabulary['terms_kept']} terms -> {vocab_path}")
    print(f"evaluation pairs:    {len(evaluation)} -> {eval_path}")


if __name__ == "__main__":
    main()
