"""Sample, export and assemble the descriptor training set.

The evaluation set (tea_descriptor_eval.parquet) stays the test set. This module
draws a separate, larger sample from the same catalogue population for training,
excluding every evaluation item and every description identical to one, so the
comparison with the dictionary baseline stays honest.

Annotation follows the same rules as the evaluation set
(docs/data/annotation-guideline.md); labels live in labels_train_batch*.jsonl.

Run:
    python -m src.data.descriptor_train sample
    python -m src.data.descriptor_train batches <output directory>
    python -m src.data.descriptor_train build
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.descriptor_eval import LABEL_DIR, OUT, ROOT, SAMPLE, TEXT_LIMIT, build

CATALOG: Path = ROOT / "data" / "processed" / "tea_catalog.parquet"
TRAIN_SAMPLE: Path = LABEL_DIR / "annotation_train_sample.parquet"
TRAIN_LABELS: str = "labels_train_batch*.jsonl"
TRAIN_OUT: Path = ROOT / "data" / "processed" / "tea_descriptor_train.parquet"

TRAIN_SIZE: int = 1200
FIRST_ANN_ID: int = 1001
MIN_PER_CATEGORY: int = 20
BATCH_SIZE: int = 25
SEED: int = 20261010
NEAR_DUPLICATE_JACCARD: float = 0.7
WORD: re.Pattern[str] = re.compile(r"[a-z0-9]+")
SAMPLE_COLUMNS: list[str] = [
    "ann_id",
    "tea_id",
    "name",
    "category",
    "vendor_site",
    "description_flavor",
]


def word_set(text: str) -> frozenset[str]:
    return frozenset(WORD.findall(text.lower()))


def near_duplicates(
    texts: Sequence[str], references: Sequence[str], threshold: float = NEAR_DUPLICATE_JACCARD
) -> list[bool]:
    """Flag texts whose word overlap with any reference text reaches the threshold.

    Exact matching misses the same tea sold under another year or package size, for
    example `2021 Lumber Slut` against `2023 Lumber Slut`; word Jaccard catches it.

    Args:
        texts: Sequence[str] - candidate texts
        references: Sequence[str] - texts that must stay unseen, the evaluation set
        threshold: float - minimum Jaccard similarity counted as a near duplicate

    Return:
        list[bool]: one flag per candidate text
    """
    reference_sets = [word_set(text) for text in references]
    flags: list[bool] = []
    for text in texts:
        words = word_set(text)
        flags.append(
            any(
                len(words & other) >= threshold * len(words | other)
                for other in reference_sets
                if words or other
            )
        )
    return flags


def text_key(text: pd.Series) -> pd.Series:
    return (
        text.fillna("").astype(str).str.slice(0, TEXT_LIMIT).str.lower().str.split().str.join(" ")
    )


def candidate_pool(catalog: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    """Catalogue rows eligible for the training sample.

    Args:
        catalog: pd.DataFrame - the full tea catalogue
        evaluation: pd.DataFrame - the evaluation sample with tea_id and description_flavor

    Return:
        pd.DataFrame: categorised rows that share neither an id nor a text with evaluation
    """
    keys = text_key(catalog["description_flavor"])
    taken = set(text_key(evaluation["description_flavor"]))
    eligible = (
        ~catalog["tea_id"].isin(evaluation["tea_id"])
        & ~keys.isin(taken)
        & (catalog["category"] != "unknown")
    )
    pool = catalog.loc[eligible].assign(_key=keys[eligible])
    return pool.drop_duplicates("_key").drop(columns="_key")


def allocate(available: pd.Series, size: int, minimum: int) -> dict[str, int]:
    """Split the sample size across categories proportionally with a floor.

    Args:
        available: pd.Series - eligible row count per category
        size: int - total rows to draw
        minimum: int - rows per category before proportional allocation

    Return:
        dict[str, int]: rows to draw per category, never above availability
    """
    floor = available.clip(upper=minimum)
    remaining = size - int(floor.sum())
    share = (available - floor) / (available - floor).sum()
    quota = (floor + (share * remaining).round()).astype(int).clip(upper=available)
    largest = quota.idxmax()
    quota[largest] += size - int(quota.sum())
    return {str(name): int(count) for name, count in quota.items()}


def draw(pool: pd.DataFrame, size: int = TRAIN_SIZE, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    quota = allocate(pool["category"].value_counts(), size, MIN_PER_CATEGORY)
    parts = [
        pool[pool["category"] == category].sample(n=count, random_state=rng)
        for category, count in quota.items()
    ]
    sample = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    sample.insert(0, "ann_id", range(FIRST_ANN_ID, FIRST_ANN_ID + len(sample)))
    return sample[SAMPLE_COLUMNS]


def export_batches(sample: pd.DataFrame, out_dir: Path, batch_size: int = BATCH_SIZE) -> int:
    """Write the sample as numbered plain-text batches for annotators.

    Args:
        sample: pd.DataFrame - the training sample
        out_dir: Path - directory receiving train_batchNN.md files
        batch_size: int - items per batch

    Return:
        int: number of batch files written
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = 0
    for start in range(0, len(sample), batch_size):
        batches += 1
        chunk = sample.iloc[start : start + batch_size]
        blocks = [
            f"### ann_id {row.ann_id}\nname: {row.name}\n"
            f"text: {str(row.description_flavor)[:TEXT_LIMIT]}\n"
            for row in chunk.itertuples(index=False)
        ]
        (out_dir / f"train_batch{batches:02d}.md").write_text("\n".join(blocks), encoding="utf-8")
    return batches


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "sample":
        pool = candidate_pool(pd.read_parquet(CATALOG), pd.read_parquet(SAMPLE))
        sample = draw(pool)
        sample.to_parquet(TRAIN_SAMPLE, index=False)
        print(f"eligible pool: {len(pool)}, sampled: {len(sample)} -> {TRAIN_SAMPLE}")
        print(sample["category"].value_counts().to_string())
    elif command == "batches" and len(sys.argv) > 2:
        count = export_batches(pd.read_parquet(TRAIN_SAMPLE), Path(sys.argv[2]))
        print(f"batches written: {count}")
    elif command == "build":
        frame = build(TRAIN_SAMPLE, TRAIN_LABELS)
        evaluation = pd.read_parquet(OUT)
        flags = near_duplicates(
            (frame["name"] + " " + frame["text"]).tolist(),
            (evaluation["name"] + " " + evaluation["text"]).tolist(),
        )
        kept = frame[[not flag for flag in flags]].reset_index(drop=True)
        kept.to_parquet(TRAIN_OUT, index=False)
        print(f"annotated items: {len(frame)}, near duplicates of evaluation removed: {sum(flags)}")
        print(f"training items: {len(kept)} -> {TRAIN_OUT}")
        frame = kept
        print(f"with descriptors: {int(frame['has_flavour_text'].sum())}")
    else:
        print("usage: python -m src.data.descriptor_train sample | batches <dir> | build")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
