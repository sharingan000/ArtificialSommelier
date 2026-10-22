"""Assemble the hand-annotated descriptor evaluation set.

Pairs each sampled catalogue description with the descriptors a human reader
found in it. This is the only artefact in the project that carries ground truth,
so it is what makes a descriptor extractor measurable.

Annotation rules live in docs/data/annotation-guideline.md. The text stored here
is truncated to the same length the annotator read, so labels and text match.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
SAMPLE: Path = ROOT / "data" / "interim" / "annotation_sample.parquet"
LABEL_DIR: Path = ROOT / "data" / "interim"
OUT: Path = ROOT / "data" / "processed" / "tea_descriptor_eval.parquet"
VOCAB_OUT: Path = ROOT / "data" / "processed" / "tea_descriptors_annotated.json"

TEXT_LIMIT = 1100


def load_labels(label_dir: Path = LABEL_DIR, pattern: str = "labels_batch*.jsonl") -> pd.DataFrame:
    """Read every annotation batch file into one frame.

    Args:
        label_dir: Path - directory holding the batch files
        pattern: str - glob selecting the batch files of one annotation set

    Return:
        pd.DataFrame: one row per annotated item
    """
    records: list[dict] = []
    for path in sorted(label_dir.glob(pattern)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return pd.DataFrame(records)


def build(sample_path: Path = SAMPLE, pattern: str = "labels_batch*.jsonl") -> pd.DataFrame:
    sample = pd.read_parquet(sample_path)
    labels = load_labels(LABEL_DIR, pattern)
    merged = sample.merge(labels, on="ann_id", how="inner", validate="one_to_one")
    merged["text"] = merged["description_flavor"].str.slice(0, TEXT_LIMIT)
    merged["n_expected"] = merged["descriptors"].apply(len)
    merged["text_chars"] = merged["text"].str.len()
    merged["is_tea"] = ~merged["note"].fillna("").str.startswith("not_tea")
    merged["has_flavour_text"] = merged["n_expected"] > 0
    columns = [
        "ann_id",
        "tea_id",
        "name",
        "category",
        "vendor_site",
        "text",
        "text_chars",
        "descriptors",
        "n_expected",
        "is_tea",
        "has_flavour_text",
        "note",
    ]
    return merged[columns].sort_values("ann_id").reset_index(drop=True)


def main() -> None:
    frame = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT, index=False)

    counts: dict[str, int] = {}
    for terms in frame["descriptors"]:
        for term in terms:
            counts[term] = counts.get(term, 0) + 1
    vocabulary = {
        "source": "hand annotation of tea_catalog.parquet sample, 2026-09-22",
        "guideline": "docs/data/annotation-guideline.md",
        "items_annotated": len(frame),
        "terms_total": len(counts),
        "terms": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    VOCAB_OUT.write_text(json.dumps(vocabulary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"annotated items:   {len(frame)} -> {OUT}")
    print(f"with descriptors:  {int(frame['has_flavour_text'].sum())}")
    print(f"empty on purpose:  {int((~frame['has_flavour_text']).sum())}")
    print(f"flagged not tea:   {int((~frame['is_tea']).sum())}")
    print(f"vocabulary:        {len(counts)} terms -> {VOCAB_OUT}")


if __name__ == "__main__":
    main()
