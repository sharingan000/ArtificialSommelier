"""Compare an independent annotator's labels against the reference annotation.

Run after a second annotator has labelled data/interim/verification_blind.csv
without seeing the reference labels. Reports agreement two ways and lists the
specific disagreements, because those are what the team discusses.

Strict agreement compares descriptors as written. Canonical agreement first maps
both sides onto canonical forms (src/data/descriptor_vocab.py), so `fragrant`
against `aromatic` and `dark chocolate` against `chocolate` count as agreement.
The gap between the two numbers is the share of disagreement that is about
wording rather than about reading.

Items where both annotators wrote an empty list are reported separately. They are
real agreement, but they contribute nothing to a micro-average and a perfect 1.0
to a per-item average, so mixing them in makes both numbers hard to read.

Direction: precision and recall are reported for the reviewer measured against
the reference. F1 is symmetric, so the verdict does not depend on the direction.

Run: python src/data/verify_annotation.py <path to reviewer labels jsonl> [reference parquet]
The reference defaults to the evaluation set; pass tea_descriptor_train.parquet to check
the training annotation.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.descriptor_vocab import compare  # noqa: E402

ROOT: Path = Path(__file__).resolve().parents[2]
REFERENCE: Path = ROOT / "data" / "processed" / "tea_descriptor_eval.parquet"
AGREEMENT_THRESHOLD = 0.70


@dataclass(frozen=True)
class Tally:
    matched: int = 0
    reviewer_only: int = 0
    reference_only: int = 0

    def plus(self, other: tuple[int, int, int]) -> Tally:
        return Tally(
            self.matched + other[0],
            self.reviewer_only + other[1],
            self.reference_only + other[2],
        )

    @property
    def precision(self) -> float:
        total = self.matched + self.reviewer_only
        return self.matched / total if total else 1.0

    @property
    def recall(self) -> float:
        total = self.matched + self.reference_only
        return self.matched / total if total else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 1.0


def normalise(term: str) -> str:
    return " ".join(term.strip().lower().split())


def strict_compare(reference: set[str], reviewer: set[str]) -> tuple[int, int, int]:
    matched = len(reference & reviewer)
    return matched, len(reviewer) - matched, len(reference) - matched


def load_reviewer(path: Path) -> dict[int, set[str]]:
    """Read the reviewer's labels from a jsonl file.

    Args:
        path: Path - file with one {"ann_id": int, "descriptors": [...]} per line

    Return:
        dict[int, set[str]]: descriptor set per annotated item
    """
    labels: dict[int, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        labels[int(record["ann_id"])] = {
            normalise(t) for t in record.get("descriptors", []) if normalise(t)
        }
    return labels


def report_line(name: str, tally: Tally) -> str:
    return (
        f"  {name:<10} precision {tally.precision:.3f}  "
        f"recall {tally.recall:.3f}  F1 {tally.f1:.3f}"
    )


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "usage: python src/data/verify_annotation.py <reviewer_labels.jsonl> "
            "[reference.parquet]"
        )
        raise SystemExit(2)

    reviewer = load_reviewer(Path(sys.argv[1]))
    reference = Path(sys.argv[2]) if len(sys.argv) > 2 else REFERENCE
    frame = pd.read_parquet(reference).set_index("ann_id")
    unknown = sorted(set(reviewer) - set(frame.index))
    if unknown:
        print(f"unknown ann_id values ignored: {unknown}")

    strict = Tally()
    canonical = Tally()
    both_empty = 0
    rows: list[dict] = []

    for ann_id, reviewer_terms in sorted(reviewer.items()):
        if ann_id not in frame.index:
            continue
        reference_terms = {normalise(t) for t in frame.loc[ann_id, "descriptors"]}
        if not reference_terms and not reviewer_terms:
            both_empty += 1
            continue
        strict = strict.plus(strict_compare(reference_terms, reviewer_terms))
        canon = compare(reference_terms, reviewer_terms)
        canonical = canonical.plus(canon)
        item = Tally().plus(canon)
        rows.append(
            {
                "ann_id": ann_id,
                "name": str(frame.loc[ann_id, "name"])[:40],
                "f1": round(item.f1, 3),
                "reviewer_only": sorted(reviewer_terms - reference_terms),
                "reference_only": sorted(reference_terms - reviewer_terms),
            }
        )

    report = pd.DataFrame(rows)
    scored = len(report)
    print(f"\nitems compared:        {scored + both_empty}")
    print(f"  both empty (agree):  {both_empty}, excluded from the averages below")
    print(f"  scored:              {scored}")
    print("\nreviewer measured against the reference:")
    print(report_line("strict", strict))
    print(report_line("canonical", canonical))
    print(f"\nmean per-item F1 (canonical, scored items only): {report['f1'].mean():.3f}")
    wording = canonical.matched - strict.matched
    total_disagreement = strict.reviewer_only + strict.reference_only
    if total_disagreement:
        share = 200 * wording / total_disagreement
        print(f"disagreement that was only wording: {wording} pairs ({share:.0f}% of slots)")

    print("\nworst 10 items by canonical agreement:")
    for _, row in report.nsmallest(10, "f1").iterrows():
        print(f"  #{row['ann_id']:<4} F1={row['f1']:.2f}  {row['name']}")
        print(f"      reviewer added:  {row['reviewer_only']}")
        print(f"      reference added: {row['reference_only']}")

    verdict = "PASS" if canonical.f1 >= AGREEMENT_THRESHOLD else "FAIL"
    print(f"\n[{verdict}] threshold {AGREEMENT_THRESHOLD:.2f}, canonical F1 {canonical.f1:.3f}")
    if verdict == "FAIL":
        print("the guideline is ambiguous; discuss the disagreements above and revise it")


if __name__ == "__main__":
    main()
