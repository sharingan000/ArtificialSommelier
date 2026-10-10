"""Quality metrics and diagnostics for descriptor extraction.

The primary metric is micro F1 over the open vocabulary with canonical matching,
the same scoring as the annotation agreement check: a prediction `chocolate`
matches a reference `dark chocolate`. Reference descriptors outside the model's
label space still count as misses, so every model is scored against the full
annotation rather than against what it was able to learn.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.descriptor_vocab import compare, label_set
from src.ml.extractor import DescriptorScores, negated_labels


@dataclass(frozen=True)
class Tally:
    matched: int = 0
    predicted_only: int = 0
    reference_only: int = 0

    def plus(self, other: tuple[int, int, int]) -> Tally:
        return Tally(
            self.matched + other[0],
            self.predicted_only + other[1],
            self.reference_only + other[2],
        )

    @property
    def precision(self) -> float:
        total = self.matched + self.predicted_only
        return self.matched / total if total else 1.0

    @property
    def recall(self) -> float:
        total = self.matched + self.reference_only
        return self.matched / total if total else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def item_report(
    names: Sequence[str],
    references: Sequence[Sequence[str]],
    predictions: Sequence[DescriptorScores],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for name, reference, prediction in zip(names, references, predictions, strict=True):
        reference_terms = {term.strip().lower() for term in reference if term.strip()}
        predicted_terms = set(prediction)
        counts = compare(reference_terms, predicted_terms)
        item = Tally().plus(counts)
        rows.append(
            {
                "name": name,
                "matched": counts[0],
                "predicted_only": counts[1],
                "reference_only": counts[2],
                "f1": item.f1 if reference_terms or predicted_terms else 1.0,
                "reference": ", ".join(sorted(reference_terms)),
                "predicted": ", ".join(sorted(predicted_terms)),
                "empty_reference": not reference_terms,
            }
        )
    return pd.DataFrame(rows)


def label_report(
    references: Sequence[Sequence[str]],
    predictions: Sequence[DescriptorScores],
    labels: Sequence[str],
) -> pd.DataFrame:
    """Precision, recall and F1 per descriptor inside the model label space.

    Args:
        references: Sequence[Sequence[str]] - annotated descriptors per text
        predictions: Sequence[DescriptorScores] - predicted descriptors per text
        labels: Sequence[str] - descriptors to report

    Return:
        pd.DataFrame: one row per descriptor with support and scores
    """
    reference_sets = [label_set(terms) for terms in references]
    predicted_sets = [label_set(prediction) for prediction in predictions]
    rows: list[dict[str, object]] = []
    for label in labels:
        truth = np.array([label in terms for terms in reference_sets])
        guess = np.array([label in terms for terms in predicted_sets])
        tally = Tally(
            int((truth & guess).sum()), int((~truth & guess).sum()), int((truth & ~guess).sum())
        )
        rows.append(
            {
                "label": label,
                "support": int(truth.sum()),
                "missed": tally.reference_only,
                "spurious": tally.predicted_only,
                "precision": tally.precision,
                "recall": tally.recall,
                "f1": tally.f1 if truth.any() or guess.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def negation_false_positives(
    texts: Sequence[str], references: Sequence[set[str]], predictions: Sequence[DescriptorScores]
) -> list[int]:
    vocabulary = {label for labels in references for label in labels} | {
        label for prediction in predictions for label in prediction
    }
    return [
        len((negated_labels(text, vocabulary) & label_set(prediction)) - reference)
        for text, reference, prediction in zip(texts, references, predictions, strict=True)
    ]


def summarise(items: pd.DataFrame, labels: pd.DataFrame) -> dict[str, float]:
    total = Tally(
        int(items["matched"].sum()),
        int(items["predicted_only"].sum()),
        int(items["reference_only"].sum()),
    )
    empty = items[items["empty_reference"]]
    supported = labels[labels["support"] > 0]
    return {
        "micro_f1": total.f1,
        "micro_precision": total.precision,
        "micro_recall": total.recall,
        "label_macro_f1": float(supported["f1"].fillna(0.0).mean()),
        "empty_text_false_positive_rate": float((empty["predicted_only"] > 0).mean())
        if len(empty)
        else 0.0,
        "mean_item_f1": float(items["f1"].mean()),
    }
