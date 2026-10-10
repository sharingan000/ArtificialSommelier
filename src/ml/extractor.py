"""Flavour descriptor extractors shared by training and the web service.

Every extractor maps a free-text tea description to scores over canonical
descriptors (src/data/descriptor_vocab.py). DescriptorExtractorModel wraps any
of them as an MLflow pyfunc model, so the service loads and calls every
registered version the same way regardless of how it was built.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from mlflow.pyfunc.model import PythonModel
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.data.descriptor_vocab import SYNONYMS, canonical, expand

DescriptorScores = dict[str, float]

NEGATION = re.compile(
    r"\b(?:little to no|absence of|free of|without|lacking|lacks?|never|zero|not|nor|no)\b"
)
CLAUSE_END = re.compile(r"[.,;:!?()]|\bbut\b")
WORD = re.compile(r"[a-z][a-z-]*")
NEGATION_WINDOW: int = 4


class Extractor(Protocol):
    def predict_scores(self, texts: Sequence[str]) -> list[DescriptorScores]: ...


def model_text(name: str | None, text: str | None) -> str:
    return " ".join(part for part in (name, text) if part)


def negated_labels(text: str, vocabulary: set[str]) -> set[str]:
    """Descriptors the text explicitly negates, such as `no astringency`.

    Args:
        text: str - description text
        vocabulary: set[str] - canonical descriptors to look for

    Return:
        set[str]: canonical descriptors that follow a negation cue
    """
    found: set[str] = set()
    lowered = text.lower()
    for match in NEGATION.finditer(lowered):
        clause = CLAUSE_END.split(lowered[match.end() :], maxsplit=1)[0]
        words = WORD.findall(clause)[:NEGATION_WINDOW]
        for start in range(len(words)):
            for size in (2, 1):
                phrase = " ".join(words[start : start + size])
                for form in (phrase, phrase.removesuffix("s")):
                    if canonical(form) in vocabulary:
                        found.add(canonical(form))
    return found


@dataclass
class DictionaryExtractor:
    """Keyword baseline: a descriptor is present when one of its spellings occurs.

    The vocabulary comes from training labels only. Matching respects word
    boundaries, so `sour` does not fire on `sourced`. With skip_negated, a match
    that the text negates (`no astringency`) is dropped.
    """

    vocabulary: list[str]
    skip_negated: bool = False
    patterns: dict[str, re.Pattern[str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.patterns = {label: self.compile(label) for label in self.vocabulary}

    @staticmethod
    def compile(label: str) -> re.Pattern[str]:
        forms = {label} | {source for source, target in SYNONYMS.items() if target == label}
        alternatives = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
        return re.compile(rf"\b(?:{alternatives})(?:s|es)?\b", re.IGNORECASE)

    @classmethod
    def from_labels(
        cls, labels: Iterable[Iterable[str]], min_count: int, skip_negated: bool = False
    ) -> DictionaryExtractor:
        counts: dict[str, int] = {}
        for terms in labels:
            for term in {canonical(term) for term in terms if term.strip()}:
                counts[term] = counts.get(term, 0) + 1
        vocabulary = sorted(term for term, count in counts.items() if count >= min_count)
        return cls(vocabulary, skip_negated)

    def matches(self, text: str) -> set[str]:
        found = {label for label, pattern in self.patterns.items() if pattern.search(text)}
        if self.skip_negated and found:
            found -= negated_labels(text, found)
        return found

    def predict_scores(self, texts: Sequence[str]) -> list[DescriptorScores]:
        return [dict.fromkeys(sorted(self.matches(text)), 1.0) for text in texts]


class DictionaryHits(BaseEstimator, TransformerMixin):
    """Binary features: which dictionary descriptors a text mentions without negation."""

    def __init__(self, vocabulary: Sequence[str] = ()) -> None:
        self.vocabulary = vocabulary

    def fit(self, texts: Sequence[str], targets: Any = None) -> DictionaryHits:
        self.extractor_ = DictionaryExtractor(list(self.vocabulary), skip_negated=True)
        self.index_ = {label: column for column, label in enumerate(self.extractor_.vocabulary)}
        return self

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        for row, text in enumerate(texts):
            for label in self.extractor_.matches(text):
                rows.append(row)
                columns.append(self.index_[label])
        values = np.ones(len(rows))
        return sparse.csr_matrix((values, (rows, columns)), shape=(len(texts), len(self.index_)))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([f"hit:{label}" for label in self.extractor_.vocabulary], dtype=object)


@dataclass
class LinearExtractor:
    """TF-IDF features, optionally with dictionary hits, and one logistic regression per label.

    Thresholds are per descriptor; a single global threshold is the special case
    where every entry is equal.
    """

    pipeline: Pipeline
    labels: list[str]
    thresholds: np.ndarray

    @staticmethod
    def build_pipeline(
        word_ngrams: tuple[int, int],
        char_ngrams: tuple[int, int] | None,
        regularisation: float,
        class_weight: str | None,
        seed: int,
        dictionary_vocabulary: Sequence[str] | None = None,
    ) -> Pipeline:
        features: list[tuple[str, Any]] = []
        if dictionary_vocabulary:
            features.append(("hits", DictionaryHits(list(dictionary_vocabulary))))
        features.append(
            (
                "word",
                TfidfVectorizer(
                    ngram_range=word_ngrams, min_df=2, sublinear_tf=True, strip_accents="unicode"
                ),
            )
        )
        if char_ngrams is not None:
            features.append(
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=char_ngrams, min_df=3, sublinear_tf=True
                    ),
                )
            )
        classifier = OneVsRestClassifier(
            LogisticRegression(
                C=regularisation, class_weight=class_weight, max_iter=2000, random_state=seed
            )
        )
        return Pipeline([("features", FeatureUnion(features)), ("classifier", classifier)])

    @staticmethod
    def binarizer(labels: Sequence[str]) -> MultiLabelBinarizer:
        return MultiLabelBinarizer(classes=list(labels)).fit([list(labels)])

    def probabilities(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(list(texts)))

    def predict_scores(self, texts: Sequence[str]) -> list[DescriptorScores]:
        probabilities = self.probabilities(texts)
        return [
            most_specific(
                {
                    label: round(float(score), 4)
                    for label, score, threshold in zip(
                        self.labels, row, self.thresholds, strict=True
                    )
                    if score >= threshold
                }
            )
            for row in probabilities
        ]


def most_specific(scores: DescriptorScores) -> DescriptorScores:
    """Drop descriptors implied by a more specific predicted one, e.g. `citrus` next to `lemon`.

    Training targets include broader terms, so a model predicts both levels; the
    broader one adds nothing and is scored as a spurious descriptor.

    Args:
        scores: DescriptorScores - predicted descriptors with scores

    Return:
        DescriptorScores: the same scores without implied broader descriptors
    """
    implied = {broader for label in scores for broader in expand(label) if broader != label}
    return {label: score for label, score in scores.items() if label not in implied}


class DescriptorExtractorModel(PythonModel):
    """MLflow pyfunc wrapper: a list of texts in, descriptor scores per text out."""

    def __init__(self, extractor: Extractor) -> None:
        self.extractor = extractor

    def predict(
        self, context: Any, model_input: list[str], params: dict[str, Any] | None = None
    ) -> list[dict[str, float]]:
        return self.extractor.predict_scores(model_input)
