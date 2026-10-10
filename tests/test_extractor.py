"""Tests for the descriptor extractors served by the application.

The dictionary baseline had two known defects in the first measurement: `sour`
fired on `sourced`, and negated descriptors were reported as present. Both are
pinned here, together with the pyfunc contract the service relies on.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.extractor import (
    DescriptorExtractorModel,
    DictionaryExtractor,
    DictionaryHits,
    LinearExtractor,
    model_text,
    most_specific,
    negated_labels,
)

VOCABULARY: set[str] = {"bitter", "smoky", "smooth", "astringent", "floral", "sweet"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Smooth with no bitterness at all and not too smoky.", {"bitter", "smoky"}),
        ("Little to no astringency, but a floral finish.", {"astringent"}),
        ("NOT a smoky Lapsang, rather sweet.", {"smoky"}),
        ("without much bitterness or astringency", {"bitter", "astringent"}),
        ("Sweet and floral with a smoky edge.", set()),
    ],
)
def test_negated_labels(text: str, expected: set[str]) -> None:
    assert negated_labels(text, VOCABULARY) == expected


def test_dictionary_respects_word_boundaries_and_plurals() -> None:
    extractor = DictionaryExtractor(["sour", "apricot"])

    assert extractor.predict_scores(["Sourced from Fujian, notes of apricots"]) == [
        {"apricot": 1.0}
    ]


def test_dictionary_matches_synonyms() -> None:
    extractor = DictionaryExtractor(["aromatic"])

    assert extractor.predict_scores(["A fragrant cup"]) == [{"aromatic": 1.0}]


def test_dictionary_skips_negated_only_when_asked() -> None:
    text = ["Smooth, no bitterness"]

    assert set(DictionaryExtractor(["bitter", "smooth"]).predict_scores(text)[0]) == {
        "bitter",
        "smooth",
    }
    assert DictionaryExtractor(["bitter", "smooth"], skip_negated=True).predict_scores(text) == [
        {"smooth": 1.0}
    ]


def test_dictionary_vocabulary_uses_minimum_count() -> None:
    labels = [["Sweet", "honey"], ["sweet"], ["fragrant"]]

    extractor = DictionaryExtractor.from_labels(labels, min_count=2)

    assert extractor.vocabulary == ["sweet"]


def test_model_text_joins_present_parts() -> None:
    assert model_text("Earl Grey", None) == "Earl Grey"
    assert model_text("Earl Grey", "citrus") == "Earl Grey citrus"


def test_dictionary_hits_marks_unnegated_matches() -> None:
    hits = DictionaryHits(["bitter", "smooth"]).fit(["unused"])

    matrix = hits.transform(["smooth, no bitterness", "bitter"]).toarray()

    assert matrix.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert hits.get_feature_names_out().tolist() == ["hit:bitter", "hit:smooth"]


def toy_linear(thresholds: list[float]) -> LinearExtractor:
    texts = ["smoky pine", "smoky campfire", "floral orchid", "floral jasmine"] * 3
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 1]] * 3)
    pipeline = LinearExtractor.build_pipeline((1, 1), None, 10.0, None, 0, ["smoky"])
    pipeline.fit(texts, targets)
    return LinearExtractor(pipeline, ["smoky", "floral"], np.array(thresholds))


def test_linear_extractor_applies_per_label_thresholds() -> None:
    assert set(toy_linear([0.5, 0.5]).predict_scores(["smoky pine"])[0]) == {"smoky"}
    assert toy_linear([1.0, 0.0]).predict_scores(["smoky pine"])[0].keys() == {"floral"}


def test_pyfunc_wrapper_delegates_to_extractor() -> None:
    model = DescriptorExtractorModel(DictionaryExtractor(["floral"]))

    assert model.predict(None, ["floral", "plain"]) == [{"floral": 1.0}, {}]


def test_most_specific_drops_implied_broader_descriptors() -> None:
    scores = {"lemon": 0.9, "citrus": 0.8, "fruity": 0.7, "floral": 0.6}

    assert most_specific(scores) == {"lemon": 0.9, "floral": 0.6}
