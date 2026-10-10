"""Experiment configuration read from configs/experiments/*.yaml."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

ModelKind = Literal["dictionary", "linear", "hybrid"]
ThresholdMode = Literal["global", "per_label"]


@dataclass(frozen=True)
class ExperimentConfig:
    run_name: str
    model: ModelKind
    description: str = ""
    min_support: int = 15
    dictionary_min_count: int = 2
    skip_negated: bool = False
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] | None = None
    regularisation: float = 4.0
    class_weight: str | None = None
    threshold_mode: ThresholdMode = "global"
    threshold: float = 0.5
    cv_folds: int = 5
    selection_folds: int = 5
    seed: int = 20261010

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in ("word_ngrams", "char_ngrams"):
            if raw.get(key) is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)

    def params(self) -> dict[str, Any]:
        relevant = asdict(self)
        relevant.pop("description")
        relevant.pop("run_name")
        if self.model == "dictionary":
            return {
                "model": self.model,
                "dictionary_min_count": self.dictionary_min_count,
                "skip_negated": self.skip_negated,
            }
        relevant.pop("skip_negated")
        if self.model == "linear":
            relevant.pop("dictionary_min_count")
        return {
            key: str(value) if isinstance(value, tuple) else value
            for key, value in relevant.items()
        }
