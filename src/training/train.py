"""Train one descriptor extractor configuration and record it as an MLflow run.

Run: python -m src.training.train configs/experiments/<name>.yaml
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

from src.ml.extractor import (
    DescriptorExtractorModel,
    DictionaryExtractor,
    Extractor,
    LinearExtractor,
)
from src.training import tracking
from src.training.config import ExperimentConfig
from src.training.data import TEST_PATH, TRAIN_PATH, Split, load_split, log_inputs
from src.training.eda import GRID, INK_MUTED, SERIES, SURFACE, apply_style, subtitle
from src.training.metrics import (
    Tally,
    item_report,
    label_report,
    negation_false_positives,
    summarise,
)

THRESHOLD_GRID: np.ndarray = np.round(np.arange(0.05, 0.96, 0.05), 2)
SERVING_PACKAGES: tuple[str, ...] = (
    "mlflow-skinny",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "cloudpickle",
)
INPUT_EXAMPLE: list[str] = [
    "A gentle oolong with orchid aroma, creamy body and a long honeyed finish.",
]


def label_space(train: Split, min_support: int) -> list[str]:
    counts = Counter(label for labels in train.labels for label in labels)
    return sorted(label for label, count in counts.items() if count >= min_support)


def vocabulary_of(extractor: Extractor) -> list[str]:
    if isinstance(extractor, LinearExtractor):
        return extractor.labels
    if isinstance(extractor, DictionaryExtractor):
        return extractor.vocabulary
    return []


def tune_thresholds(probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Choose, per descriptor, the threshold maximising F1 on out-of-fold scores.

    Args:
        probabilities: np.ndarray - out-of-fold probabilities, texts x descriptors
        targets: np.ndarray - binary targets of the same shape

    Return:
        np.ndarray: one threshold per descriptor
    """
    thresholds = np.empty(targets.shape[1])
    for column in range(targets.shape[1]):
        truth = targets[:, column].astype(bool)
        best, best_f1 = 0.5, -1.0
        for threshold in THRESHOLD_GRID:
            guess = probabilities[:, column] >= threshold
            tp = int((truth & guess).sum())
            denominator = int(truth.sum() + guess.sum())
            f1 = 2 * tp / denominator if denominator else 0.0
            if f1 > best_f1:
                best, best_f1 = float(threshold), f1
        thresholds[column] = best
    return thresholds


def fit(config: ExperimentConfig, train: Split) -> Extractor:
    if config.model == "dictionary":
        return DictionaryExtractor.from_labels(
            train.raw_labels, config.dictionary_min_count, config.skip_negated
        )
    dictionary_vocabulary = (
        DictionaryExtractor.from_labels(train.raw_labels, config.dictionary_min_count).vocabulary
        if config.model == "hybrid"
        else None
    )
    labels = label_space(train, config.min_support)
    binarizer = LinearExtractor.binarizer(labels)
    targets = binarizer.transform([sorted(set(terms) & set(labels)) for terms in train.labels])
    pipeline = LinearExtractor.build_pipeline(
        config.word_ngrams,
        config.char_ngrams,
        config.regularisation,
        config.class_weight,
        config.seed,
        dictionary_vocabulary,
    )
    if config.threshold_mode == "per_label":
        folds = KFold(config.cv_folds, shuffle=True, random_state=config.seed)
        out_of_fold = cross_val_predict(
            clone(pipeline), train.texts, targets, cv=folds, method="predict_proba"
        )
        thresholds = tune_thresholds(np.asarray(out_of_fold), targets)
    else:
        thresholds = np.full(len(labels), config.threshold)
    pipeline.fit(train.texts, targets)
    return LinearExtractor(pipeline, labels, thresholds)


def cross_validated_f1(config: ExperimentConfig, train: Split) -> float:
    """Micro F1 of the configuration from K-fold cross-validation inside train.

    This is the model selection metric: choosing the champion by it keeps the test
    set for an unbiased final estimate.

    Args:
        config: ExperimentConfig - configuration to fit on every fold
        train: Split - full training split

    Return:
        float: micro F1 pooled over all held-out folds
    """
    folds = KFold(config.selection_folds, shuffle=True, random_state=config.seed)
    pooled: list[pd.DataFrame] = []
    for fit_rows, held_out_rows in folds.split(train.frame):
        fitted = fit(config, replace(train, frame=train.frame.iloc[fit_rows]))
        held_out = replace(train, frame=train.frame.iloc[held_out_rows].reset_index(drop=True))
        pooled.append(
            item_report(
                held_out.frame["name"].tolist(),
                held_out.raw_labels,
                fitted.predict_scores(held_out.texts),
            )
        )
    items = pd.concat(pooled, ignore_index=True)
    return Tally(
        int(items["matched"].sum()),
        int(items["predicted_only"].sum()),
        int(items["reference_only"].sum()),
    ).f1


def model_requirements() -> list[str]:
    return [f"{package}=={version(package)}" for package in SERVING_PACKAGES]


def plot_label_f1(labels: pd.DataFrame, title: str, path: Path) -> None:
    apply_style()
    top = labels.dropna(subset=["f1"]).nlargest(30, "support").sort_values("f1")
    positions = np.arange(len(top))
    figure, axes = plt.subplots(figsize=(8, 9))
    axes.barh(positions, top["f1"], height=0.62, color=SERIES[0])
    for position, (f1, support) in enumerate(zip(top["f1"], top["support"], strict=True)):
        axes.text(
            f1 + 0.01, position, f"{f1:.2f}  n={support}", va="center", fontsize=7, color=INK_MUTED
        )
    axes.set_yticks(positions, top["label"])
    axes.set_xlim(0, 1.12)
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("F1 on the test set")
    axes.set_title(f"Per-descriptor F1: {title}")
    subtitle(axes, "30 most frequent test descriptors, n = test support")
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_error_balance(labels: pd.DataFrame, title: str, path: Path) -> None:
    apply_style()
    top = labels.assign(errors=labels["missed"] + labels["spurious"]).nlargest(15, "errors")
    top = top.iloc[::-1]
    positions = np.arange(len(top))
    figure, axes = plt.subplots(figsize=(8, 5.6))
    axes.barh(positions, -top["missed"], height=0.62, color=SERIES[1], label="missed")
    axes.barh(positions, top["spurious"], height=0.62, color=SERIES[0], label="spurious")
    axes.axvline(0, color=GRID, linewidth=1)
    axes.set_yticks(positions, top["label"])
    axes.xaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("test texts")
    axes.set_title(f"Where errors come from: {title}")
    subtitle(
        axes, "left: descriptor annotated but not predicted, right: predicted but not annotated"
    )
    axes.legend(loc="lower right", facecolor=SURFACE)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def top_features(extractor: LinearExtractor, per_label: int = 8) -> pd.DataFrame:
    union = extractor.pipeline.named_steps["features"]
    names = union.get_feature_names_out()
    estimators = extractor.pipeline.named_steps["classifier"].estimators_
    rows = []
    for label, estimator in zip(extractor.labels, estimators, strict=True):
        coefficients = np.ravel(getattr(estimator, "coef_", np.zeros(len(names))))
        best = np.argsort(coefficients)[::-1][:per_label]
        rows.append({"label": label, "features": ", ".join(names[best])})
    return pd.DataFrame(rows)


def log_diagnostics(
    extractor: Extractor, items: pd.DataFrame, labels: pd.DataFrame, config: ExperimentConfig
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)
        labels.to_csv(out / "per_label_metrics.csv", index=False)
        worst = items.sort_values(["f1", "reference_only"], ascending=[True, False]).head(40)
        worst.to_csv(out / "worst_predictions.csv", index=False)
        plot_label_f1(labels, config.run_name, out / "per_label_f1.png")
        plot_error_balance(labels, config.run_name, out / "error_balance.png")
        if isinstance(extractor, LinearExtractor):
            pd.DataFrame({"label": extractor.labels, "threshold": extractor.thresholds}).to_csv(
                out / "thresholds.csv", index=False
            )
            top_features(extractor).to_csv(out / "top_features.csv", index=False)
        (out / "label_space.json").write_text(json.dumps(vocabulary_of(extractor), indent=1))
        mlflow.log_artifacts(str(out), artifact_path="diagnostics")


def evaluate(extractor: Extractor, split: Split) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    started = time.perf_counter()
    predictions = extractor.predict_scores(split.texts)
    latency_ms = 1000 * (time.perf_counter() - started) / max(len(split.texts), 1)
    items = item_report(split.frame["name"].tolist(), split.raw_labels, predictions)
    reported = sorted({label for labels in split.labels for label in labels})
    labels = label_report(split.raw_labels, predictions, reported)
    items["negated_false_positives"] = negation_false_positives(
        split.frame["text"].tolist(), split.labels, predictions
    )
    return items, labels, latency_ms


def run(config_path: Path) -> str:
    """Train, evaluate and log one configuration.

    Args:
        config_path: Path - YAML experiment configuration

    Return:
        str: the MLflow run id
    """
    config = ExperimentConfig.load(config_path)
    tracking.configure()
    train, test = load_split("train", TRAIN_PATH), load_split("test", TEST_PATH)
    with mlflow.start_run(run_name=config.run_name, description=config.description) as active:
        log_inputs([(train, "training"), (test, "evaluation")])
        mlflow.log_params(config.params())
        mlflow.log_artifact(str(config_path), artifact_path="config")
        started = time.perf_counter()
        extractor = fit(config, train)
        train_seconds = time.perf_counter() - started
        cv_micro_f1 = cross_validated_f1(config, train)

        items, labels, latency_ms = evaluate(extractor, test)
        train_items, train_labels, _ = evaluate(extractor, train)
        metrics = summarise(items, labels)
        metrics |= {
            "cv_micro_f1": cv_micro_f1,
            "train_micro_f1": summarise(train_items, train_labels)["micro_f1"],
            "negated_false_positives": float(items["negated_false_positives"].sum()),
            "train_seconds": train_seconds,
            "latency_ms_per_text": latency_ms,
            "label_space_size": float(len(vocabulary_of(extractor))),
        }
        mlflow.log_metrics(metrics)
        log_diagnostics(extractor, items, labels, config)
        mlflow.pyfunc.log_model(
            name="model",
            python_model=DescriptorExtractorModel(extractor),
            input_example=INPUT_EXAMPLE,
            pip_requirements=model_requirements(),
        )
        print(json.dumps({"run_id": active.info.run_id, **metrics}, indent=2))
        return active.info.run_id


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python -m src.training.train configs/experiments/<name>.yaml")
        raise SystemExit(2)
    run(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
