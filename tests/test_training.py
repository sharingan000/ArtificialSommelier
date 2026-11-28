"""Tests for experiment configuration, metrics and the training entry point."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.training import register, tracking, train
from src.training.config import ExperimentConfig
from src.training.data import TEST_PATH, TRAIN_PATH
from src.training.metrics import item_report, label_report, negation_false_positives, summarise

CONFIGS: Path = Path(__file__).resolve().parents[1] / "configs" / "experiments"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_experiment_config_loads(path: Path) -> None:
    config = ExperimentConfig.load(path)

    assert config.run_name
    assert config.params()["model"] == config.model


def test_dictionary_params_exclude_linear_settings() -> None:
    config = ExperimentConfig(run_name="d", model="dictionary", skip_negated=True)

    assert config.params() == {
        "model": "dictionary",
        "dictionary_min_count": 2,
        "skip_negated": True,
    }


def test_canonical_matching_counts_specific_term_as_match() -> None:
    items = item_report(["tea"], [["dark chocolate", "smoky"]], [{"chocolate": 1.0}])

    assert items.loc[0, ["matched", "predicted_only", "reference_only"]].tolist() == [1, 0, 1]


def test_summary_reports_false_positives_on_empty_texts() -> None:
    references = [[], ["floral"]]
    predictions = [{"sweet": 1.0}, {"floral": 1.0}]
    items = item_report(["a", "b"], references, predictions)
    labels = label_report(references, predictions, ["floral", "sweet"])

    summary = summarise(items, labels)

    assert summary["empty_text_false_positive_rate"] == 1.0
    assert summary["micro_precision"] == 0.5
    assert summary["micro_recall"] == 1.0


def test_negation_false_positive_needs_negated_and_unannotated_label() -> None:
    counts = negation_false_positives(
        ["no bitterness here", "no bitterness, yet bitter later"],
        [set(), {"bitter"}],
        [{"bitter": 1.0}, {"bitter": 1.0}],
    )

    assert counts == [1, 0]


def test_threshold_tuning_finds_separating_threshold() -> None:
    probabilities = np.array([[0.9], [0.8], [0.3], [0.2]])
    targets = np.array([[1], [1], [0], [0]])

    thresholds = train.tune_thresholds(probabilities, targets)

    assert 0.3 < thresholds[0] <= 0.8


def small_split(source: Path, destination: Path, rows: int) -> Path:
    frame = pd.read_parquet(source).head(rows)
    frame.to_parquet(destination, index=False)
    return destination


@pytest.mark.parametrize("config_name", ["dictionary_negation", "hybrid_dictionary_tfidf"])
def test_training_run_logs_model_metrics_and_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(
        train, "TRAIN_PATH", small_split(TRAIN_PATH, tmp_path / "train.parquet", 240)
    )
    monkeypatch.setattr(train, "TEST_PATH", small_split(TEST_PATH, tmp_path / "test.parquet", 60))
    config = ExperimentConfig.load(CONFIGS / f"{config_name}.yaml")
    small = tmp_path / "config.yaml"
    small.write_text(
        (CONFIGS / f"{config_name}.yaml")
        .read_text(encoding="utf-8")
        .replace(f"min_support: {config.min_support}", "min_support: 5")
        + "\nselection_folds: 2\n",
        encoding="utf-8",
    )

    run_id = train.run(small)

    run = mlflow.get_run(run_id)
    assert 0.0 <= run.data.metrics["micro_f1"] <= 1.0
    assert 0.0 <= run.data.metrics["cv_micro_f1"] <= 1.0
    contexts = {
        tag.value
        for dataset_input in run.inputs.dataset_inputs
        for tag in dataset_input.tags
        if tag.key == "mlflow.data.context"
    }
    assert contexts == {"training", "evaluation"}
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    assert isinstance(model.predict(["sweet floral oolong"])[0], dict)
    requirements = mlflow.pyfunc.get_model_dependencies(f"runs:/{run_id}/model")
    listed = Path(requirements).read_text(encoding="utf-8")
    assert "scikit-learn==" in listed
    assert "alembic" not in listed

    first = register.register(run_id, "champion")
    second = register.register(run_id)
    register.set_alias("champion", second.version)
    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias(tracking.MODEL_NAME, "champion")
    assert champion.version == second.version != first.version
    assert champion.run_id == run_id
    assert set(champion.tags) >= {"cv_micro_f1", "test_micro_f1", "train_data_sha256"}
