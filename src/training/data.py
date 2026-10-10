"""Training and evaluation data with the lineage MLflow records for it."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.data.pandas_dataset import PandasDataset

from src.data.descriptor_vocab import label_set
from src.ml.extractor import model_text

ROOT: Path = Path(__file__).resolve().parents[2]
TRAIN_PATH: Path = ROOT / "data" / "processed" / "tea_descriptor_train.parquet"
TEST_PATH: Path = ROOT / "data" / "processed" / "tea_descriptor_eval.parquet"
REPOSITORY_URL: str = "https://github.com/sharingan000/ArtificialSommelier"
TRACKED_COLUMNS: list[str] = ["ann_id", "tea_id", "name", "category", "text", "descriptors"]


@dataclass(frozen=True)
class Split:
    name: str
    path: Path
    frame: pd.DataFrame

    @property
    def texts(self) -> list[str]:
        return [
            model_text(n, t) for n, t in zip(self.frame["name"], self.frame["text"], strict=True)
        ]

    @property
    def raw_labels(self) -> list[list[str]]:
        return [list(terms) for terms in self.frame["descriptors"]]

    @property
    def labels(self) -> list[set[str]]:
        return [label_set(terms) for terms in self.raw_labels]


def load_split(name: str, path: Path) -> Split:
    frame = pd.read_parquet(path)
    frame = frame[frame["is_tea"]].reset_index(drop=True)
    return Split(name, path, frame)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state(path: Path) -> tuple[str, bool]:
    """Commit the data file was read at and whether it differs from that commit.

    Args:
        path: Path - file inside the repository

    Return:
        tuple[str, bool]: HEAD commit, or "unknown" outside git, and the dirty flag
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return commit, bool(status)


def repository_path(path: Path) -> str | None:
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else None


def dataset_source(path: Path) -> str:
    """Repository URL of the file at the current commit, or a local URI outside the repo.

    Args:
        path: Path - data file

    Return:
        str: source recorded with the MLflow dataset
    """
    relative = repository_path(path)
    commit, _ = git_state(path)
    if relative is None or commit == "unknown":
        return path.resolve().as_uri()
    return f"{REPOSITORY_URL}/blob/{commit}/{relative}"


def to_mlflow_dataset(split: Split) -> PandasDataset:
    """Describe a split as an MLflow dataset whose source points at the exact commit.

    Args:
        split: Split - loaded split

    Return:
        PandasDataset: dataset with name, source URL and content digest
    """
    tracked = split.frame[TRACKED_COLUMNS].assign(
        descriptors=split.frame["descriptors"].map(lambda terms: ", ".join(terms))
    )
    return mlflow.data.from_pandas(
        tracked,
        source=dataset_source(split.path),
        name=split.path.stem,
        targets="descriptors",
    )


def log_inputs(splits: list[tuple[Split, str]]) -> None:
    """Attach datasets to the active run together with file-level lineage tags.

    Args:
        splits: list[tuple[Split, str]] - each split with its MLflow context
    """
    for split, context in splits:
        mlflow.log_input(to_mlflow_dataset(split), context=context)
        commit, dirty = git_state(split.path)
        prefix = f"data.{split.name}"
        mlflow.set_tags(
            {
                f"{prefix}.path": repository_path(split.path) or split.path.as_posix(),
                f"{prefix}.sha256": file_sha256(split.path),
                f"{prefix}.git_commit": commit,
                f"{prefix}.dirty": str(dirty).lower(),
                f"{prefix}.rows": str(len(split.frame)),
            }
        )
