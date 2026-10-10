"""Exploratory analysis of the descriptor training and evaluation sets.

Answers the questions that decide the modelling setup: how long the label tail
is and which descriptors have enough support to learn, how far the training
sample matches the evaluation set, how often a descriptor is written literally
(the ceiling of a dictionary extractor), how often texts negate a flavour, and
how descriptors depend on tea category.

Figures and a JSON summary are written to artifacts/eda/.

Run: python -m src.training.eda [train.parquet] [test.parquet] [--log]
With --log the figures and summary are also recorded as the MLflow run "eda".
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator

from src.data.descriptor_vocab import SYNONYMS, canonical, label_set
from src.ml.extractor import negated_labels
from src.training import tracking
from src.training.data import load_split as load_tracked
from src.training.data import log_inputs

ROOT: Path = Path(__file__).resolve().parents[2]
TRAIN: Path = ROOT / "data" / "processed" / "tea_descriptor_train.parquet"
TEST: Path = ROOT / "data" / "processed" / "tea_descriptor_eval.parquet"
OUT_DIR: Path = ROOT / "artifacts" / "eda"

MIN_SUPPORT: int = 15
TOP_LABELS: int = 30
HEATMAP_LABELS: int = 20
COOCCURRENCE_LABELS: int = 16
DPI: int = 200

SURFACE: str = "#fcfcfb"
INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
INK_MUTED: str = "#898781"
GRID: str = "#e1e0d9"
BASELINE: str = "#c3c2b7"
SERIES: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SEQUENTIAL: tuple[str, ...] = (
    "#f4f8fd",
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
)
DIVERGING: tuple[str, ...] = ("#184f95", "#6da7ec", "#f0efec", "#ef8f8e", "#b8302f")


@dataclass(frozen=True)
class Split:
    name: str
    frame: pd.DataFrame
    labels: list[set[str]]
    direct: list[set[str]]

    @property
    def size(self) -> int:
        return len(self.frame)

    def counts(self) -> Counter[str]:
        return Counter(label for labels in self.labels for label in labels)


def load_split(name: str, path: Path) -> Split:
    frame = pd.read_parquet(path)
    frame = frame[frame["is_tea"]].reset_index(drop=True)
    labels = [label_set(terms) for terms in frame["descriptors"]]
    direct = [{canonical(term) for term in terms if term.strip()} for terms in frame["descriptors"]]
    return Split(name, frame, labels, direct)


def apply_style() -> None:
    plt.switch_backend("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 26,
            "axes.edgecolor": BASELINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def subtitle(axes: Axes, text: str) -> None:
    axes.text(0, 1.015, text, transform=axes.transAxes, color=INK_MUTED, fontsize=9, va="bottom")


def save(figure: Figure, out_dir: Path, name: str) -> Path:
    path = out_dir / f"{name}.png"
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_label_frequency(train: Split, test: Split, out_dir: Path) -> Path:
    train_counts = train.counts()
    test_counts = test.counts()
    top = [label for label, _ in train_counts.most_common(TOP_LABELS)][::-1]
    train_share = [train_counts[label] / train.size for label in top]
    test_share = [test_counts[label] / test.size for label in top]
    positions = np.arange(len(top))

    figure, axes = plt.subplots(figsize=(8, 9))
    axes.barh(positions, train_share, height=0.62, color=SERIES[0], label="train")
    axes.scatter(
        test_share,
        positions,
        s=34,
        color=SERIES[1],
        edgecolor=SURFACE,
        linewidth=1.5,
        zorder=3,
        label="test",
    )
    axes.set_yticks(positions, top)
    axes.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("share of texts with the descriptor")
    axes.set_title(f"Top {TOP_LABELS} descriptors")
    subtitle(axes, f"bars: train ({train.size} texts), dots: test ({test.size} texts)")
    axes.legend(loc="lower right")
    return save(figure, out_dir, "descriptor_frequency_top30")


def plot_long_tail(train: Split, out_dir: Path) -> tuple[Path, dict[str, float]]:
    counts = np.array(sorted(train.counts().values(), reverse=True))
    thresholds = np.arange(1, 61)
    labels_kept = [(counts >= k).sum() for k in thresholds]
    kept = int((counts >= MIN_SUPPORT).sum())
    coverage = float(counts[counts >= MIN_SUPPORT].sum() / counts.sum())

    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.plot(thresholds, labels_kept, color=SERIES[0], linewidth=2)
    axes.axvline(MIN_SUPPORT, color=INK_MUTED, linewidth=1, linestyle=(0, (3, 3)))
    axes.scatter(
        [MIN_SUPPORT], [kept], s=48, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3
    )
    axes.annotate(
        f"min support {MIN_SUPPORT}: {kept} labels\ncover {coverage:.0%} of label occurrences",
        (MIN_SUPPORT, kept),
        xytext=(12, 18),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    axes.set_yscale("log")
    axes.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 400]))
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}")
    axes.yaxis.set_minor_locator(NullLocator())
    axes.set_xlabel("minimum training examples per descriptor")
    axes.set_ylabel("descriptors kept")
    axes.set_title("Long tail of the label space")
    subtitle(axes, f"{len(counts)} canonical descriptors in train, log scale")
    summary = {"labels_total": len(counts), "labels_kept": kept, "occurrence_coverage": coverage}
    return save(figure, out_dir, "descriptor_long_tail"), summary


def plot_labels_per_text(splits: Iterable[Split], out_dir: Path) -> Path:
    splits = list(splits)
    cap = 15
    figure, axes_row = plt.subplots(1, len(splits), figsize=(9, 3.8), sharey=True, sharex=True)
    for index, (axes, split) in enumerate(zip(np.atleast_1d(axes_row), splits, strict=True)):
        sizes = np.array([len(labels) for labels in split.labels])
        bins = np.arange(0, cap + 2) - 0.5
        weights = np.full(len(sizes), 1 / len(sizes))
        axes.hist(
            np.minimum(sizes, cap), bins=bins, weights=weights, color=SERIES[index], rwidth=0.82
        )
        axes.set_xticks(range(0, cap + 1, 3), [*map(str, range(0, cap, 3)), f"{cap}+"])
        axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        axes.grid(axis="x", visible=False)
        axes.set_xlabel("descriptors per text")
        axes.set_title(split.name)
        subtitle(
            axes,
            f"median {np.median(sizes):.0f}, empty {np.mean(sizes == 0):.0%}, n={split.size}",
        )
    np.atleast_1d(axes_row)[0].set_ylabel("share of texts")
    figure.tight_layout()
    return save(figure, out_dir, "descriptors_per_text")


def plot_length_effect(train: Split, out_dir: Path) -> Path:
    frame = pd.DataFrame(
        {
            "chars": train.frame["text"].str.len(),
            "labels": [len(labels) for labels in train.labels],
        }
    )
    edges = [0, 200, 400, 600, 800, 1000, 1101]
    names = ["<200", "200-400", "400-600", "600-800", "800-1000", "1000+"]
    frame["bucket"] = pd.cut(frame["chars"], edges, labels=names, right=False)
    grouped = frame.groupby("bucket", observed=False)["labels"]
    mean = grouped.mean()
    q1, q3 = grouped.quantile(0.25), grouped.quantile(0.75)
    positions = np.arange(len(names))

    figure, axes = plt.subplots(figsize=(8, 4.2))
    axes.vlines(positions, q1, q3, color=SERIES[0], alpha=0.35, linewidth=10)
    axes.plot(
        positions,
        mean,
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
    )
    for position, value, count in zip(positions, mean, grouped.size(), strict=True):
        axes.annotate(
            f"{value:.1f}  (n={count})",
            (position, value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=INK_SECONDARY,
            fontsize=8,
        )
    axes.set_xticks(positions, names)
    axes.grid(axis="x", visible=False)
    axes.set_xlabel("flavour text length, characters")
    axes.set_ylabel("descriptors per text")
    axes.set_title("Descriptor count plateaus after 400 characters")
    subtitle(axes, "line: mean, band: interquartile range, train")
    return save(figure, out_dir, "descriptors_by_text_length")


def plot_category_heatmap(train: Split, out_dir: Path) -> Path:
    top = [label for label, _ in train.counts().most_common(HEATMAP_LABELS)]
    categories = train.frame["category"].value_counts()
    categories = categories[categories >= 10].index.tolist()
    matrix = np.zeros((len(categories), len(top)))
    for row, category in enumerate(categories):
        members = [
            labels
            for labels, value in zip(train.labels, train.frame["category"], strict=True)
            if value == category
        ]
        for column, label in enumerate(top):
            matrix[row, column] = np.mean([label in labels for labels in members])

    figure, axes = plt.subplots(figsize=(11, 6.2))
    colormap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    image = axes.imshow(matrix, cmap=colormap, vmin=0, vmax=max(matrix.max(), 0.01), aspect="auto")
    axes.set_xticks(np.arange(len(top)), top, rotation=45, ha="right")
    axes.set_yticks(
        np.arange(len(categories)),
        [
            f"{name} ({categories_count})"
            for name, categories_count in zip(
                categories, train.frame["category"].value_counts()[categories], strict=True
            )
        ],
    )
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    threshold = matrix.max() * 0.55
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if value >= 0.05:
                axes.text(
                    column,
                    row,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if value > threshold else INK_SECONDARY,
                )
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colorbar.outline.set_visible(False)
    colorbar.ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes.set_title("Descriptor profile by tea category")
    subtitle(axes, "share of texts in the category with the descriptor, train, categories with 10+")
    return save(figure, out_dir, "descriptor_by_category_heatmap")


def surface_forms(label: str) -> set[str]:
    return {label} | {source for source, target in SYNONYMS.items() if target == label}


def is_literal(label: str, text: str) -> bool:
    return any(re.search(rf"\b{re.escape(form)}(?:s|es)?\b", text) for form in surface_forms(label))


def literal_shares(split: Split) -> tuple[pd.Series, float]:
    literal: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for labels, name, text in zip(
        split.direct, split.frame["name"], split.frame["text"], strict=True
    ):
        haystack = f"{name} {text}".lower()
        for label in labels:
            total[label] += 1
            literal[label] += is_literal(label, haystack)
    shares = pd.Series({label: literal[label] / count for label, count in total.items()})
    overall = sum(literal.values()) / max(sum(total.values()), 1)
    return shares, overall


def plot_literal_presence(train: Split, out_dir: Path) -> tuple[Path, float]:
    shares, overall = literal_shares(train)
    direct_counts = Counter(label for labels in train.direct for label in labels)
    top = [label for label, _ in direct_counts.most_common(TOP_LABELS)]
    ordered = shares[top].sort_values()
    positions = np.arange(len(ordered))

    figure, axes = plt.subplots(figsize=(8, 9))
    axes.barh(positions, ordered.values, height=0.62, color=SERIES[0])
    axes.barh(positions, 1 - ordered.values, left=ordered.values, height=0.62, color=GRID)
    axes.axvline(overall, color=INK_MUTED, linewidth=1, linestyle=(0, (3, 3)))
    axes.text(
        overall,
        len(ordered) - 0.2,
        f" all labels {overall:.0%}",
        color=INK_SECONDARY,
        fontsize=8,
        va="bottom",
    )
    axes.set_yticks(positions, ordered.index)
    axes.set_xlim(0, 1)
    axes.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("share of label occurrences written literally in name or text")
    axes.set_title("How much a dictionary can see")
    subtitle(
        axes,
        "blue: written in the text, grey: inferred by reading; labels as annotated, top 30, train",
    )
    return save(figure, out_dir, "literal_presence_by_descriptor"), overall


def negated_mentions(split: Split, vocabulary: set[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for labels, text in zip(split.labels, split.frame["text"], strict=True):
        for label in sorted(negated_labels(str(text), vocabulary)):
            rows.append({"label": label, "labelled": label in labels})
    return pd.DataFrame(rows, columns=["label", "labelled"])


def plot_negations(train: Split, out_dir: Path) -> tuple[Path, dict[str, float]]:
    vocabulary = set(train.counts())
    mentions = negated_mentions(train, vocabulary)
    summary = {"negated_mentions": float(len(mentions)), "labelled_despite_negation": 0.0}
    figure, axes = plt.subplots(figsize=(8, 4.5))
    if mentions.empty:
        axes.text(0.5, 0.5, "no negated descriptors found", ha="center", transform=axes.transAxes)
    else:
        table = mentions.groupby("label")["labelled"].agg(["size", "sum"]).nlargest(12, "size")
        table = table.iloc[::-1]
        positions = np.arange(len(table))
        axes.barh(
            positions,
            table["size"] - table["sum"],
            height=0.62,
            color=SERIES[0],
            label="negated, not labelled",
        )
        axes.barh(
            positions,
            table["sum"],
            left=table["size"] - table["sum"],
            height=0.62,
            color=SERIES[1],
            label="negated, still labelled",
        )
        axes.set_yticks(positions, table.index)
        axes.grid(axis="y", visible=False)
        axes.legend(loc="lower right")
        summary["labelled_despite_negation"] = float(mentions["labelled"].mean())
    axes.set_xlabel("texts with a negated mention")
    axes.set_title("Negated flavours: a trap for keyword matching")
    subtitle(
        axes,
        '"no bitterness", "not smoky"; orange can be legitimate when the text '
        "also asserts the flavour elsewhere",
    )
    return save(figure, out_dir, "negated_descriptors"), summary


def plot_cooccurrence(train: Split, out_dir: Path) -> Path:
    top = [label for label, _ in train.counts().most_common(COOCCURRENCE_LABELS)]
    presence = np.array(
        [[label in labels for label in top] for labels in train.labels], dtype=float
    )
    joint = presence.T @ presence / len(presence)
    marginal = presence.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.log2(joint / np.outer(marginal, marginal))
    lift[~np.isfinite(lift)] = 0.0
    np.fill_diagonal(lift, np.nan)
    limit = float(np.nanmax(np.abs(lift))) or 1.0

    figure, axes = plt.subplots(figsize=(9, 7.6))
    colormap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    colormap.set_bad(SURFACE)
    image = axes.imshow(lift, cmap=colormap, vmin=-limit, vmax=limit)
    axes.set_xticks(np.arange(len(top)), top, rotation=45, ha="right")
    axes.set_yticks(np.arange(len(top)), top)
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    colorbar.outline.set_visible(False)
    colorbar.set_label("log2 lift", color=INK_SECONDARY)
    axes.set_title("Which descriptors travel together")
    subtitle(axes, "red: co-occur more than chance, blue: less, top 16 descriptors, train")
    return save(figure, out_dir, "descriptor_cooccurrence_lift")


def plot_split_balance(train: Split, test: Split, out_dir: Path) -> Path:
    train_share = train.frame["category"].value_counts(normalize=True)
    test_share = test.frame["category"].value_counts(normalize=True)
    categories = train_share.index[::-1]
    positions = np.arange(len(categories))

    figure, axes = plt.subplots(figsize=(8, 6))
    axes.hlines(
        positions,
        test_share.reindex(categories, fill_value=0),
        train_share[categories],
        color=BASELINE,
        linewidth=2,
    )
    axes.scatter(
        train_share[categories],
        positions,
        s=46,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
        zorder=3,
        label="train",
    )
    axes.scatter(
        test_share.reindex(categories, fill_value=0),
        positions,
        s=46,
        color=SERIES[1],
        edgecolor=SURFACE,
        linewidth=1.5,
        zorder=3,
        label="test",
    )
    axes.set_yticks(positions, categories)
    axes.xaxis.set_major_locator(MultipleLocator(0.05))
    axes.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("share of the split")
    axes.set_title("Train and test cover the same categories")
    subtitle(axes, "both samples are stratified by category from the same catalogue")
    axes.legend(loc="lower right")
    return save(figure, out_dir, "split_category_balance")


def summarise(train: Split, test: Split) -> dict[str, object]:
    def describe(split: Split) -> dict[str, float]:
        sizes = np.array([len(labels) for labels in split.labels])
        return {
            "texts": float(split.size),
            "empty_share": float(np.mean(sizes == 0)),
            "labels_per_text_mean": float(sizes.mean()),
            "labels_per_text_median": float(np.median(sizes)),
            "unique_labels": float(len(split.counts())),
        }

    train_labels, test_labels = set(train.counts()), set(test.counts())
    test_occurrences = sum(test.counts().values())
    unseen = sum(count for label, count in test.counts().items() if label not in train_labels)
    return {
        "train": describe(train),
        "test": describe(test),
        "test_labels_unseen_in_train": len(test_labels - train_labels),
        "test_occurrences_unseen_in_train": unseen / max(test_occurrences, 1),
    }


def run(train_path: Path = TRAIN, test_path: Path = TEST, out_dir: Path = OUT_DIR) -> dict:
    """Build every EDA figure and the summary.

    Args:
        train_path: Path - annotated training set
        test_path: Path - annotated evaluation set
        out_dir: Path - directory receiving figures and eda_summary.json

    Return:
        dict: summary numbers, also written to eda_summary.json
    """
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = load_split("train", train_path), load_split("test", test_path)
    summary = summarise(train, test)
    plot_label_frequency(train, test, out_dir)
    _, summary["long_tail"] = plot_long_tail(train, out_dir)
    plot_labels_per_text([train, test], out_dir)
    plot_length_effect(train, out_dir)
    plot_category_heatmap(train, out_dir)
    _, summary["literal_share"] = plot_literal_presence(train, out_dir)
    _, summary["negations"] = plot_negations(train, out_dir)
    plot_cooccurrence(train, out_dir)
    plot_split_balance(train, test, out_dir)
    summary["min_support"] = MIN_SUPPORT
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def flatten(summary: dict[str, object], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in summary.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat |= flatten(value, f"{name}.")
        elif isinstance(value, int | float):
            flat[name] = float(value)
    return flat


def log_to_mlflow(summary: dict[str, object], train_path: Path, test_path: Path) -> str:
    """Record the analysis as an MLflow run linked to both datasets.

    Args:
        summary: dict[str, object] - output of run()
        train_path: Path - training set the figures describe
        test_path: Path - evaluation set the figures describe

    Return:
        str: the MLflow run id
    """
    tracking.configure(tracking.EDA_EXPERIMENT)
    description = "Exploratory analysis of the descriptor training and evaluation sets."
    with mlflow.start_run(run_name="eda", description=description) as active:
        mlflow.set_tag("stage", "eda")
        log_inputs(
            [
                (load_tracked("train", train_path), "training"),
                (load_tracked("test", test_path), "evaluation"),
            ]
        )
        mlflow.log_param("min_support", MIN_SUPPORT)
        mlflow.log_metrics(flatten(summary))
        mlflow.log_artifacts(str(OUT_DIR), artifact_path="eda")
        return active.info.run_id


def main() -> None:
    arguments = [argument for argument in sys.argv[1:] if argument != "--log"]
    train = Path(arguments[0]) if arguments else TRAIN
    test = Path(arguments[1]) if len(arguments) > 1 else TEST
    summary = run(train, test)
    print(json.dumps(summary, indent=2))
    if "--log" in sys.argv:
        print(f"logged EDA run {log_to_mlflow(summary, train, test)}")


if __name__ == "__main__":
    main()
