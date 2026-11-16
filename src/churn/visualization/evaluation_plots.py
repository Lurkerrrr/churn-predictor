"""Charts of the final model evaluation and interpretation (Polish labels)."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from churn.visualization.plots import (
    COLOR_CHURNED,
    COLOR_STAYED,
    REFERENCE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    format_percent,
    save_figure,
)

MODEL_LABELS = {
    "baseline": "Model bazowy",
    "logistic_regression": "Regresja logistyczna",
    "random_forest": "Las losowy",
    "gradient_boosting": "Gradient boosting",
}

# Model under evaluation in blue, the baseline as a grey reference.
SERIES_COLORS = {"model": COLOR_STAYED, "baseline": REFERENCE}

COUNT_CMAP = LinearSegmentedColormap.from_list("counts", ["#eef4fc", "#86b6ef", "#184f95"])

Curve = tuple[np.ndarray | pd.Series, np.ndarray]


def _label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _series_color(name: str) -> str:
    return SERIES_COLORS["baseline" if name == "baseline" else "model"]


def plot_roc_curves(curves: Mapping[str, Curve], path: Path) -> Path:
    """ROC curves of the given models: {model name: (true labels, probabilities)}."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for name, (y_true, probabilities) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        auc = np.trapezoid(tpr, fpr)
        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=_series_color(name),
            linestyle="--" if name == "baseline" else "-",
            label=f"{_label(name)} (AUC = {auc:.3f})".replace(".", ","),
        )
    ax.set_xlabel("Odsetek fałszywie pozytywnych (FPR)")
    ax.set_ylabel("Odsetek prawdziwie pozytywnych (TPR, recall)")
    ax.set_title("Krzywa ROC – zbiór testowy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_precision_recall_curves(curves: Mapping[str, Curve], path: Path) -> Path:
    """Precision-recall curves of the given models, with the churn rate as reference."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for name, (y_true, probabilities) in curves.items():
        if name == "baseline":
            rate = float(np.mean(y_true))
            ax.axhline(
                rate,
                color=REFERENCE,
                linestyle="--",
                linewidth=2,
                label=f"{_label(name)} (odsetek odejść {format_percent(rate)})",
            )
            continue
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        ax.plot(recall, precision, linewidth=2, color=_series_color(name), label=_label(name))
    ax.set_xlabel("Recall (czułość)")
    ax.set_ylabel("Precision (precyzja)")
    ax.set_title("Krzywa precision–recall – zbiór testowy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    return save_figure(fig, path)


def plot_confusion_matrix(confusion: Mapping[str, int], threshold: float, path: Path) -> Path:
    """Confusion matrix with counts and row percentages."""
    matrix = np.array(
        [
            [confusion["true_negative"], confusion["false_positive"]],
            [confusion["false_negative"], confusion["true_positive"]],
        ]
    )
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    labels = ["Pozostał", "Odszedł"]

    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(matrix, cmap=COUNT_CMAP)
    for i in range(2):
        for j in range(2):
            dark = matrix[i, j] > matrix.max() * 0.55
            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n({format_percent(shares[i, j])})",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if dark else TEXT_PRIMARY,
            )
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Przewidywanie modelu")
    ax.set_ylabel("Rzeczywistość")
    ax.spines[:].set_visible(False)
    ax.set_title(f"Macierz pomyłek (próg {threshold:.2f})".replace(".", ","))
    return save_figure(fig, path)


def plot_calibration(y_true: np.ndarray | pd.Series, probabilities: np.ndarray, path: Path) -> Path:
    """Predicted probability against the observed churn rate, in 10 equal-size groups."""
    observed, predicted = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot(
        [0, 1], [0, 1], color=REFERENCE, linestyle="--", linewidth=1.5, label="Idealna kalibracja"
    )
    ax.plot(
        predicted,
        observed,
        marker="o",
        markersize=7,
        linewidth=2,
        color=COLOR_STAYED,
        label="Model",
    )
    ax.set_xlabel("Średnie przewidywane prawdopodobieństwo odejścia")
    ax.set_ylabel("Rzeczywisty odsetek odejść")
    ax.set_title("Kalibracja prawdopodobieństw – zbiór testowy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    return save_figure(fig, path)


def plot_odds_ratios(table: pd.DataFrame, path: Path, *, top: int = 15) -> Path:
    """Strongest odds ratios on a logarithmic scale (orange: raises churn, blue: lowers)."""
    rows = table.head(top).iloc[::-1]
    colors = [COLOR_CHURNED if ratio > 1 else COLOR_STAYED for ratio in rows["odds_ratio"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(rows) + 1.2))
    ax.barh(rows["feature"], rows["odds_ratio"] - 1, left=1, color=colors, height=0.6)
    ax.axvline(1, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
    ax.xaxis.set_minor_formatter(lambda value, _: "")
    ax.set_xlabel("Iloraz szans (skala logarytmiczna; > 1 zwiększa szansę odejścia)")
    ax.set_title(f"Regresja logistyczna – {len(rows)} najsilniejszych efektów")
    ax.xaxis.grid(True, which="both")
    ax.set_axisbelow(True)
    return save_figure(fig, path)


def plot_permutation_importance(table: pd.DataFrame, path: Path) -> Path:
    """Drop in ROC-AUC after shuffling each feature, with its standard deviation."""
    rows = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(rows) + 1.2))
    ax.barh(
        rows["feature"],
        rows["importance_mean"],
        xerr=rows["importance_std"],
        color=COLOR_STAYED,
        height=0.6,
        error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2},
    )
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("Spadek ROC-AUC po permutacji cechy")
    ax.set_title("Ważność permutacyjna cech – zbiór testowy")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)
