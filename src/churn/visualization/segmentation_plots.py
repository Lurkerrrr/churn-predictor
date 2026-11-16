"""Charts of the customer segmentation (Polish labels)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from churn.segmentation.clustering import ClusterScore
from churn.visualization.plots import (
    COLOR_STAYED,
    REFERENCE,
    TEXT_PRIMARY,
    format_percent,
    save_figure,
)

# Validated categorical palette in fixed order (blue, orange, aqua, yellow, ...).
# Two of the colours have low contrast on white, so segments are also labelled directly.
SEGMENT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")


def segment_color(number: int) -> str:
    """Colour of a segment number (1-based), cycling only beyond the palette size."""
    return SEGMENT_COLORS[(number - 1) % len(SEGMENT_COLORS)]


def plot_cluster_selection(scores: Sequence[ClusterScore], chosen: int, path: Path) -> Path:
    """Silhouette and Calinski-Harabasz scores for each number of segments."""
    ks = [score.k for score in scores]
    panels = (
        ("silhouette", "Współczynnik silhouette (więcej = lepiej)"),
        ("calinski_harabasz", "Indeks Calinskiego-Harabasza (więcej = lepiej)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (attribute, title) in zip(axes, panels, strict=True):
        values = [getattr(score, attribute) for score in scores]
        ax.plot(ks, values, marker="o", markersize=7, linewidth=2, color=COLOR_STAYED)
        chosen_value = values[ks.index(chosen)]
        ax.plot(
            [chosen],
            [chosen_value],
            marker="o",
            markersize=12,
            markerfacecolor="none",
            markeredgewidth=2,
            color=TEXT_PRIMARY,
        )
        ax.set_xticks(ks)
        ax.set_xlabel("Liczba segmentów k")
        ax.set_title(title, fontsize=10)
        ax.grid(True)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"Wybór liczby segmentów (k-średnich) – wybrane k = {chosen} (zaznaczone)",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout()
    return save_figure(fig, path)


def plot_segments(
    X: pd.DataFrame,
    segments: np.ndarray,
    names: Mapping[int, str],
    centroids: pd.DataFrame,
    path: Path,
) -> Path:
    """Customers by tenure and monthly charge, coloured by segment, with labelled centres."""
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for number, name in names.items():
        mask = segments == number
        ax.scatter(
            X.loc[mask, "tenure"],
            X.loc[mask, "MonthlyCharges"],
            s=9,
            alpha=0.45,
            color=segment_color(number),
            linewidths=0,
            label=f"{number}. {name}",
        )
    for number, (tenure, charges) in centroids[["tenure", "MonthlyCharges"]].iterrows():
        ax.scatter(
            [tenure],
            [charges],
            s=140,
            marker="X",
            color=segment_color(number),
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        ax.annotate(
            str(number),
            (tenure, charges),
            textcoords="offset points",
            xytext=(9, 6),
            fontsize=11,
            fontweight="bold",
            color=TEXT_PRIMARY,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85},
        )
    ax.set_xlabel("tenure – staż klienta [miesiące]")
    ax.set_ylabel("MonthlyCharges – opłata miesięczna")
    ax.set_title("Segmenty klientów (× – środek segmentu)", loc="left")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=2.5)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    ax.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)


def plot_segment_churn_rates(profiles: pd.DataFrame, overall_rate: float, path: Path) -> Path:
    """Churn rate of every segment against the overall rate, with each segment's share."""
    labels = [f"{number}. {name}" for number, name in profiles["name"].items()]
    rates = profiles["churn_rate"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(profiles) + 1.4))
    ax.barh(labels, rates, color=[segment_color(n) for n in profiles.index], height=0.6)
    ax.axvline(overall_rate, color=REFERENCE, linewidth=1, zorder=1)
    for y, (rate, share) in enumerate(zip(rates, profiles["share"], strict=True)):
        ax.text(
            rate + 0.01,
            y,
            f"{format_percent(rate)}  (udział {format_percent(share, 0)})",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
            zorder=3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.invert_yaxis()
    ax.set_xlim(0, max(rates.max() * 1.45, overall_rate * 1.2))
    ax.xaxis.set_major_formatter(lambda value, _: format_percent(value, 0))
    ax.set_xlabel(f"Odsetek odejść (linia: średnia {format_percent(overall_rate)})")
    ax.set_title("Odsetek odejść w segmentach")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)
