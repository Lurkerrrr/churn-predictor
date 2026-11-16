"""Exploratory data analysis charts.

Every function takes the cleaned DataFrame, saves one PNG figure and returns its path.
Chart text is in Polish because the figures are used in the project documentation.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files only; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from churn.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN  # noqa: E402

# Validated categorical pair (colour-blind safe, >= 3:1 contrast on white).
COLOR_STAYED = "#2a78d6"
COLOR_CHURNED = "#eb6834"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8984"

CLASS_LABELS = {0: "Pozostał", 1: "Odszedł"}
CLASS_COLORS = {0: COLOR_STAYED, 1: COLOR_CHURNED}

# Diverging map for correlations: blue (negative) - neutral grey - red (positive).
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "correlation", ["#184f95", "#86b6ef", "#f0efec", "#ef9a99", "#a32d2d"]
)

TENURE_BINS = (-1, 12, 24, 36, 48, 60, 72)
TENURE_LABELS = ("0–12", "13–24", "25–36", "37–48", "49–60", "61–72")

DPI = 150


def apply_style() -> None:
    """Shared chart style: recessive axes and grid, readable text."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
        }
    )


def format_percent(value: float, decimals: int = 1) -> str:
    """Format a fraction as a Polish-style percentage, e.g. 0.2654 -> '26,5%'."""
    return f"{value * 100:.{decimals}f}%".replace(".", ",")


def save_figure(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_target_distribution(frame: pd.DataFrame, path: Path) -> Path:
    """Number and share of customers who stayed and who churned."""
    counts = frame[TARGET_COLUMN].value_counts().reindex([0, 1])
    shares = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    labels = [CLASS_LABELS[c] for c in counts.index]
    ax.barh(labels, counts.values, color=[CLASS_COLORS[c] for c in counts.index], height=0.6)
    for y, (count, share) in enumerate(zip(counts.values, shares.values, strict=True)):
        ax.text(count, y, f"  {count} ({format_percent(share)})", va="center", color=TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_xlabel("Liczba klientów")
    ax.set_title("Rozkład zmiennej celu Churn")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)


def plot_numeric_distributions(frame: pd.DataFrame, path: Path) -> Path:
    """Histograms of numeric features, separately for customers who stayed and churned."""
    titles = {
        "tenure": "Staż klienta [miesiące]",
        "MonthlyCharges": "Opłata miesięczna",
        "TotalCharges": "Opłaty łączne",
    }
    fig, axes = plt.subplots(1, len(NUMERIC_COLUMNS), figsize=(12, 3.4))
    for ax, column in zip(axes, NUMERIC_COLUMNS, strict=True):
        bins = np.histogram_bin_edges(frame[column], bins=30)
        for cls in (0, 1):
            ax.hist(
                frame.loc[frame[TARGET_COLUMN] == cls, column],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=CLASS_COLORS[cls],
                label=CLASS_LABELS[cls],
            )
        ax.set_title(f"{column}")
        ax.set_xlabel(titles[column])
        ax.set_ylabel("Gęstość")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper right")
    fig.suptitle("Rozkład zmiennych liczbowych wg zmiennej celu", color=TEXT_PRIMARY)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_numeric_boxplots(frame: pd.DataFrame, path: Path) -> Path:
    """Box plots of numeric features for customers who stayed and churned."""
    fig, axes = plt.subplots(1, len(NUMERIC_COLUMNS), figsize=(12, 3.4))
    for ax, column in zip(axes, NUMERIC_COLUMNS, strict=True):
        groups = [frame.loc[frame[TARGET_COLUMN] == cls, column] for cls in (0, 1)]
        parts = ax.boxplot(
            groups,
            tick_labels=[CLASS_LABELS[0], CLASS_LABELS[1]],
            widths=0.5,
            patch_artist=True,
            medianprops={"color": TEXT_PRIMARY, "linewidth": 1.5},
            whiskerprops={"color": TEXT_SECONDARY},
            capprops={"color": TEXT_SECONDARY},
            flierprops={"marker": "o", "markersize": 3, "markeredgecolor": REFERENCE},
        )
        for box, cls in zip(parts["boxes"], (0, 1), strict=True):
            box.set_facecolor(CLASS_COLORS[cls])
            box.set_edgecolor(CLASS_COLORS[cls])
            box.set_alpha(0.85)
        ax.set_title(column)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    fig.suptitle("Wykresy pudełkowe zmiennych liczbowych wg zmiennej celu", color=TEXT_PRIMARY)
    fig.tight_layout()
    return save_figure(fig, path)


def churn_rate_by(frame: pd.DataFrame, column: str) -> pd.Series:
    """Share of churned customers in each category of ``column``, highest first."""
    return frame.groupby(column, observed=True)[TARGET_COLUMN].mean().sort_values(ascending=False)


def plot_churn_rate_by_category(frame: pd.DataFrame, path: Path) -> Path:
    """Churn rate in each category of every categorical feature, against the overall rate."""
    overall = frame[TARGET_COLUMN].mean()
    columns = CATEGORICAL_COLUMNS
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 2.6 * n_rows))
    for ax, column in zip(axes.flat, columns, strict=False):
        rates = churn_rate_by(frame, column)
        labels = [str(v) for v in rates.index]
        ax.barh(labels, rates.values, color=COLOR_CHURNED, height=0.6)
        ax.axvline(overall, color=REFERENCE, linewidth=1, zorder=1)
        for y, rate in enumerate(rates.values):
            ax.text(
                rate + 0.01,
                y,
                format_percent(rate, 0),
                va="center",
                fontsize=7,
                color=TEXT_PRIMARY,
                zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
        ax.invert_yaxis()
        ax.set_xlim(0, 0.62)
        ax.xaxis.set_major_formatter(lambda x, _: format_percent(x, 0))
        ax.set_title(column, fontsize=9)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(columns) :]:
        ax.set_visible(False)
    fig.suptitle(
        f"Odsetek odejść w kategoriach zmiennych (linia: średnia {format_percent(overall)})",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout()
    return save_figure(fig, path)


def plot_correlation_heatmap(frame: pd.DataFrame, path: Path) -> Path:
    """Pearson correlation between numeric features and the target."""
    columns = [*NUMERIC_COLUMNS, TARGET_COLUMN]
    corr = frame[columns].corr()

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(corr.values, cmap=CORRELATION_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            value = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}".replace(".", ","),
                ha="center",
                va="center",
                color="white" if abs(value) > 0.6 else TEXT_PRIMARY,
                fontsize=9,
            )
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Współczynnik korelacji Pearsona")
    ax.set_title("Macierz korelacji zmiennych liczbowych")
    return save_figure(fig, path)


def plot_tenure_vs_monthly_charges(frame: pd.DataFrame, path: Path) -> Path:
    """Tenure against monthly charges, coloured by the target."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for cls in (0, 1):
        subset = frame[frame[TARGET_COLUMN] == cls]
        ax.scatter(
            subset["tenure"],
            subset["MonthlyCharges"],
            s=9,
            alpha=0.45,
            color=CLASS_COLORS[cls],
            label=CLASS_LABELS[cls],
            linewidths=0,
        )
    ax.set_xlabel("tenure – staż klienta [miesiące]")
    ax.set_ylabel("MonthlyCharges – opłata miesięczna")
    ax.set_title("Staż klienta a opłata miesięczna", loc="left")
    legend = ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, markerscale=2.5, borderaxespad=0.2
    )
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    ax.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)


def plot_churn_rate_by_tenure(frame: pd.DataFrame, path: Path) -> Path:
    """Churn rate in tenure groups of one year."""
    groups = pd.cut(frame["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    rates = frame.groupby(groups, observed=True)[TARGET_COLUMN].mean()

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(rates.index.astype(str), rates.values, color=COLOR_CHURNED, width=0.6)
    for x, rate in enumerate(rates.values):
        ax.text(x, rate, format_percent(rate), ha="center", va="bottom", color=TEXT_PRIMARY)
    ax.yaxis.set_major_formatter(lambda y, _: format_percent(y, 0))
    ax.set_xlabel("Staż klienta [miesiące]")
    ax.set_ylabel("Odsetek odejść")
    ax.set_title("Odsetek odejść wg stażu klienta")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    return save_figure(fig, path)
