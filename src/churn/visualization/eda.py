"""Exploratory data analysis report: all charts plus a JSON summary of key statistics."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from churn.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN
from churn.io.files import write_json
from churn.visualization import plots

PlotFunction = Callable[[pd.DataFrame, Path], Path]

# File name -> chart. Order follows the order of figures in the documentation.
EDA_FIGURES: dict[str, PlotFunction] = {
    "01_target_distribution.png": plots.plot_target_distribution,
    "02_numeric_distributions.png": plots.plot_numeric_distributions,
    "03_numeric_boxplots.png": plots.plot_numeric_boxplots,
    "04_churn_rate_by_category.png": plots.plot_churn_rate_by_category,
    "05_churn_rate_by_tenure.png": plots.plot_churn_rate_by_tenure,
    "06_tenure_vs_monthly_charges.png": plots.plot_tenure_vs_monthly_charges,
    "07_correlation_heatmap.png": plots.plot_correlation_heatmap,
}


def iter_category_churn_rates(frame: pd.DataFrame) -> Iterator[tuple[str, dict[str, float]]]:
    """Yield (column, {category: churn rate}) for every categorical feature."""
    for column in CATEGORICAL_COLUMNS:
        rates = plots.churn_rate_by(frame, column)
        yield column, {str(k): round(float(v), 4) for k, v in rates.items()}


def build_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Key statistics of the cleaned dataset, as plain JSON-serialisable values."""
    target = frame[TARGET_COLUMN]
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "churned": int(target.sum()),
        "churn_rate": round(float(target.mean()), 4),
        "missing_values": int(frame.isna().sum().sum()),
        "zero_total_charges": int((frame["TotalCharges"] == 0).sum()),
        "numeric_summary": {
            column: {
                stat: round(float(value), 2) for stat, value in frame[column].describe().items()
            }
            for column in NUMERIC_COLUMNS
        },
        "numeric_median_by_target": {
            column: {
                plots.CLASS_LABELS[int(cls)]: round(float(value), 2)
                for cls, value in frame.groupby(TARGET_COLUMN)[column].median().items()
            }
            for column in NUMERIC_COLUMNS
        },
        "correlation_with_target": {
            column: round(float(frame[column].corr(target)), 4) for column in NUMERIC_COLUMNS
        },
        "churn_rate_by_category": dict(iter_category_churn_rates(frame)),
    }


def generate_eda_report(frame: pd.DataFrame, figures_dir: Path, reports_dir: Path) -> list[Path]:
    """Save all EDA figures and the JSON summary. Returns paths of the created files."""
    plots.apply_style()
    created = [plot(frame, Path(figures_dir) / name) for name, plot in EDA_FIGURES.items()]
    created.append(write_json(build_summary(frame), Path(reports_dir) / "eda_summary.json"))
    return created
