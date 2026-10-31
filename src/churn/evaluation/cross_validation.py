"""Cross-validated comparison of models on the training data."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from churn.models.base import BaseChurnModel

# Metric name -> scikit-learn scorer. Precision is undefined for a model that never predicts
# churn (e.g. the baseline); it is reported as 0 instead of raising warnings.
SCORING: dict[str, Any] = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "accuracy": "accuracy",
    "brier": "neg_brier_score",
}

# Scikit-learn negates error metrics so that higher is always better; they are reported
# with their natural sign (lower Brier score = better probabilities).
NEGATED_METRICS = frozenset({"brier"})


@dataclass(frozen=True)
class CrossValidationResult:
    """Mean and standard deviation of each metric over the folds, for one model."""

    model: str
    mean: dict[str, float]
    std: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "mean": dict(self.mean), "std": dict(self.std)}


def cross_validate_model(
    model: BaseChurnModel, X: pd.DataFrame, y: pd.Series, *, folds: int, random_state: int
) -> CrossValidationResult:
    """Evaluate a model with stratified k-fold cross-validation.

    In every fold the whole pipeline, preprocessing included, is fitted only on that
    fold's training part, so the validation part never influences the model.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(model.build_pipeline(), X, y, cv=cv, scoring=SCORING)

    mean, std = {}, {}
    for metric in SCORING:
        values = np.asarray(scores[f"test_{metric}"], dtype=float)
        if metric in NEGATED_METRICS:
            values = -values
        mean[metric] = round(float(values.mean()), 4)
        std[metric] = round(float(values.std()), 4)
    return CrossValidationResult(model.name, mean, std)


def compare_models(
    models: Iterable[BaseChurnModel],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    folds: int,
    random_state: int,
) -> list[CrossValidationResult]:
    """Cross-validate several models on the same folds."""
    return [
        cross_validate_model(model, X, y, folds=folds, random_state=random_state)
        for model in models
    ]


def results_table(results: Iterable[CrossValidationResult]) -> pd.DataFrame:
    """Results as a table: one row per model, 'mean ± std' per metric."""
    rows = {
        result.model: {
            metric: f"{result.mean[metric]:.3f} ± {result.std[metric]:.3f}"
            for metric in result.mean
        }
        for result in results
    }
    return pd.DataFrame.from_dict(rows, orient="index")
