"""Hyperparameter tuning, model selection and the check of an excluded feature.

Everything here works on training data only, using cross-validation; the test set is
reserved for the final evaluation.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from churn.features.preprocessing import build_preprocessor
from churn.models.base import BaseChurnModel, create_model

# Hyperparameter grids searched for each model (parameter names of the classifier).
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "random_forest": {
        "max_depth": [None, 6, 10, 15],
        "min_samples_leaf": [1, 5, 10, 20],
        "max_features": ["sqrt", 0.5],
    },
    "gradient_boosting": {
        "learning_rate": [0.03, 0.1],
        "max_leaf_nodes": [7, 15, 31],
        "min_samples_leaf": [20, 50],
        "l2_regularization": [0.0, 1.0],
    },
}

# Models ordered from the simplest to the most complex, for the one-standard-error rule.
COMPLEXITY_ORDER: tuple[str, ...] = (
    "baseline",
    "logistic_regression",
    "gradient_boosting",
    "random_forest",
)

TUNING_METRIC = "roc_auc"


@dataclass(frozen=True)
class TuningResult:
    """Best hyperparameters of one model and its cross-validated score with them."""

    model: str
    params: dict[str, Any]
    cv_mean: float
    cv_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "params": dict(self.params),
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
        }


def stratified_folds(folds: int, random_state: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)


def tune_model(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    folds: int,
    random_state: int,
    grid: Mapping[str, Sequence[Any]] | None = None,
) -> TuningResult:
    """Find the hyperparameters with the best cross-validated ROC-AUC (grid search)."""
    grid = PARAM_GRIDS[name] if grid is None else grid
    pipeline = create_model(name, random_state=random_state).build_pipeline()
    search = GridSearchCV(
        pipeline,
        {f"classifier__{param}": list(values) for param, values in grid.items()},
        scoring=TUNING_METRIC,
        cv=stratified_folds(folds, random_state),
        n_jobs=-1,
    )
    search.fit(X, y)
    best = search.best_index_
    params = {key.removeprefix("classifier__"): value for key, value in search.best_params_.items()}
    return TuningResult(
        model=name,
        params=params,
        cv_mean=round(float(search.cv_results_["mean_test_score"][best]), 4),
        cv_std=round(float(search.cv_results_["std_test_score"][best]), 4),
    )


def select_model(results: Iterable[TuningResult]) -> TuningResult:
    """Choose a model with the one-standard-error rule.

    Among the models whose score is within one standard deviation of the best score,
    the simplest one (see ``COMPLEXITY_ORDER``) is chosen: such differences are not
    meaningful, and a simpler model is easier to interpret and less likely to overfit.
    """
    results = list(results)
    if not results:
        raise ValueError("No tuning results to choose from")
    best = max(results, key=lambda result: result.cv_mean)
    lower_bound = best.cv_mean - best.cv_std
    candidates = [result for result in results if result.cv_mean >= lower_bound]

    def complexity(result: TuningResult) -> int:
        if result.model in COMPLEXITY_ORDER:
            return COMPLEXITY_ORDER.index(result.model)
        return len(COMPLEXITY_ORDER)

    return min(candidates, key=complexity)


def feature_inclusion_effect(
    model: BaseChurnModel,
    X: pd.DataFrame,
    y: pd.Series,
    feature: str,
    *,
    folds: int,
    random_state: int,
) -> dict[str, float]:
    """Cross-validated ROC-AUC of a model without and with an excluded feature."""
    classifier = model.build_pipeline().named_steps["classifier"]
    cv = stratified_folds(folds, random_state)
    scores = {}
    for label, excluded in (("without", (feature,)), ("with", ())):
        pipeline = Pipeline(
            [("preprocessing", build_preprocessor(excluded=excluded)), ("classifier", classifier)]
        )
        values = cross_val_score(pipeline, X, y, cv=cv, scoring=TUNING_METRIC)
        scores[f"{label}_mean"] = round(float(values.mean()), 4)
        scores[f"{label}_std"] = round(float(values.std()), 4)
    scores["difference"] = round(scores["with_mean"] - scores["without_mean"], 4)
    return scores
