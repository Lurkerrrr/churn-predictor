"""Tuning of the decision threshold turning churn probabilities into yes/no predictions."""

import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV

from churn.evaluation.tuning import stratified_folds
from churn.models.base import BaseChurnModel


def tune_threshold(
    model: BaseChurnModel, X: pd.DataFrame, y: pd.Series, *, folds: int, random_state: int
) -> float:
    """Return the decision threshold maximising F1 of the churn class.

    The threshold is chosen with internal cross-validation, so it is never tuned on
    the same data the classifier was fitted on. The model object itself is not fitted.
    """
    tuner = TunedThresholdClassifierCV(
        model.build_pipeline(),
        scoring=make_scorer(f1_score),
        cv=stratified_folds(folds, random_state),
    )
    tuner.fit(X, y)
    return round(float(tuner.best_threshold_), 4)
