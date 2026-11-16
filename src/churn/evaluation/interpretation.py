"""Interpretation of a trained model: which features drive the prediction of churn."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from churn.features.preprocessing import feature_columns
from churn.models.base import BaseChurnModel


def odds_ratios(model: BaseChurnModel) -> pd.DataFrame:
    """Coefficients of a fitted logistic regression as odds ratios.

    An odds ratio above 1 means the feature increases the odds of churn, below 1 that it
    decreases them. For one-hot encoded features the comparison is with the category
    dropped or not active; numeric features are standardised, so their ratio refers to an
    increase by one standard deviation. Rows are sorted by the strength of the effect.

    Raises:
        TypeError: the model is not a logistic regression.
    """
    classifier = model.pipeline.named_steps["classifier"]
    if not isinstance(classifier, LogisticRegression):
        raise TypeError(f"Odds ratios need a logistic regression, got '{model.name}'")
    names = model.pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefficients = classifier.coef_[0]
    table = pd.DataFrame(
        {
            "feature": names,
            "coefficient": np.round(coefficients, 4),
            "odds_ratio": np.round(np.exp(coefficients), 4),
        }
    )
    order = np.argsort(-np.abs(coefficients))
    return table.iloc[order].reset_index(drop=True)


def permutation_importances(
    model: BaseChurnModel,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    repeats: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Drop in ROC-AUC when the values of one input feature are shuffled.

    Computed on held-out data, so it shows what the model relies on for unseen
    customers. Correlated features share their importance and can each look less
    important than they are. Rows are sorted from the most important feature.
    """
    categorical, numeric = feature_columns()
    features = X[categorical + numeric]
    result = permutation_importance(
        model.pipeline,
        features,
        y,
        scoring="roc_auc",
        n_repeats=repeats,
        random_state=random_state,
    )
    table = pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": np.round(result.importances_mean, 4),
            "importance_std": np.round(result.importances_std, 4),
        }
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)
