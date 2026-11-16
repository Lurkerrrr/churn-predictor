"""Evaluation of a trained model on held-out data and the check of acceptance criteria."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn.models.base import BaseChurnModel

# Acceptance criteria of the specification (section 7).
MIN_ROC_AUC = 0.80
MIN_RECALL = 0.70


def classification_metrics(
    y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float]:
    """Ranking metrics from probabilities, the rest from predictions at ``threshold``."""
    predictions = (probabilities >= threshold).astype("int64")
    values = {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "accuracy": accuracy_score(y_true, predictions),
        "brier": brier_score_loss(y_true, probabilities),
    }
    return {name: round(float(value), 4) for name, value in values.items()}


def confusion_counts(y_true: pd.Series | np.ndarray, predictions: np.ndarray) -> dict[str, int]:
    """Confusion matrix as named counts (churn = positive class)."""
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def bootstrap_roc_auc_interval(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ROC-AUC.

    Rows are resampled with replacement; resamples containing a single class (where
    ROC-AUC is undefined) are skipped.
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(resamples):
        rows = rng.integers(0, len(y_true), len(y_true))
        if np.unique(y_true[rows]).size < 2:
            continue
        scores.append(roc_auc_score(y_true[rows], probabilities[rows]))
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(scores, [tail, 100 - tail])
    return round(float(low), 4), round(float(high), 4)


@dataclass(frozen=True)
class Evaluation:
    """Results of one model on held-out data."""

    model: str
    threshold: float
    metrics: dict[str, float]
    confusion: dict[str, int]
    roc_auc_interval: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "threshold": self.threshold,
            "metrics": dict(self.metrics),
            "confusion": dict(self.confusion),
            "roc_auc_95ci": list(self.roc_auc_interval),
        }


def evaluate_model(
    model: BaseChurnModel, X: pd.DataFrame, y: pd.Series, *, random_state: int = 42
) -> Evaluation:
    """Evaluate a fitted model at its own decision threshold."""
    probabilities = model.predict_proba(X)
    return Evaluation(
        model=model.name,
        threshold=model.threshold,
        metrics=classification_metrics(y, probabilities, model.threshold),
        confusion=confusion_counts(y, model.predict(X)),
        roc_auc_interval=bootstrap_roc_auc_interval(y, probabilities, random_state=random_state),
    )


@dataclass(frozen=True)
class AcceptanceCheck:
    criterion: str
    required: str
    actual: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "required": self.required,
            "actual": self.actual,
            "passed": self.passed,
        }


def check_acceptance(model: Evaluation, baseline: Evaluation) -> list[AcceptanceCheck]:
    """Check the measurable acceptance criteria of the specification."""
    m, b = model.metrics, baseline.metrics
    return [
        AcceptanceCheck("ROC-AUC", f">= {MIN_ROC_AUC}", m["roc_auc"], m["roc_auc"] >= MIN_ROC_AUC),
        AcceptanceCheck("Recall", f">= {MIN_RECALL}", m["recall"], m["recall"] >= MIN_RECALL),
        AcceptanceCheck(
            "ROC-AUC above baseline", f"> {b['roc_auc']}", m["roc_auc"], m["roc_auc"] > b["roc_auc"]
        ),
        AcceptanceCheck("F1 above baseline", f"> {b['f1']}", m["f1"], m["f1"] > b["f1"]),
    ]
