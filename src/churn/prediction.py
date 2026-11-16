"""Scoring of customers with a trained model: churn probability, risk class and segment."""

import numpy as np
import pandas as pd

from churn.models.base import BaseChurnModel
from churn.segmentation.clustering import CustomerSegmentation

RISK_HIGH = "high"
RISK_LOW = "low"


def score_customers(
    model: BaseChurnModel,
    customers: pd.DataFrame,
    segmentation: CustomerSegmentation | None = None,
) -> pd.DataFrame:
    """Score cleaned customer data (indexed by customer ID).

    Returns one row per customer, sorted from the highest probability of churn:
    ``churn_probability``, ``risk`` ("high" when the probability reaches the model's
    decision threshold, otherwise "low") and, when a segmentation is given, the customer's
    ``segment`` number and ``segment_name``.
    """
    probabilities = model.predict_proba(customers)
    result = pd.DataFrame(
        {
            "churn_probability": np.round(probabilities, 4),
            "risk": np.where(probabilities >= model.threshold, RISK_HIGH, RISK_LOW),
        },
        index=customers.index,
    )
    if segmentation is not None:
        segments = segmentation.predict(customers)
        names = segmentation.names
        result["segment"] = segments
        result["segment_name"] = [names[number] for number in segments]
    return result.sort_values("churn_probability", ascending=False, kind="stable")
