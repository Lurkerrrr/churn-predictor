"""Separating features from the target and splitting data into training and test sets."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import TARGET_COLUMN
from churn.exceptions import DataQualityError


@dataclass(frozen=True)
class DataSplit:
    """Training and test data.

    The dataclass is frozen, so its attributes cannot be rebound to other objects.
    The DataFrames it refers to are still mutable objects; code using a split must not
    modify them in place.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (features, target) from cleaned data.

    Raises:
        DataQualityError: the target column is missing.
    """
    if TARGET_COLUMN not in frame.columns:
        raise DataQualityError(f"Target column '{TARGET_COLUMN}' is missing")
    return frame.drop(columns=[TARGET_COLUMN]), frame[TARGET_COLUMN]


def stratified_split(frame: pd.DataFrame, *, test_size: float, random_state: int) -> DataSplit:
    """Split cleaned data into training and test sets with the same churn proportion."""
    X, y = split_features_target(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return DataSplit(X_train, X_test, y_train, y_test)
