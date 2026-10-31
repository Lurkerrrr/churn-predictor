"""Feature preprocessing: encoding of categorical features and scaling of numeric ones."""

from collections.abc import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import CATEGORICAL_COLUMNS, EXCLUDED_FEATURES, NUMERIC_COLUMNS


def feature_columns(excluded: Iterable[str] = EXCLUDED_FEATURES) -> tuple[list[str], list[str]]:
    """Return (categorical, numeric) feature columns, without the excluded ones."""
    excluded = set(excluded)
    categorical = [column for column in CATEGORICAL_COLUMNS if column not in excluded]
    numeric = [column for column in NUMERIC_COLUMNS if column not in excluded]
    return categorical, numeric


def build_preprocessor(excluded: Iterable[str] = EXCLUDED_FEATURES) -> ColumnTransformer:
    """Create an unfitted transformer turning cleaned data into model features.

    - Categorical features are one-hot encoded. For yes/no features one column is dropped
      (one column per binary feature). Unknown categories raise an error: the schema
      validator rejects them earlier, so reaching the encoder with one indicates a bug.
    - Numeric features are standardised (mean 0, standard deviation 1).
    - All other columns (excluded features, the target) are dropped.

    The transformer learns encodings and scaling parameters only from the data passed to
    ``fit``; used inside a ``Pipeline`` this prevents leakage from validation or test data.
    """
    categorical, numeric = feature_columns(excluded)
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(drop="if_binary", handle_unknown="error", sparse_output=False),
                categorical,
            ),
            ("numeric", StandardScaler(), numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
