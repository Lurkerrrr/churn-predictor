"""Expected structure of the Telco Customer Churn data and its validation."""

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from churn.config import ID_COLUMN, TARGET_COLUMN
from churn.exceptions import SchemaValidationError


class ColumnKind(Enum):
    IDENTIFIER = "identifier"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    TARGET = "target"


@dataclass(frozen=True)
class ColumnSpec:
    """Specification of one expected column."""

    name: str
    kind: ColumnKind
    allowed_values: frozenset | None = None
    min_value: float | None = None
    allow_blank: bool = False


_YES_NO = frozenset({"Yes", "No"})
_INTERNET_ADDON = frozenset({"Yes", "No", "No internet service"})

TELCO_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec(ID_COLUMN, ColumnKind.IDENTIFIER),
    ColumnSpec("gender", ColumnKind.CATEGORICAL, frozenset({"Male", "Female"})),
    ColumnSpec("SeniorCitizen", ColumnKind.CATEGORICAL, frozenset({0, 1})),
    ColumnSpec("Partner", ColumnKind.CATEGORICAL, _YES_NO),
    ColumnSpec("Dependents", ColumnKind.CATEGORICAL, _YES_NO),
    ColumnSpec("tenure", ColumnKind.NUMERIC, min_value=0),
    ColumnSpec("PhoneService", ColumnKind.CATEGORICAL, _YES_NO),
    ColumnSpec(
        "MultipleLines", ColumnKind.CATEGORICAL, frozenset({"Yes", "No", "No phone service"})
    ),
    ColumnSpec("InternetService", ColumnKind.CATEGORICAL, frozenset({"DSL", "Fiber optic", "No"})),
    ColumnSpec("OnlineSecurity", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec("OnlineBackup", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec("DeviceProtection", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec("TechSupport", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec("StreamingTV", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec("StreamingMovies", ColumnKind.CATEGORICAL, _INTERNET_ADDON),
    ColumnSpec(
        "Contract", ColumnKind.CATEGORICAL, frozenset({"Month-to-month", "One year", "Two year"})
    ),
    ColumnSpec("PaperlessBilling", ColumnKind.CATEGORICAL, _YES_NO),
    ColumnSpec(
        "PaymentMethod",
        ColumnKind.CATEGORICAL,
        frozenset(
            {
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            }
        ),
    ),
    ColumnSpec("MonthlyCharges", ColumnKind.NUMERIC, min_value=0),
    # Blank for customers with tenure 0 (not billed yet); handled by the cleaner.
    ColumnSpec("TotalCharges", ColumnKind.NUMERIC, min_value=0, allow_blank=True),
    ColumnSpec(TARGET_COLUMN, ColumnKind.TARGET, _YES_NO),
)


class SchemaValidator:
    """Checks a raw DataFrame against a schema and reports every problem found.

    Args:
        schema: expected columns.
        require_target: whether the target column must be present. Training data needs it;
            data of new customers passed for prediction does not.
    """

    def __init__(
        self, schema: tuple[ColumnSpec, ...] = TELCO_SCHEMA, *, require_target: bool = True
    ) -> None:
        self._schema = schema
        self._require_target = require_target

    def validate(self, frame: pd.DataFrame) -> None:
        """Validate the frame.

        Raises:
            SchemaValidationError: listing all detected problems.
        """
        if frame.empty:
            raise SchemaValidationError(["the data contains no rows"])

        problems: list[str] = []
        for spec in self._schema:
            if spec.name not in frame.columns:
                if spec.kind is not ColumnKind.TARGET or self._require_target:
                    problems.append(f"missing column '{spec.name}'")
                continue
            problems.extend(self._check_column(frame[spec.name], spec))

        if problems:
            raise SchemaValidationError(problems)

    @staticmethod
    def _check_column(column: pd.Series, spec: ColumnSpec) -> list[str]:
        if spec.kind is ColumnKind.IDENTIFIER:
            return SchemaValidator._check_identifier(column)
        if spec.kind is ColumnKind.NUMERIC:
            return SchemaValidator._check_numeric(column, spec)
        return SchemaValidator._check_allowed(column, spec)

    @staticmethod
    def _check_identifier(column: pd.Series) -> list[str]:
        problems = []
        if column.isna().any():
            problems.append(f"column '{column.name}' contains empty identifiers")
        duplicated = column.dropna().duplicated().sum()
        if duplicated:
            problems.append(f"column '{column.name}' contains {duplicated} duplicated identifiers")
        return problems

    @staticmethod
    def _check_numeric(column: pd.Series, spec: ColumnSpec) -> list[str]:
        values = column
        if spec.allow_blank and pd.api.types.is_string_dtype(column.dtype):
            values = column.where(column.str.strip() != "")
        numeric = pd.to_numeric(values, errors="coerce")

        problems = []
        not_numeric = numeric.isna() & values.notna()
        if not_numeric.any():
            examples = ", ".join(repr(v) for v in values[not_numeric].unique()[:3])
            problems.append(
                f"column '{spec.name}' has {not_numeric.sum()} non-numeric values (e.g. {examples})"
            )
        if not spec.allow_blank and values.isna().any():
            problems.append(f"column '{spec.name}' has {values.isna().sum()} empty values")
        if spec.min_value is not None and (numeric < spec.min_value).any():
            problems.append(
                f"column '{spec.name}' has {(numeric < spec.min_value).sum()} values "
                f"below {spec.min_value}"
            )
        return problems

    @staticmethod
    def _check_allowed(column: pd.Series, spec: ColumnSpec) -> list[str]:
        if column.isna().any():
            return [f"column '{spec.name}' has {column.isna().sum()} empty values"]
        if spec.allowed_values is None:
            return []
        unexpected = set(column.unique()) - spec.allowed_values
        if unexpected:
            shown = ", ".join(sorted(repr(v) for v in unexpected)[:5])
            return [f"column '{spec.name}' has unexpected values: {shown}"]
        return []
