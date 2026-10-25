"""Single entry point for obtaining clean data: read -> validate -> clean."""

from pathlib import Path

import pandas as pd

from churn.data.cleaner import TelcoCleaner
from churn.data.schema import SchemaValidator
from churn.io.files import read_csv


def load_dataset(path: Path, *, require_target: bool = True) -> pd.DataFrame:
    """Read a Telco CSV file, validate it and return the cleaned DataFrame.

    Args:
        path: CSV file in the format of the Telco Customer Churn dataset.
        require_target: ``False`` for data of new customers (no ``Churn`` column).

    Raises:
        DataLoadError: the file cannot be read.
        SchemaValidationError: the data does not match the expected schema.
        DataQualityError: the data cannot be cleaned safely.
    """
    raw = read_csv(path)
    SchemaValidator(require_target=require_target).validate(raw)
    return TelcoCleaner().clean(raw)
