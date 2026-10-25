"""Cleaning of validated Telco Customer Churn data."""

import pandas as pd

from churn.config import ID_COLUMN, REDUNDANT_SERVICE_VALUES, TARGET_COLUMN
from churn.exceptions import DataQualityError


class TelcoCleaner:
    """Turns validated raw data into a clean, analysis-ready DataFrame.

    The input frame is never modified; a cleaned copy is returned. Cleaning steps:

    1. ``customerID`` becomes the index: it identifies rows (e.g. in predictions)
       but is not a feature.
    2. ``TotalCharges`` is converted from text to numbers. Blank values are allowed only
       for customers with ``tenure == 0`` (not billed yet) and are set to 0.
    3. "No internet service" / "No phone service" are replaced with "No"; the same
       information is already held in ``InternetService`` / ``PhoneService``.
    4. The target ``Churn`` (if present) is mapped to 1 (Yes) / 0 (No).
    """

    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        frame = raw.copy()
        frame = frame.set_index(ID_COLUMN)
        frame["TotalCharges"] = self._clean_total_charges(frame)
        frame = frame.replace(dict.fromkeys(REDUNDANT_SERVICE_VALUES, "No"))
        if TARGET_COLUMN in frame.columns:
            frame[TARGET_COLUMN] = frame[TARGET_COLUMN].map({"Yes": 1, "No": 0}).astype("int64")
        return frame

    @staticmethod
    def _clean_total_charges(frame: pd.DataFrame) -> pd.Series:
        raw = frame["TotalCharges"]
        if pd.api.types.is_string_dtype(raw.dtype):
            raw = raw.where(raw.str.strip() != "")
        total = pd.to_numeric(raw, errors="raise").astype("float64")

        blank = total.isna()
        billed_customers = blank & (frame["tenure"] > 0)
        if billed_customers.any():
            ids = ", ".join(billed_customers[billed_customers].index[:5])
            raise DataQualityError(
                f"TotalCharges is blank for {billed_customers.sum()} customers with tenure > 0 "
                f"(e.g. {ids}); the value cannot be derived safely"
            )
        return total.fillna(0.0)
