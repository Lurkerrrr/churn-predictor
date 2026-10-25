"""Shared test fixtures: a small, hand-built sample in the format of the Telco dataset."""

from pathlib import Path

import pandas as pd
import pytest

_BASE_ROW = {
    "customerID": "0000-BASE",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 50.0,
    "TotalCharges": "600.0",
    "Churn": "No",
}

_INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def make_row(**overrides) -> dict:
    return {**_BASE_ROW, **overrides}


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Raw data covering the special cases found in the real dataset."""
    rows = [
        make_row(customerID="0001-AAAA"),
        # New customer: not billed yet, TotalCharges stored as a blank string.
        make_row(customerID="0002-BBBB", tenure=0, TotalCharges=" "),
        # Customer without internet: add-on columns hold "No internet service".
        make_row(
            customerID="0003-CCCC",
            InternetService="No",
            MonthlyCharges=20.0,
            TotalCharges="240.0",
            **dict.fromkeys(_INTERNET_ADDONS, "No internet service"),
        ),
        # Customer without phone service.
        make_row(
            customerID="0004-DDDD",
            PhoneService="No",
            MultipleLines="No phone service",
            Churn="Yes",
        ),
        make_row(
            customerID="0005-EEEE",
            SeniorCitizen=1,
            tenure=2,
            InternetService="Fiber optic",
            Contract="Month-to-month",
            PaymentMethod="Electronic check",
            MonthlyCharges=95.5,
            TotalCharges="191.0",
            Churn="Yes",
        ),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def raw_csv(raw_frame: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "telco.csv"
    raw_frame.to_csv(path, index=False)
    return path
