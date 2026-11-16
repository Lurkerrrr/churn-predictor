"""Shared test fixtures: samples in the format of the Telco dataset.

- ``raw_frame``: 5 hand-built rows covering the special cases of the real data.
- ``sample_frame``: 200 reproducible synthetic rows, already cleaned, for model tests.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.data.cleaner import TelcoCleaner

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


def _random_addon(rng: np.random.Generator, internet: str) -> str:
    return "No internet service" if internet == "No" else str(rng.choice(["Yes", "No"]))


def make_synthetic_raw(n_rows: int = 200, seed: int = 0) -> pd.DataFrame:
    """Random raw rows with a learnable pattern: churn is more likely for month-to-month
    contracts and short tenure, as in the real data."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        internet = str(rng.choice(["DSL", "Fiber optic", "No"]))
        phone = str(rng.choice(["Yes", "No"], p=[0.85, 0.15]))
        contract = str(rng.choice(["Month-to-month", "One year", "Two year"]))
        tenure = int(rng.integers(0, 73))
        monthly = round(float(rng.uniform(18.0, 119.0)), 2)
        churn_probability = (0.6 if contract == "Month-to-month" else 0.1) + (
            0.25 if tenure < 12 else 0.0
        )

        rows.append(
            make_row(
                customerID=f"{i:04d}-SYNT",
                gender=str(rng.choice(["Male", "Female"])),
                SeniorCitizen=int(rng.integers(0, 2)),
                Partner=str(rng.choice(["Yes", "No"])),
                Dependents=str(rng.choice(["Yes", "No"])),
                tenure=tenure,
                PhoneService=phone,
                MultipleLines="No phone service"
                if phone == "No"
                else str(rng.choice(["Yes", "No"])),
                InternetService=internet,
                **{column: _random_addon(rng, internet) for column in _INTERNET_ADDONS},
                Contract=contract,
                PaperlessBilling=str(rng.choice(["Yes", "No"])),
                PaymentMethod=str(
                    rng.choice(
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ]
                    )
                ),
                MonthlyCharges=monthly,
                TotalCharges=" " if tenure == 0 else str(round(tenure * monthly, 2)),
                Churn="Yes" if rng.random() < churn_probability else "No",
            )
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def shared_sample_frame() -> pd.DataFrame:
    """200 cleaned synthetic customers, built once. Read-only: use ``sample_frame`` to modify."""
    return TelcoCleaner().clean(make_synthetic_raw())


@pytest.fixture
def sample_frame(shared_sample_frame: pd.DataFrame) -> pd.DataFrame:
    """200 cleaned synthetic customers (same every run); a fresh copy for each test."""
    return shared_sample_frame.copy()


@pytest.fixture
def synthetic_csv(tmp_path: Path) -> Path:
    """The 200 synthetic customers as a raw CSV file."""
    path = tmp_path / "synthetic.csv"
    make_synthetic_raw().to_csv(path, index=False)
    return path
