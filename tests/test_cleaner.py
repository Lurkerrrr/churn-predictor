import pandas as pd
import pytest

from churn.data.cleaner import TelcoCleaner
from churn.exceptions import DataQualityError


@pytest.fixture
def cleaned(raw_frame) -> pd.DataFrame:
    return TelcoCleaner().clean(raw_frame)


def test_customer_id_becomes_index(cleaned):
    assert cleaned.index.name == "customerID"
    assert "customerID" not in cleaned.columns
    assert cleaned.index[0] == "0001-AAAA"


def test_total_charges_is_numeric(cleaned):
    assert cleaned["TotalCharges"].dtype == "float64"
    assert cleaned.loc["0001-AAAA", "TotalCharges"] == 600.0


def test_blank_total_charges_of_new_customer_becomes_zero(cleaned):
    assert cleaned.loc["0002-BBBB", "TotalCharges"] == 0.0
    assert cleaned["TotalCharges"].notna().all()


def test_blank_total_charges_of_billed_customer_raises(raw_frame):
    raw_frame.loc[0, "TotalCharges"] = " "  # tenure of this row is 12

    with pytest.raises(DataQualityError, match="0001-AAAA"):
        TelcoCleaner().clean(raw_frame)


def test_redundant_service_values_are_replaced(cleaned):
    assert cleaned.loc["0003-CCCC", "OnlineSecurity"] == "No"
    assert cleaned.loc["0004-DDDD", "MultipleLines"] == "No"
    values = cleaned.select_dtypes(include=["object", "string"]).stack().unique()
    assert "No internet service" not in values
    assert "No phone service" not in values


def test_target_is_mapped_to_integers(cleaned):
    assert cleaned["Churn"].dtype == "int64"
    assert cleaned["Churn"].tolist() == [0, 0, 0, 1, 1]


def test_data_without_target_is_cleaned(raw_frame):
    cleaned = TelcoCleaner().clean(raw_frame.drop(columns=["Churn"]))

    assert "Churn" not in cleaned.columns
    assert cleaned.loc["0002-BBBB", "TotalCharges"] == 0.0


def test_input_frame_is_not_modified(raw_frame):
    original = raw_frame.copy()

    TelcoCleaner().clean(raw_frame)

    pd.testing.assert_frame_equal(raw_frame, original)


def test_numeric_total_charges_without_blanks_is_accepted(raw_frame):
    frame = raw_frame.drop(index=1)
    frame["TotalCharges"] = frame["TotalCharges"].astype(float)

    cleaned = TelcoCleaner().clean(frame)

    assert cleaned["TotalCharges"].dtype == "float64"
