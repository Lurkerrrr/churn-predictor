import pytest

from churn.data.schema import SchemaValidator
from churn.exceptions import SchemaValidationError


def test_valid_data_passes(raw_frame):
    SchemaValidator().validate(raw_frame)


def test_empty_frame_is_rejected(raw_frame):
    with pytest.raises(SchemaValidationError, match="no rows"):
        SchemaValidator().validate(raw_frame.iloc[0:0])


def test_missing_columns_are_all_reported(raw_frame):
    frame = raw_frame.drop(columns=["tenure", "Contract"])

    with pytest.raises(SchemaValidationError) as error:
        SchemaValidator().validate(frame)

    assert "missing column 'tenure'" in error.value.problems
    assert "missing column 'Contract'" in error.value.problems


def test_target_is_required_for_training_data(raw_frame):
    with pytest.raises(SchemaValidationError, match="missing column 'Churn'"):
        SchemaValidator().validate(raw_frame.drop(columns=["Churn"]))


def test_target_is_optional_for_prediction_data(raw_frame):
    SchemaValidator(require_target=False).validate(raw_frame.drop(columns=["Churn"]))


def test_unexpected_category_is_rejected(raw_frame):
    raw_frame.loc[0, "Contract"] = "Three year"

    with pytest.raises(SchemaValidationError, match="'Contract' has unexpected values"):
        SchemaValidator().validate(raw_frame)


def test_unexpected_target_value_is_rejected(raw_frame):
    raw_frame.loc[0, "Churn"] = "Maybe"

    with pytest.raises(SchemaValidationError, match="'Churn' has unexpected values"):
        SchemaValidator().validate(raw_frame)


def test_empty_category_is_rejected(raw_frame):
    raw_frame.loc[0, "gender"] = None

    with pytest.raises(SchemaValidationError, match="'gender' has 1 empty values"):
        SchemaValidator().validate(raw_frame)


def test_non_numeric_value_is_rejected(raw_frame):
    raw_frame["MonthlyCharges"] = raw_frame["MonthlyCharges"].astype(str)
    raw_frame.loc[0, "MonthlyCharges"] = "abc"

    with pytest.raises(SchemaValidationError, match="'MonthlyCharges' has 1 non-numeric"):
        SchemaValidator().validate(raw_frame)


def test_negative_value_is_rejected(raw_frame):
    raw_frame.loc[0, "tenure"] = -1

    with pytest.raises(SchemaValidationError, match="'tenure' has 1 values below 0"):
        SchemaValidator().validate(raw_frame)


def test_blank_total_charges_is_allowed(raw_frame):
    # Row 2 of the fixture already holds a blank TotalCharges.
    SchemaValidator().validate(raw_frame)


def test_blank_is_rejected_in_columns_that_do_not_allow_it(raw_frame):
    raw_frame.loc[0, "tenure"] = None

    with pytest.raises(SchemaValidationError, match="'tenure' has 1 empty values"):
        SchemaValidator().validate(raw_frame)


def test_duplicated_identifiers_are_rejected(raw_frame):
    raw_frame.loc[1, "customerID"] = raw_frame.loc[0, "customerID"]

    with pytest.raises(SchemaValidationError, match="1 duplicated identifiers"):
        SchemaValidator().validate(raw_frame)


def test_several_problems_are_reported_together(raw_frame):
    raw_frame.loc[0, "tenure"] = -5
    raw_frame.loc[0, "gender"] = "Unknown"

    with pytest.raises(SchemaValidationError) as error:
        SchemaValidator().validate(raw_frame.drop(columns=["Contract"]))

    assert len(error.value.problems) == 3
