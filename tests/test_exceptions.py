import pytest

from churn.exceptions import (
    ChurnError,
    DataLoadError,
    DataQualityError,
    ModelNotTrainedError,
    ModelPersistenceError,
    SchemaValidationError,
)


@pytest.mark.parametrize(
    "error_type",
    [
        DataLoadError,
        DataQualityError,
        ModelNotTrainedError,
        ModelPersistenceError,
        SchemaValidationError,
    ],
)
def test_all_package_errors_derive_from_churn_error(error_type):
    assert issubclass(error_type, ChurnError)


def test_schema_validation_error_keeps_and_reports_all_problems():
    error = SchemaValidationError(["missing column 'a'", "missing column 'b'"])

    assert error.problems == ("missing column 'a'", "missing column 'b'")
    assert "missing column 'a'" in str(error)
    assert "missing column 'b'" in str(error)
