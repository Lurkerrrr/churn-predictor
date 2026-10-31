import numpy as np
import pytest

from churn.data.cleaner import TelcoCleaner
from churn.features.preprocessing import build_preprocessor, feature_columns


@pytest.fixture
def cleaned(raw_frame):
    return TelcoCleaner().clean(raw_frame)


def test_total_charges_and_target_are_not_features():
    categorical, numeric = feature_columns()

    assert numeric == ["tenure", "MonthlyCharges"]
    assert "TotalCharges" not in categorical + numeric
    assert "Churn" not in categorical + numeric


def test_excluded_features_can_be_changed():
    _, numeric = feature_columns(excluded=())

    assert numeric == ["tenure", "MonthlyCharges", "TotalCharges"]


def test_binary_features_are_encoded_as_one_column(sample_frame):
    preprocessor = build_preprocessor().fit(sample_frame)
    names = list(preprocessor.get_feature_names_out())

    assert len([name for name in names if name.startswith("gender_")]) == 1
    assert len([name for name in names if name.startswith("Contract_")]) == 3


def test_output_contains_only_feature_columns(cleaned):
    preprocessor = build_preprocessor().fit(cleaned)
    names = list(preprocessor.get_feature_names_out())

    assert "TotalCharges" not in names
    assert "Churn" not in names
    assert preprocessor.transform(cleaned).shape == (len(cleaned), len(names))


def test_scaling_is_learned_only_from_fitted_rows(sample_frame):
    fitted_part = sample_frame.iloc[:100]
    preprocessor = build_preprocessor().fit(fitted_part)
    scaler = preprocessor.named_transformers_["numeric"]

    assert scaler.mean_ == pytest.approx(fitted_part[["tenure", "MonthlyCharges"]].mean())
    assert scaler.mean_ != pytest.approx(sample_frame[["tenure", "MonthlyCharges"]].mean())


def test_scaled_training_features_have_zero_mean(sample_frame):
    preprocessor = build_preprocessor().fit(sample_frame)
    names = list(preprocessor.get_feature_names_out())
    transformed = preprocessor.transform(sample_frame)

    tenure = transformed[:, names.index("tenure")]
    assert np.mean(tenure) == pytest.approx(0, abs=1e-9)
    assert np.std(tenure) == pytest.approx(1)


def test_unknown_category_raises(cleaned):
    preprocessor = build_preprocessor().fit(cleaned)
    unknown = cleaned.copy()
    unknown["Contract"] = "Three year"

    with pytest.raises(ValueError, match="unknown categor"):
        preprocessor.transform(unknown)
