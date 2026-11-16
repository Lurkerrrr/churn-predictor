import numpy as np
import pytest

from churn.data.split import stratified_split
from churn.evaluation.interpretation import odds_ratios, permutation_importances
from churn.features.preprocessing import feature_columns
from churn.models import create_model


@pytest.fixture
def split(sample_frame):
    return stratified_split(sample_frame, test_size=0.25, random_state=0)


@pytest.fixture
def logistic(split):
    return create_model("logistic_regression").fit(split.X_train, split.y_train)


def test_odds_ratios_cover_every_encoded_feature(logistic):
    table = odds_ratios(logistic)
    names = logistic.pipeline.named_steps["preprocessing"].get_feature_names_out()

    assert sorted(table["feature"]) == sorted(names)
    assert np.allclose(table["odds_ratio"], np.exp(table["coefficient"]), atol=1e-3)


def test_odds_ratios_are_sorted_by_effect_strength(logistic):
    strengths = odds_ratios(logistic)["coefficient"].abs()

    assert list(strengths) == sorted(strengths, reverse=True)


def test_month_to_month_contract_increases_churn_odds(logistic):
    # The synthetic data makes churn far more likely with month-to-month contracts.
    table = odds_ratios(logistic).set_index("feature")

    assert table.loc["Contract_Month-to-month", "odds_ratio"] > 1


def test_odds_ratios_require_logistic_regression(split):
    model = create_model("random_forest").fit(split.X_train, split.y_train)

    with pytest.raises(TypeError, match="logistic regression"):
        odds_ratios(model)


def test_permutation_importance_covers_input_features(logistic, split):
    table = permutation_importances(logistic, split.X_test, split.y_test, repeats=5)
    categorical, numeric = feature_columns()

    assert sorted(table["feature"]) == sorted(categorical + numeric)
    assert "TotalCharges" not in set(table["feature"])
    assert list(table["importance_mean"]) == sorted(table["importance_mean"], reverse=True)


def test_contract_is_among_most_important_features(logistic, split):
    table = permutation_importances(logistic, split.X_test, split.y_test, repeats=10)

    assert "Contract" in set(table["feature"].head(3))
