import numpy as np
import pytest

from churn.data.split import stratified_split
from churn.models import create_model
from churn.prediction import RISK_HIGH, RISK_LOW, score_customers
from churn.segmentation.clustering import CustomerSegmentation


@pytest.fixture
def split(sample_frame):
    return stratified_split(sample_frame, test_size=0.25, random_state=0)


@pytest.fixture
def model(split):
    return create_model("logistic_regression", threshold=0.4).fit(split.X_train, split.y_train)


def test_scores_every_customer_with_id(model, split):
    result = score_customers(model, split.X_test)

    assert len(result) == len(split.X_test)
    assert set(result.index) == set(split.X_test.index)
    assert result.index.name == "customerID"
    assert list(result.columns) == ["churn_probability", "risk"]


def test_results_are_sorted_by_probability(model, split):
    probabilities = score_customers(model, split.X_test)["churn_probability"]

    assert list(probabilities) == sorted(probabilities, reverse=True)


def test_risk_follows_model_threshold(model, split):
    result = score_customers(model, split.X_test)

    high = result["churn_probability"] >= model.threshold
    assert (result.loc[high, "risk"] == RISK_HIGH).all()
    assert (result.loc[~high, "risk"] == RISK_LOW).all()


def test_probabilities_match_the_model(model, split):
    result = score_customers(model, split.X_test)
    expected = model.predict_proba(split.X_test.loc[result.index])

    assert np.allclose(result["churn_probability"], expected, atol=1e-4)


def test_segments_are_added_when_segmentation_is_given(model, split):
    segmentation = CustomerSegmentation(n_clusters=3).fit(split.X_train, split.y_train)

    result = score_customers(model, split.X_test, segmentation)

    assert set(result["segment"]) <= {1, 2, 3}
    names = segmentation.names
    assert all(
        names[s] == n for s, n in zip(result["segment"], result["segment_name"], strict=True)
    )


def test_target_column_in_input_is_ignored(model, split):
    with_target = split.X_test.assign(Churn=split.y_test)

    first = score_customers(model, split.X_test)
    second = score_customers(model, with_target)

    assert first["churn_probability"].equals(second["churn_probability"])
