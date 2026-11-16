import pytest

from churn.data.split import split_features_target
from churn.evaluation.threshold import tune_threshold
from churn.models import create_model


@pytest.fixture
def data(sample_frame):
    return split_features_target(sample_frame)


def test_tune_threshold_returns_probability_between_0_and_1(data):
    X, y = data

    threshold = tune_threshold(create_model("logistic_regression"), X, y, folds=3, random_state=0)

    assert 0.0 < threshold < 1.0


def test_tune_threshold_does_not_fit_the_model(data):
    X, y = data
    model = create_model("logistic_regression")

    tune_threshold(model, X, y, folds=3, random_state=0)

    assert not model.is_fitted


def test_tune_threshold_is_reproducible(data):
    X, y = data
    model = create_model("logistic_regression")

    first = tune_threshold(model, X, y, folds=3, random_state=0)

    assert first == tune_threshold(model, X, y, folds=3, random_state=0)
