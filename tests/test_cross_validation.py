import json

import pytest

from churn.data.split import split_features_target
from churn.evaluation.cross_validation import (
    SCORING,
    compare_models,
    cross_validate_model,
    results_table,
)
from churn.models import create_model


@pytest.fixture
def data(sample_frame):
    return split_features_target(sample_frame)


def test_result_contains_mean_and_std_for_every_metric(data):
    X, y = data
    result = cross_validate_model(
        create_model("logistic_regression"), X, y, folds=3, random_state=0
    )

    assert result.model == "logistic_regression"
    assert set(result.mean) == set(SCORING)
    assert set(result.std) == set(SCORING)


def test_baseline_scores_match_its_definition(data):
    X, y = data
    result = cross_validate_model(create_model("baseline"), X, y, folds=3, random_state=0)

    assert result.mean["roc_auc"] == 0.5
    assert result.mean["recall"] == 0.0
    assert result.mean["precision"] == 0.0


def test_brier_score_is_reported_as_positive_error(data):
    X, y = data
    result = cross_validate_model(create_model("baseline"), X, y, folds=3, random_state=0)
    rate = y.mean()

    # Brier score of always predicting the class proportion p is p * (1 - p).
    assert result.mean["brier"] == pytest.approx(rate * (1 - rate), abs=0.02)


def test_model_beats_baseline(data):
    X, y = data
    results = compare_models(
        [create_model("baseline"), create_model("logistic_regression")],
        X,
        y,
        folds=3,
        random_state=0,
    )
    baseline, logistic = results

    assert logistic.mean["roc_auc"] > baseline.mean["roc_auc"]
    assert logistic.mean["brier"] < baseline.mean["brier"]


def test_cross_validation_is_reproducible(data):
    X, y = data
    model = create_model("gradient_boosting", random_state=0)

    first = cross_validate_model(model, X, y, folds=3, random_state=1)
    second = cross_validate_model(model, X, y, folds=3, random_state=1)

    assert first == second


def test_cross_validation_does_not_fit_the_model_itself(data):
    X, y = data
    model = create_model("logistic_regression")

    cross_validate_model(model, X, y, folds=3, random_state=0)

    assert not model.is_fitted


def test_results_table_and_dict(data):
    X, y = data
    results = compare_models([create_model("baseline")], X, y, folds=3, random_state=0)

    table = results_table(results)
    assert list(table.index) == ["baseline"]
    assert table.loc["baseline", "roc_auc"] == "0.500 ± 0.000"
    json.dumps([result.to_dict() for result in results])
