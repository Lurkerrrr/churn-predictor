import pytest

from churn.data.split import split_features_target
from churn.evaluation.tuning import (
    COMPLEXITY_ORDER,
    PARAM_GRIDS,
    TuningResult,
    feature_inclusion_effect,
    select_model,
    tune_model,
)
from churn.models import available_models, create_model


@pytest.fixture
def data(sample_frame):
    return split_features_target(sample_frame)


def result(model, mean, std=0.01):
    return TuningResult(model=model, params={}, cv_mean=mean, cv_std=std)


def test_every_trainable_model_has_a_grid():
    assert set(PARAM_GRIDS) == set(available_models()) - {"baseline"}


def test_complexity_order_covers_every_model():
    assert set(COMPLEXITY_ORDER) == set(available_models())


def test_tune_model_returns_best_params_from_grid(data):
    X, y = data
    tuned = tune_model(
        "logistic_regression", X, y, folds=3, random_state=0, grid={"C": [0.01, 1.0]}
    )

    assert tuned.model == "logistic_regression"
    assert tuned.params["C"] in (0.01, 1.0)
    assert 0.5 < tuned.cv_mean <= 1.0
    assert tuned.cv_std >= 0


def test_tune_model_is_reproducible(data):
    X, y = data
    grid = {"max_leaf_nodes": [7, 15]}

    first = tune_model("gradient_boosting", X, y, folds=3, random_state=0, grid=grid)
    second = tune_model("gradient_boosting", X, y, folds=3, random_state=0, grid=grid)

    assert first == second


def test_select_model_prefers_simpler_model_within_one_std():
    chosen = select_model(
        [
            result("random_forest", 0.848, std=0.010),
            result("logistic_regression", 0.845),
            result("gradient_boosting", 0.847),
        ]
    )

    assert chosen.model == "logistic_regression"


def test_select_model_keeps_clearly_better_complex_model():
    chosen = select_model(
        [result("random_forest", 0.90, std=0.01), result("logistic_regression", 0.85)]
    )

    assert chosen.model == "random_forest"


def test_select_model_handles_unknown_model_as_most_complex():
    chosen = select_model([result("custom", 0.850), result("random_forest", 0.849)])

    assert chosen.model == "random_forest"


def test_select_model_requires_results():
    with pytest.raises(ValueError, match="No tuning results"):
        select_model([])


def test_tuning_result_to_dict():
    tuned = TuningResult("logistic_regression", {"C": 1.0}, 0.8, 0.01)

    assert tuned.to_dict() == {
        "model": "logistic_regression",
        "params": {"C": 1.0},
        "cv_mean": 0.8,
        "cv_std": 0.01,
    }


def test_feature_inclusion_effect_reports_both_variants(data):
    X, y = data

    effect = feature_inclusion_effect(
        create_model("logistic_regression"), X, y, "TotalCharges", folds=3, random_state=0
    )

    assert set(effect) == {"without_mean", "without_std", "with_mean", "with_std", "difference"}
    assert effect["difference"] == pytest.approx(effect["with_mean"] - effect["without_mean"])
