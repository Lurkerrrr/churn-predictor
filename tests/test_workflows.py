import json
from dataclasses import replace

import pytest

from churn.config import Settings
from churn.exceptions import DataQualityError
from churn.workflows import (
    EVALUATION_FIGURES,
    SEGMENTATION_FIGURES,
    run_evaluation,
    run_segmentation,
    run_training,
)

# Small grids keep the tests fast; the real grids are tested in test_tuning.py.
SMALL_GRIDS = {
    "logistic_regression": {"C": [0.1, 1.0]},
    "gradient_boosting": {"max_leaf_nodes": [7]},
}
SETTINGS = Settings(cv_folds=3)


@pytest.fixture(scope="module")
def training(shared_sample_frame):
    """Trained once for the whole module; tests must not modify the model."""
    return run_training(shared_sample_frame, SETTINGS, models=tuple(SMALL_GRIDS), grids=SMALL_GRIDS)


@pytest.fixture(scope="module")
def evaluation(training, shared_sample_frame, tmp_path_factory):
    """Evaluated once for the whole module."""
    figures_dir = tmp_path_factory.mktemp("figures")
    return run_evaluation(training.model, shared_sample_frame, SETTINGS, figures_dir)


def test_training_tunes_every_requested_model(training):
    assert [result.model for result in training.tuning] == list(SMALL_GRIDS)


def test_trained_model_is_fitted_with_selected_params_and_threshold(training):
    model = training.model

    assert model.is_fitted
    assert model.name == training.selected.model
    assert model.params == training.selected.params
    assert 0 < model.threshold < 1


def test_training_records_split_settings(training):
    metadata = training.model.metadata

    assert metadata["training_rows"] == 160
    assert metadata["test_size"] == SETTINGS.test_size
    assert metadata["random_state"] == SETTINGS.random_state
    assert metadata["cv_folds"] == 3
    assert "trained_at" in metadata


def test_training_summary_is_json_serialisable(training):
    summary = training.summary()

    assert summary["selected_model"] == training.model.name
    assert summary["feature_check"]["feature"] == "TotalCharges"
    json.dumps(summary)


def test_evaluation_report(training, evaluation):
    data = evaluation.data
    assert data["test_rows"] == 40
    assert data["evaluation"]["threshold"] == training.model.threshold
    assert data["baseline"]["metrics"]["roc_auc"] == 0.5
    assert [check["criterion"] for check in data["acceptance"]][0] == "ROC-AUC"
    assert isinstance(data["all_criteria_passed"], bool)
    assert {row["feature"] for row in data["permutation_importance"]} >= {"Contract", "tenure"}
    json.dumps(data)


def test_evaluation_creates_figures(training, evaluation):
    created = {path.name for path in evaluation.figures}
    expected = set(EVALUATION_FIGURES.values())
    if training.model.name != "logistic_regression":
        expected.discard(EVALUATION_FIGURES["odds"])
    assert created == expected
    assert all(path.is_file() for path in evaluation.figures)


def test_odds_ratios_only_for_logistic_regression(sample_frame, tmp_path):
    grids = {"gradient_boosting": {"max_leaf_nodes": [7]}}
    training = run_training(sample_frame, SETTINGS, models=("gradient_boosting",), grids=grids)

    report = run_evaluation(training.model, sample_frame, SETTINGS, tmp_path)

    assert report.data["odds_ratios"] is None


def test_evaluation_refuses_a_different_split(training, sample_frame, tmp_path):
    other = replace(SETTINGS, random_state=7)

    with pytest.raises(DataQualityError, match="different data split"):
        run_evaluation(training.model, sample_frame, other, tmp_path)


def test_evaluation_refuses_different_data(training, sample_frame, tmp_path):
    with pytest.raises(DataQualityError, match="different data split"):
        run_evaluation(training.model, sample_frame.iloc[:150], SETTINGS, tmp_path)


@pytest.fixture(scope="module")
def segmentation_report(shared_sample_frame, tmp_path_factory):
    figures_dir = tmp_path_factory.mktemp("segmentation")
    return run_segmentation(shared_sample_frame, SETTINGS, figures_dir)


def test_segmentation_is_fitted_on_training_rows(segmentation_report):
    data = segmentation_report.data

    assert data["training_rows"] == 160
    assert sum(row["customers"] for row in data["profiles"]) == 160
    assert data["segments"] == segmentation_report.segmentation.n_clusters
    assert len(data["scores"]) == 7


def test_segmentation_profiles_include_test_check(segmentation_report):
    profile = segmentation_report.data["profiles"][0]

    assert profile["segment"] == 1
    assert {"name", "share", "churn_rate", "churn_rate_test"} <= set(profile)
    json.dumps(segmentation_report.data)


def test_segmentation_creates_figures(segmentation_report):
    created = {path.name for path in segmentation_report.figures}

    assert created == set(SEGMENTATION_FIGURES.values())
    assert all(path.is_file() for path in segmentation_report.figures)
