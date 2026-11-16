import numpy as np
import pytest

from churn.data.split import stratified_split
from churn.evaluation.metrics import (
    Evaluation,
    bootstrap_roc_auc_interval,
    check_acceptance,
    classification_metrics,
    confusion_counts,
    evaluate_model,
)
from churn.models import create_model

Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1])
PROBABILITIES = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])


def make_evaluation(**metrics):
    base = {"roc_auc": 0.5, "pr_auc": 0.3, "f1": 0.0, "recall": 0.0, "precision": 0.0}
    return Evaluation("model", 0.5, {**base, **metrics}, {}, (0.4, 0.6))


def test_metrics_at_threshold():
    metrics = classification_metrics(Y_TRUE, PROBABILITIES, threshold=0.5)

    # Predictions at 0.5: [0, 0, 0, 1, 0, 1, 1, 1] -> TP=3, FP=1, FN=1
    assert metrics["recall"] == 0.75
    assert metrics["precision"] == 0.75
    assert metrics["accuracy"] == 0.75
    assert metrics["roc_auc"] == 0.9375


def test_lower_threshold_raises_recall():
    low = classification_metrics(Y_TRUE, PROBABILITIES, threshold=0.35)
    high = classification_metrics(Y_TRUE, PROBABILITIES, threshold=0.5)

    assert low["recall"] == 1.0
    assert low["recall"] > high["recall"]
    assert low["roc_auc"] == high["roc_auc"]  # ranking metrics do not depend on threshold


def test_metrics_without_positive_predictions_do_not_fail():
    metrics = classification_metrics(Y_TRUE, np.full(8, 0.2), threshold=0.5)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0


def test_confusion_counts():
    predictions = np.array([0, 0, 0, 1, 0, 1, 1, 1])

    assert confusion_counts(Y_TRUE, predictions) == {
        "true_negative": 3,
        "false_positive": 1,
        "false_negative": 1,
        "true_positive": 3,
    }


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    probabilities = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    point = classification_metrics(y, probabilities, 0.5)["roc_auc"]

    low, high = bootstrap_roc_auc_interval(y, probabilities, resamples=300)

    assert low < point < high
    assert 0.0 <= low < high <= 1.0


def test_bootstrap_interval_is_reproducible():
    first = bootstrap_roc_auc_interval(Y_TRUE, PROBABILITIES, resamples=200, random_state=1)
    second = bootstrap_roc_auc_interval(Y_TRUE, PROBABILITIES, resamples=200, random_state=1)

    assert first == second


def test_evaluate_model_uses_model_threshold(sample_frame):
    split = stratified_split(sample_frame, test_size=0.25, random_state=0)
    model = create_model("logistic_regression", threshold=0.3).fit(split.X_train, split.y_train)

    evaluation = evaluate_model(model, split.X_test, split.y_test)

    assert evaluation.model == "logistic_regression"
    assert evaluation.threshold == 0.3
    assert sum(evaluation.confusion.values()) == len(split.X_test)
    expected = classification_metrics(split.y_test, model.predict_proba(split.X_test), 0.3)
    assert evaluation.metrics == expected
    assert evaluation.to_dict()["roc_auc_95ci"] == list(evaluation.roc_auc_interval)


def test_acceptance_passes_for_good_model():
    checks = check_acceptance(
        make_evaluation(roc_auc=0.84, recall=0.75, f1=0.62), make_evaluation()
    )

    assert [check.criterion for check in checks] == [
        "ROC-AUC",
        "Recall",
        "ROC-AUC above baseline",
        "F1 above baseline",
    ]
    assert all(check.passed for check in checks)


@pytest.mark.parametrize(
    ("metrics", "failed"),
    [
        ({"roc_auc": 0.79, "recall": 0.75, "f1": 0.6}, "ROC-AUC"),
        ({"roc_auc": 0.84, "recall": 0.69, "f1": 0.6}, "Recall"),
    ],
)
def test_acceptance_reports_failed_criterion(metrics, failed):
    checks = {
        check.criterion: check
        for check in check_acceptance(make_evaluation(**metrics), make_evaluation())
    }

    assert not checks[failed].passed
    assert checks[failed].to_dict()["passed"] is False
