"""Training and evaluation workflows run by the command-line interface.

Training uses the training set only (cross-validation for every decision). Evaluation
recreates the same split and uses the test set once, for the final, unbiased result.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from churn import __version__
from churn.config import Settings
from churn.data.split import DataSplit, stratified_split
from churn.evaluation.interpretation import odds_ratios, permutation_importances
from churn.evaluation.metrics import check_acceptance, evaluate_model
from churn.evaluation.threshold import tune_threshold
from churn.evaluation.tuning import (
    PARAM_GRIDS,
    TuningResult,
    feature_inclusion_effect,
    select_model,
    tune_model,
)
from churn.exceptions import DataQualityError
from churn.models import create_model
from churn.models.base import BaseChurnModel
from churn.segmentation.clustering import MIN_SEGMENT_SHARE, CustomerSegmentation
from churn.segmentation.profiles import segment_profiles
from churn.visualization import evaluation_plots, segmentation_plots
from churn.visualization.plots import apply_style

TUNABLE_MODELS: tuple[str, ...] = tuple(PARAM_GRIDS)
CHECKED_FEATURE = "TotalCharges"


@dataclass(frozen=True)
class TrainingResult:
    """The trained model and the evidence behind every decision taken while training it."""

    model: BaseChurnModel
    tuning: tuple[TuningResult, ...]
    selected: TuningResult
    feature_check: dict[str, float]

    def summary(self) -> dict[str, Any]:
        return {
            "selected_model": self.selected.model,
            "params": dict(self.model.params),
            "threshold": self.model.threshold,
            "selection_rule": "one standard error (simplest model within 1 std of the best)",
            "tuning": [result.to_dict() for result in self.tuning],
            "feature_check": {"feature": CHECKED_FEATURE, **self.feature_check},
            "metadata": dict(self.model.metadata),
        }


def _split(frame: pd.DataFrame, settings: Settings) -> DataSplit:
    return stratified_split(frame, test_size=settings.test_size, random_state=settings.random_state)


def run_training(
    frame: pd.DataFrame,
    settings: Settings,
    *,
    models: Sequence[str] = TUNABLE_MODELS,
    grids: Mapping[str, Mapping[str, Sequence[Any]]] = PARAM_GRIDS,
) -> TrainingResult:
    """Tune the given models, choose one, tune its threshold and fit it on the training set."""
    split = _split(frame, settings)
    X, y = split.X_train, split.y_train
    cv = {"folds": settings.cv_folds, "random_state": settings.random_state}

    tuning = tuple(tune_model(name, X, y, grid=grids[name], **cv) for name in models)
    selected = select_model(tuning)
    model = create_model(selected.model, random_state=settings.random_state, params=selected.params)
    model.threshold = tune_threshold(model, X, y, **cv)
    feature_check = feature_inclusion_effect(model, X, y, CHECKED_FEATURE, **cv)
    model.fit(X, y)
    model.metadata.update(
        {
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "training_rows": len(X),
            "test_size": settings.test_size,
            "random_state": settings.random_state,
            "cv_folds": settings.cv_folds,
        }
    )
    return TrainingResult(model, tuning, selected, feature_check)


def _check_same_split(model: BaseChurnModel, settings: Settings, split: DataSplit) -> None:
    """Make sure the test set is the one the model was never trained on."""
    expected = {
        "test_size": settings.test_size,
        "random_state": settings.random_state,
        "training_rows": len(split.X_train),
    }
    recorded = {key: model.metadata.get(key) for key in expected}
    if recorded != expected:
        raise DataQualityError(
            "The model was trained on a different data split "
            f"(model: {recorded}, now: {expected}); evaluating it would mix training "
            "and test data. Train the model again on this data."
        )


@dataclass(frozen=True)
class EvaluationReport:
    """Final evaluation results and the figures created for them."""

    data: dict[str, Any]
    figures: tuple[Path, ...]


EVALUATION_FIGURES = {
    "roc": "08_roc_curves.png",
    "pr": "09_precision_recall_curves.png",
    "confusion": "10_confusion_matrix.png",
    "calibration": "11_calibration.png",
    "importance": "12_permutation_importance.png",
    "odds": "13_odds_ratios.png",
}


def run_evaluation(
    model: BaseChurnModel, frame: pd.DataFrame, settings: Settings, figures_dir: Path
) -> EvaluationReport:
    """Evaluate a trained model and the baseline on the test set, once."""
    split = _split(frame, settings)
    _check_same_split(model, settings, split)
    X_test, y_test = split.X_test, split.y_test

    baseline = create_model("baseline", random_state=settings.random_state)
    baseline.fit(split.X_train, split.y_train)
    model_evaluation = evaluate_model(model, X_test, y_test, random_state=settings.random_state)
    baseline_evaluation = evaluate_model(
        baseline, X_test, y_test, random_state=settings.random_state
    )
    checks = check_acceptance(model_evaluation, baseline_evaluation)
    importance = permutation_importances(model, X_test, y_test, random_state=settings.random_state)
    try:
        odds = odds_ratios(model)
    except TypeError:
        odds = None

    apply_style()
    figures_dir = Path(figures_dir)
    curves = {
        model.name: (y_test, model.predict_proba(X_test)),
        "baseline": (y_test, baseline.predict_proba(X_test)),
    }
    names = EVALUATION_FIGURES
    figures = [
        evaluation_plots.plot_roc_curves(curves, figures_dir / names["roc"]),
        evaluation_plots.plot_precision_recall_curves(curves, figures_dir / names["pr"]),
        evaluation_plots.plot_confusion_matrix(
            model_evaluation.confusion, model.threshold, figures_dir / names["confusion"]
        ),
        evaluation_plots.plot_calibration(
            y_test, curves[model.name][1], figures_dir / names["calibration"]
        ),
        evaluation_plots.plot_permutation_importance(importance, figures_dir / names["importance"]),
    ]
    if odds is not None:
        figures.append(evaluation_plots.plot_odds_ratios(odds, figures_dir / names["odds"]))

    data = {
        "model": model.name,
        "params": dict(model.params),
        "threshold": model.threshold,
        "test_rows": len(X_test),
        "evaluation": model_evaluation.to_dict(),
        "baseline": baseline_evaluation.to_dict(),
        "acceptance": [check.to_dict() for check in checks],
        "all_criteria_passed": all(check.passed for check in checks),
        "permutation_importance": importance.to_dict(orient="records"),
        "odds_ratios": None if odds is None else odds.to_dict(orient="records"),
    }
    return EvaluationReport(data, tuple(figures))


SEGMENTATION_FIGURES = {
    "selection": "14_segment_count_selection.png",
    "segments": "15_segments.png",
    "churn": "16_segment_churn_rates.png",
}


@dataclass(frozen=True)
class SegmentationReport:
    """The fitted segmentation, its description and the figures created for it."""

    segmentation: CustomerSegmentation
    data: dict[str, Any]
    figures: tuple[Path, ...]


def run_segmentation(
    frame: pd.DataFrame, settings: Settings, figures_dir: Path
) -> SegmentationReport:
    """Segment the training customers and describe the segments.

    The segmentation is fitted on the training set, like the classifier. The churn rate
    of each segment on the test set is reported only as a check that the segments
    describe unseen customers in the same way.
    """
    split = _split(frame, settings)
    segmentation = CustomerSegmentation(random_state=settings.random_state)
    segmentation.fit(split.X_train, split.y_train)
    train = segment_profiles(segmentation, split.X_train, split.y_train)
    test = segment_profiles(segmentation, split.X_test, split.y_test)
    profiles = train.assign(churn_rate_test=test["churn_rate"])

    apply_style()
    figures_dir = Path(figures_dir)
    names = SEGMENTATION_FIGURES
    figures = (
        segmentation_plots.plot_cluster_selection(
            segmentation.scores, segmentation.n_clusters, figures_dir / names["selection"]
        ),
        segmentation_plots.plot_segments(
            split.X_train,
            segmentation.predict(split.X_train),
            segmentation.names,
            segmentation.centroids,
            figures_dir / names["segments"],
        ),
        segmentation_plots.plot_segment_churn_rates(
            train, float(split.y_train.mean()), figures_dir / names["churn"]
        ),
    )
    data = {
        "features": list(segmentation.features),
        "segments": segmentation.n_clusters,
        "selection_rule": (
            "highest silhouette among k with every segment at least "
            f"{MIN_SEGMENT_SHARE:.0%} of customers"
        ),
        "scores": [score.to_dict() for score in segmentation.scores],
        "profiles": profiles.reset_index().to_dict(orient="records"),
        "training_rows": len(split.X_train),
    }
    return SegmentationReport(segmentation, data, figures)
