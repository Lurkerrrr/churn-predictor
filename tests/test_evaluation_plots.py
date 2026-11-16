import numpy as np
import pandas as pd
import pytest

from churn.visualization import evaluation_plots as plots

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def curves():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    model = np.clip(y * 0.5 + rng.random(200) * 0.5, 0, 1)
    baseline = np.full(200, y.mean())
    return {"logistic_regression": (y, model), "baseline": (y, baseline)}


def is_png(path):
    return path.read_bytes().startswith(PNG_SIGNATURE)


def test_roc_curves(curves, tmp_path):
    assert is_png(plots.plot_roc_curves(curves, tmp_path / "roc.png"))


def test_precision_recall_curves(curves, tmp_path):
    assert is_png(plots.plot_precision_recall_curves(curves, tmp_path / "pr.png"))


def test_confusion_matrix(tmp_path):
    confusion = {
        "true_negative": 700,
        "false_positive": 335,
        "false_negative": 90,
        "true_positive": 284,
    }

    assert is_png(plots.plot_confusion_matrix(confusion, 0.32, tmp_path / "cm.png"))


def test_calibration(curves, tmp_path):
    y, probabilities = curves["logistic_regression"]

    assert is_png(plots.plot_calibration(y, probabilities, tmp_path / "calibration.png"))


def test_odds_ratios(tmp_path):
    table = pd.DataFrame(
        {
            "feature": ["a", "b", "c"],
            "coefficient": [1.0, -0.5, 0.2],
            "odds_ratio": np.exp([1.0, -0.5, 0.2]),
        }
    )

    assert is_png(plots.plot_odds_ratios(table, tmp_path / "odds.png"))


def test_permutation_importance(tmp_path):
    table = pd.DataFrame(
        {
            "feature": ["Contract", "tenure"],
            "importance_mean": [0.05, 0.02],
            "importance_std": [0.01, 0.005],
        }
    )

    assert is_png(plots.plot_permutation_importance(table, tmp_path / "importance.png"))


def test_unknown_model_name_is_used_as_label():
    assert plots._label("custom_model") == "custom_model"
    assert plots._label("baseline") == "Model bazowy"
