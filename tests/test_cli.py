import json

import pandas as pd
import pytest

from churn.cli import main


def test_eda_command_generates_report(raw_csv, tmp_path, capsys):
    exit_code = main(["eda", "--data", str(raw_csv), "--output", str(tmp_path / "reports")])

    assert exit_code == 0
    assert (tmp_path / "reports" / "eda_summary.json").is_file()
    assert any((tmp_path / "reports" / "figures").glob("*.png"))
    assert "Loaded 5 customers" in capsys.readouterr().out


def test_expected_error_returns_exit_code_1_without_traceback(tmp_path, capsys):
    exit_code = main(["eda", "--data", str(tmp_path / "missing.csv")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err.startswith("Error: Data file not found")
    assert "Traceback" not in captured.err


def test_schema_error_lists_problems(raw_frame, tmp_path, capsys):
    path = tmp_path / "broken.csv"
    raw_frame.drop(columns=["Contract"]).to_csv(path, index=False)

    exit_code = main(["eda", "--data", str(path), "--output", str(tmp_path)])

    assert exit_code == 1
    assert "missing column 'Contract'" in capsys.readouterr().err


def test_command_is_required():
    with pytest.raises(SystemExit) as error:
        main([])

    assert error.value.code == 2


def test_compare_command_cross_validates_on_training_rows_only(synthetic_csv, tmp_path, capsys):
    exit_code = main(
        [
            "compare",
            "--data",
            str(synthetic_csv),
            "--output",
            str(tmp_path),
            "--models",
            "baseline",
            "logistic_regression",
        ]
    )

    assert exit_code == 0
    report = json.loads((tmp_path / "cv_comparison.json").read_text(encoding="utf-8"))
    assert report["training_rows"] == 160  # 80% of 200 rows; the test set is left out
    assert [result["model"] for result in report["results"]] == ["baseline", "logistic_regression"]
    output = capsys.readouterr().out
    assert "the test set is not used" in output
    assert "logistic_regression" in output


def test_compare_rejects_unknown_model(synthetic_csv):
    with pytest.raises(SystemExit) as error:
        main(["compare", "--data", str(synthetic_csv), "--models", "neural_network"])

    assert error.value.code == 2


def test_train_then_evaluate(synthetic_csv, tmp_path, capsys):
    model_path = tmp_path / "models" / "model.joblib"
    common = ["--data", str(synthetic_csv), "--model", str(model_path), "--output", str(tmp_path)]

    assert main(["train", *common, "--models", "logistic_regression"]) == 0
    train_output = capsys.readouterr().out
    assert "Selected: logistic_regression" in train_output
    assert model_path.is_file()
    summary = json.loads((tmp_path / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_model"] == "logistic_regression"

    assert main(["evaluate", *common]) == 0
    evaluate_output = capsys.readouterr().out
    assert "Test set: 40 customers" in evaluate_output
    assert "Acceptance criteria:" in evaluate_output
    report = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert report["model"] == "logistic_regression"
    assert (tmp_path / "figures" / "08_roc_curves.png").is_file()


def test_evaluate_without_model_suggests_training(synthetic_csv, tmp_path, capsys):
    exit_code = main(
        ["evaluate", "--data", str(synthetic_csv), "--model", str(tmp_path / "x.joblib")]
    )

    error = capsys.readouterr().err
    assert exit_code == 1
    assert "Model file not found" in error
    assert "python -m churn train" in error


def test_train_rejects_baseline():
    with pytest.raises(SystemExit) as error:
        main(["train", "--models", "baseline"])

    assert error.value.code == 2


def test_segment_command(synthetic_csv, tmp_path, capsys):
    path = tmp_path / "models" / "segmentation.joblib"

    exit_code = main(
        [
            "segment",
            "--data",
            str(synthetic_csv),
            "--segmentation",
            str(path),
            "--output",
            str(tmp_path),
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "<- chosen" in output
    assert path.is_file()
    report = json.loads((tmp_path / "segmentation.json").read_text(encoding="utf-8"))
    assert report["profiles"][0]["segment"] == 1
    assert (tmp_path / "figures" / "15_segments.png").is_file()


@pytest.fixture
def trained_files(synthetic_csv, tmp_path):
    """Model and segmentation trained on the synthetic data."""
    model = tmp_path / "model.joblib"
    segmentation = tmp_path / "segmentation.joblib"
    common = ["--data", str(synthetic_csv), "--output", str(tmp_path)]
    assert main(["train", *common, "--model", str(model), "--models", "logistic_regression"]) == 0
    assert main(["segment", *common, "--segmentation", str(segmentation)]) == 0
    return model, segmentation


def test_predict_scores_customers_without_churn_column(
    trained_files, synthetic_csv, tmp_path, capsys
):
    model, segmentation = trained_files
    customers = tmp_path / "new_customers.csv"
    pd.read_csv(synthetic_csv).drop(columns=["Churn"]).head(30).to_csv(customers, index=False)
    output = tmp_path / "out" / "predictions.csv"
    capsys.readouterr()

    exit_code = main(
        [
            "predict",
            "--input",
            str(customers),
            "--output",
            str(output),
            "--model",
            str(model),
            "--segmentation",
            str(segmentation),
        ]
    )

    assert exit_code == 0
    assert "Scored 30 customers" in capsys.readouterr().out
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM: Excel shows Polish letters
    result = pd.read_csv(output)
    assert list(result.columns) == [
        "customerID",
        "churn_probability",
        "risk",
        "segment",
        "segment_name",
    ]
    assert len(result) == 30
    assert list(result["churn_probability"]) == sorted(result["churn_probability"], reverse=True)


def test_predict_without_segmentation_adds_no_segments(
    trained_files, synthetic_csv, tmp_path, capsys
):
    model, _ = trained_files
    output = tmp_path / "predictions.csv"

    exit_code = main(
        [
            "predict",
            "--input",
            str(synthetic_csv),
            "--output",
            str(output),
            "--model",
            str(model),
            "--segmentation",
            str(tmp_path / "missing.joblib"),
        ]
    )

    assert exit_code == 0
    assert "segments are not added" in capsys.readouterr().out
    assert list(pd.read_csv(output).columns) == ["customerID", "churn_probability", "risk"]


def test_predict_without_model_suggests_training(synthetic_csv, tmp_path, capsys):
    exit_code = main(
        ["predict", "--input", str(synthetic_csv), "--model", str(tmp_path / "none.joblib")]
    )

    assert exit_code == 1
    assert "python -m churn train" in capsys.readouterr().err


def test_predict_rejects_invalid_input(trained_files, raw_frame, tmp_path, capsys):
    model, _ = trained_files
    broken = tmp_path / "broken.csv"
    raw_frame.drop(columns=["tenure"]).to_csv(broken, index=False)

    exit_code = main(["predict", "--input", str(broken), "--model", str(model)])

    assert exit_code == 1
    assert "missing column 'tenure'" in capsys.readouterr().err


def test_predict_requires_input():
    with pytest.raises(SystemExit) as error:
        main(["predict"])

    assert error.value.code == 2
