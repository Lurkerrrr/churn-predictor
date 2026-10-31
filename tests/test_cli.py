import json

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
