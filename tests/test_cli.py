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
