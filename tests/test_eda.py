import json

import pytest

from churn.data.cleaner import TelcoCleaner
from churn.visualization.eda import EDA_FIGURES, build_summary, generate_eda_report
from churn.visualization.plots import churn_rate_by, format_percent

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def cleaned(raw_frame):
    return TelcoCleaner().clean(raw_frame)


@pytest.mark.parametrize(("value", "expected"), [(0.2654, "26,5%"), (1.0, "100,0%"), (0, "0,0%")])
def test_format_percent_uses_polish_decimal_comma(value, expected):
    assert format_percent(value) == expected


def test_churn_rate_by_category_is_sorted_descending(cleaned):
    rates = churn_rate_by(cleaned, "Contract")

    assert rates.loc["Month-to-month"] == 1.0
    assert rates.loc["One year"] == 0.25
    assert list(rates) == sorted(rates, reverse=True)


def test_summary_contains_key_statistics(cleaned):
    summary = build_summary(cleaned)

    assert summary["rows"] == 5
    assert summary["churned"] == 2
    assert summary["churn_rate"] == 0.4
    assert summary["missing_values"] == 0
    assert summary["zero_total_charges"] == 1
    assert set(summary["numeric_summary"]) == {"tenure", "MonthlyCharges", "TotalCharges"}
    assert summary["churn_rate_by_category"]["Contract"]["Month-to-month"] == 1.0


def test_summary_is_json_serialisable(cleaned):
    json.dumps(build_summary(cleaned))


def test_report_creates_every_figure_and_the_summary(cleaned, tmp_path):
    created = generate_eda_report(cleaned, tmp_path / "figures", tmp_path)

    assert len(created) == len(EDA_FIGURES) + 1
    for name in EDA_FIGURES:
        figure = tmp_path / "figures" / name
        assert figure.read_bytes().startswith(PNG_SIGNATURE)
    assert (tmp_path / "eda_summary.json").is_file()
