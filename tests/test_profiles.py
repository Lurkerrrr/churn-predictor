import pytest

from churn.data.split import split_features_target
from churn.segmentation.clustering import CustomerSegmentation
from churn.segmentation.profiles import segment_profiles


@pytest.fixture
def data(sample_frame):
    return split_features_target(sample_frame)


@pytest.fixture
def segmentation(data):
    X, y = data
    return CustomerSegmentation(n_clusters=3).fit(X, y)


def test_profile_has_one_row_per_segment(segmentation, data):
    X, y = data

    table = segment_profiles(segmentation, X, y)

    assert list(table.index) == [1, 2, 3]
    assert table["customers"].sum() == len(X)
    assert table["share"].sum() == pytest.approx(1.0, abs=1e-3)
    assert list(table["name"]) == list(segmentation.names.values())


def test_profile_contains_medians_and_contract_share(segmentation, data):
    X, y = data

    table = segment_profiles(segmentation, X, y)

    assert {"median_tenure", "median_MonthlyCharges", "month_to_month_share"} <= set(table)
    assert table["month_to_month_share"].between(0, 1).all()


def test_churn_rate_is_ordered_on_fitting_data(segmentation, data):
    X, y = data

    rates = segment_profiles(segmentation, X, y)["churn_rate"]

    assert list(rates) == sorted(rates, reverse=True)


def test_profile_without_labels_has_no_churn_rate(segmentation, data):
    X, _ = data

    assert "churn_rate" not in segment_profiles(segmentation, X)


def test_segment_missing_from_data_has_zero_customers(segmentation, data):
    X, _ = data
    one_segment = X[segmentation.predict(X) == 1]

    table = segment_profiles(segmentation, one_segment)

    assert table.loc[1, "customers"] == len(one_segment)
    assert table.loc[2, "customers"] == 0
    assert table.loc[2, "share"] == 0
