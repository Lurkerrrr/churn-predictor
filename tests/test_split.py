import pytest

from churn.data.split import split_features_target, stratified_split
from churn.exceptions import DataQualityError


def test_features_and_target_are_separated(sample_frame):
    X, y = split_features_target(sample_frame)

    assert "Churn" not in X.columns
    assert y.name == "Churn"
    assert len(X) == len(y) == len(sample_frame)


def test_missing_target_raises(sample_frame):
    with pytest.raises(DataQualityError, match="Churn"):
        split_features_target(sample_frame.drop(columns=["Churn"]))


def test_split_sizes(sample_frame):
    split = stratified_split(sample_frame, test_size=0.2, random_state=42)

    assert len(split.X_train) == 160
    assert len(split.X_test) == 40
    assert len(split.y_train) == 160
    assert len(split.y_test) == 40


def test_split_keeps_churn_proportion(sample_frame):
    split = stratified_split(sample_frame, test_size=0.2, random_state=42)
    overall = sample_frame["Churn"].mean()

    assert split.y_train.mean() == pytest.approx(overall, abs=0.01)
    assert split.y_test.mean() == pytest.approx(overall, abs=0.03)


def test_training_and_test_rows_do_not_overlap(sample_frame):
    split = stratified_split(sample_frame, test_size=0.2, random_state=42)

    assert split.X_train.index.intersection(split.X_test.index).empty
    assert split.X_train.index.equals(split.y_train.index)


def test_split_is_reproducible(sample_frame):
    first = stratified_split(sample_frame, test_size=0.2, random_state=42)
    second = stratified_split(sample_frame, test_size=0.2, random_state=42)

    assert first.X_test.index.equals(second.X_test.index)


def test_split_attributes_cannot_be_rebound(sample_frame):
    split = stratified_split(sample_frame, test_size=0.2, random_state=42)

    with pytest.raises(AttributeError):
        split.X_train = split.X_test
