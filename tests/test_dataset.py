import pytest

from churn.config import ProjectPaths
from churn.data.dataset import load_dataset
from churn.exceptions import DataLoadError, SchemaValidationError

REAL_DATA_PATH = ProjectPaths().raw_data


def test_load_dataset_returns_clean_data(raw_csv):
    frame = load_dataset(raw_csv)

    assert len(frame) == 5
    assert frame.index.name == "customerID"
    assert frame["TotalCharges"].dtype == "float64"
    assert set(frame["Churn"]) == {0, 1}


def test_load_dataset_without_target(raw_csv, raw_frame, tmp_path):
    path = tmp_path / "new_customers.csv"
    raw_frame.drop(columns=["Churn"]).to_csv(path, index=False)

    frame = load_dataset(path, require_target=False)

    assert "Churn" not in frame.columns


def test_load_dataset_propagates_load_errors(tmp_path):
    with pytest.raises(DataLoadError):
        load_dataset(tmp_path / "missing.csv")


def test_load_dataset_propagates_schema_errors(raw_frame, tmp_path):
    path = tmp_path / "broken.csv"
    raw_frame.drop(columns=["Contract"]).to_csv(path, index=False)

    with pytest.raises(SchemaValidationError):
        load_dataset(path)


@pytest.mark.skipif(not REAL_DATA_PATH.is_file(), reason="real dataset not downloaded")
def test_real_dataset_matches_known_properties():
    frame = load_dataset(REAL_DATA_PATH)

    assert frame.shape == (7043, 20)
    assert frame["Churn"].sum() == 1869
    assert (frame["TotalCharges"] == 0).sum() == 11
    assert (frame.loc[frame["tenure"] == 0, "TotalCharges"] == 0).all()
    assert frame.isna().sum().sum() == 0
