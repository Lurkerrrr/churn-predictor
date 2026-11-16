import numpy as np
import pandas as pd
import pytest

from churn.data.split import split_features_target
from churn.exceptions import ModelNotTrainedError, ModelPersistenceError
from churn.segmentation.clustering import (
    ClusterScore,
    CustomerSegmentation,
    choose_cluster_count,
    score_cluster_counts,
)


def blobs(centres, per_blob=60, seed=0):
    """Well-separated groups of customers around (tenure, MonthlyCharges) centres."""
    rng = np.random.default_rng(seed)
    rows = [rng.normal(centre, (2.0, 2.0), size=(per_blob, 2)) for centre in centres]
    data = np.vstack(rows)
    return pd.DataFrame({"tenure": data[:, 0], "MonthlyCharges": data[:, 1]})


FOUR_GROUPS = [(5, 25), (5, 90), (60, 25), (60, 90)]


def score(k, silhouette, min_share=0.2):
    return ClusterScore(k, silhouette, 100.0, 1.0, min_share)


def test_scores_are_computed_for_every_k():
    scores = score_cluster_counts(blobs(FOUR_GROUPS), counts=[2, 3, 4])

    assert [s.k for s in scores] == [2, 3, 4]
    assert all(-1 <= s.silhouette <= 1 for s in scores)
    assert scores[0].to_dict()["k"] == 2


def test_silhouette_finds_the_true_number_of_groups():
    scores = score_cluster_counts(blobs(FOUR_GROUPS), counts=range(2, 7))

    assert choose_cluster_count(scores) == 4


def test_tiny_segments_are_not_eligible():
    scores = [score(2, 0.4), score(3, 0.9, min_share=0.02)]

    assert choose_cluster_count(scores) == 2


def test_no_eligible_clustering_raises():
    with pytest.raises(ValueError, match="at least 10%"):
        choose_cluster_count([score(2, 0.5, min_share=0.01)])


def test_fit_chooses_k_and_keeps_scores():
    segmentation = CustomerSegmentation().fit(blobs(FOUR_GROUPS))

    assert segmentation.n_clusters == 4
    assert len(segmentation.scores) == 7


def test_given_number_of_segments_is_used(sample_frame):
    X, _ = split_features_target(sample_frame)
    segmentation = CustomerSegmentation(n_clusters=3).fit(X)

    assert set(segmentation.predict(X)) == {1, 2, 3}
    assert segmentation.scores == []


def test_segments_are_ordered_by_churn_rate():
    X = blobs(FOUR_GROUPS)
    # Churn only in the group with short tenure and high charges.
    y = pd.Series(((X["tenure"] < 30) & (X["MonthlyCharges"] > 60)).astype(int))

    segmentation = CustomerSegmentation(n_clusters=4).fit(X, y)
    segments = segmentation.predict(X)

    rates = y.groupby(segments).mean()
    assert list(rates.index) == [1, 2, 3, 4]
    assert rates.loc[1] == 1.0
    assert list(rates) == sorted(rates, reverse=True)


def test_segment_names_describe_centres():
    X = blobs(FOUR_GROUPS)
    y = pd.Series(((X["tenure"] < 30) & (X["MonthlyCharges"] > 60)).astype(int))

    segmentation = CustomerSegmentation(n_clusters=4).fit(X, y)

    assert segmentation.names[1] == "Nowi klienci, wysokie opłaty"
    assert set(segmentation.names.values()) == {
        "Nowi klienci, wysokie opłaty",
        "Nowi klienci, niskie opłaty",
        "Długoletni klienci, wysokie opłaty",
        "Długoletni klienci, niskie opłaty",
    }


def test_duplicate_names_are_numbered():
    # Two groups on each side of both medians -> two pairs of identical base names.
    X = blobs([(5, 20), (12, 30), (60, 95), (68, 105)])

    names = CustomerSegmentation(n_clusters=4).fit(X).names

    assert len(set(names.values())) == 4
    assert sum(name.endswith("(2)") for name in names.values()) == 2


def test_other_features_get_generic_names(sample_frame):
    X, _ = split_features_target(sample_frame)

    names = CustomerSegmentation(n_clusters=2, features=("tenure",)).fit(X).names

    assert names == {1: "Segment 1", 2: "Segment 2"}


def test_centroids_are_in_original_units():
    segmentation = CustomerSegmentation(n_clusters=4).fit(blobs(FOUR_GROUPS))
    centroids = segmentation.centroids

    assert list(centroids.index) == [1, 2, 3, 4]
    found = centroids.to_numpy()
    for centre in FOUR_GROUPS:
        distances = np.linalg.norm(found - np.array(centre), axis=1)
        assert distances.min() < 1.5


def test_segmentation_is_reproducible(sample_frame):
    X, y = split_features_target(sample_frame)

    first = CustomerSegmentation(n_clusters=3).fit(X, y).predict(X)
    second = CustomerSegmentation(n_clusters=3).fit(X, y).predict(X)

    assert np.array_equal(first, second)


def test_unfitted_segmentation_raises(sample_frame):
    with pytest.raises(ModelNotTrainedError):
        CustomerSegmentation().predict(sample_frame)
    with pytest.raises(ModelNotTrainedError):
        _ = CustomerSegmentation().names


def test_save_and_load_round_trip(sample_frame, tmp_path):
    X, y = split_features_target(sample_frame)
    segmentation = CustomerSegmentation(n_clusters=3).fit(X, y)

    loaded = CustomerSegmentation.load(segmentation.save(tmp_path / "seg" / "s.joblib"))

    assert np.array_equal(loaded.predict(X), segmentation.predict(X))
    assert loaded.names == segmentation.names


def test_loading_missing_file_raises(tmp_path):
    with pytest.raises(ModelPersistenceError, match="not found"):
        CustomerSegmentation.load(tmp_path / "missing.joblib")


def test_loading_other_object_raises(tmp_path):
    import joblib

    path = tmp_path / "other.joblib"
    joblib.dump([1, 2, 3], path)

    with pytest.raises(ModelPersistenceError, match="does not contain"):
        CustomerSegmentation.load(path)


def test_loading_corrupted_file_raises(tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"not a pickle")

    with pytest.raises(ModelPersistenceError, match="Cannot load"):
        CustomerSegmentation.load(path)


def test_saving_to_invalid_location_raises(sample_frame, tmp_path):
    X, _ = split_features_target(sample_frame)
    segmentation = CustomerSegmentation(n_clusters=2).fit(X)
    blocker = tmp_path / "file"
    blocker.write_text("x")

    with pytest.raises(ModelPersistenceError, match="Cannot save"):
        segmentation.save(blocker / "s.joblib")
