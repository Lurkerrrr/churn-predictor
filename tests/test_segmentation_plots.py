import pytest

from churn.data.split import split_features_target
from churn.segmentation.clustering import CustomerSegmentation
from churn.segmentation.profiles import segment_profiles
from churn.visualization import segmentation_plots as plots

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def fitted(sample_frame):
    X, y = split_features_target(sample_frame)
    return CustomerSegmentation().fit(X, y), X, y


def is_png(path):
    return path.read_bytes().startswith(PNG_SIGNATURE)


def test_segment_colors_follow_fixed_order():
    assert plots.segment_color(1) == "#2a78d6"
    assert plots.segment_color(2) == "#eb6834"
    assert plots.segment_color(len(plots.SEGMENT_COLORS) + 1) == plots.segment_color(1)


def test_cluster_selection_chart(fitted, tmp_path):
    segmentation, _, _ = fitted

    path = plots.plot_cluster_selection(
        segmentation.scores, segmentation.n_clusters, tmp_path / "k.png"
    )

    assert is_png(path)


def test_segments_chart(fitted, tmp_path):
    segmentation, X, _ = fitted

    path = plots.plot_segments(
        X, segmentation.predict(X), segmentation.names, segmentation.centroids, tmp_path / "s.png"
    )

    assert is_png(path)


def test_segment_churn_rate_chart(fitted, tmp_path):
    segmentation, X, y = fitted
    profiles = segment_profiles(segmentation, X, y)

    path = plots.plot_segment_churn_rates(profiles, float(y.mean()), tmp_path / "rates.png")

    assert is_png(path)
