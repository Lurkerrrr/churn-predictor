"""Customer segmentation with k-means (unsupervised learning).

Customers are grouped by tenure and monthly charge only; the churn label is never used
to form the groups. It is only used afterwards to order the segments from the highest
to the lowest churn rate, so that segment 1 is always the most at-risk group.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from churn.exceptions import ModelNotTrainedError, ModelPersistenceError

SEGMENT_FEATURES: tuple[str, ...] = ("tenure", "MonthlyCharges")
CLUSTER_COUNTS: tuple[int, ...] = tuple(range(2, 9))
MIN_SEGMENT_SHARE = 0.10
N_INIT = 10


@dataclass(frozen=True)
class ClusterScore:
    """Quality of a clustering into ``k`` segments.

    Silhouette (higher is better, -1..1), Calinski-Harabasz (higher is better) and
    Davies-Bouldin (lower is better); ``min_share`` is the share of the smallest segment.
    """

    k: int
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    min_share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "silhouette": self.silhouette,
            "calinski_harabasz": self.calinski_harabasz,
            "davies_bouldin": self.davies_bouldin,
            "min_share": self.min_share,
        }


def _pipeline(k: int, random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, n_init=N_INIT, random_state=random_state)),
        ]
    )


def score_cluster_counts(
    X: pd.DataFrame,
    counts: Iterable[int] = CLUSTER_COUNTS,
    *,
    features: Sequence[str] = SEGMENT_FEATURES,
    random_state: int = 42,
) -> list[ClusterScore]:
    """Cluster the data for every ``k`` in ``counts`` and score each clustering."""
    data = X[list(features)]
    scaled = StandardScaler().fit_transform(data)
    scores = []
    for k in counts:
        labels = _pipeline(k, random_state).fit_predict(data)
        scores.append(
            ClusterScore(
                k=k,
                silhouette=round(float(silhouette_score(scaled, labels)), 4),
                calinski_harabasz=round(float(calinski_harabasz_score(scaled, labels)), 1),
                davies_bouldin=round(float(davies_bouldin_score(scaled, labels)), 4),
                min_share=round(float(np.bincount(labels).min() / len(labels)), 4),
            )
        )
    return scores


def choose_cluster_count(
    scores: Iterable[ClusterScore], min_share: float = MIN_SEGMENT_SHARE
) -> int:
    """The ``k`` with the highest silhouette among clusterings without tiny segments."""
    eligible = [score for score in scores if score.min_share >= min_share]
    if not eligible:
        raise ValueError(f"No clustering has all segments of at least {min_share:.0%}")
    return max(eligible, key=lambda score: score.silhouette).k


class CustomerSegmentation:
    """K-means segmentation of customers with stable, ordered and named segments.

    Args:
        n_clusters: number of segments; ``None`` chooses it with ``choose_cluster_count``.
        random_state: seed of k-means, for reproducible segments.
        features: numeric columns used for clustering (standardised before k-means).
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        random_state: int = 42,
        features: Sequence[str] = SEGMENT_FEATURES,
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.features = tuple(features)
        self.scores: list[ClusterScore] = []
        self._pipeline: Pipeline | None = None
        self._order: dict[int, int] = {}
        self._names: list[str] = []
        self._centroids: pd.DataFrame | None = None

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

    def _require_fitted(self) -> Pipeline:
        if self._pipeline is None:
            raise ModelNotTrainedError("Segmentation has not been fitted")
        return self._pipeline

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Fit k-means; with churn labels ``y``, order segments by churn rate (highest first)."""
        data = X[list(self.features)]
        if self.n_clusters is None:
            self.scores = score_cluster_counts(
                X, features=self.features, random_state=self.random_state
            )
            self.n_clusters = choose_cluster_count(self.scores)
        pipeline = _pipeline(self.n_clusters, self.random_state).fit(data)
        raw = pipeline.predict(data)

        if y is not None:
            rates = pd.Series(np.asarray(y), index=raw).groupby(level=0).mean()
            ranking = rates.sort_values(ascending=False, kind="stable").index
        else:
            ranking = pd.Series(raw).value_counts().index  # largest segment first
        self._order = {int(cluster): position + 1 for position, cluster in enumerate(ranking)}

        centers = pipeline.named_steps["scaler"].inverse_transform(
            pipeline.named_steps["kmeans"].cluster_centers_
        )
        centroids = pd.DataFrame(centers, columns=list(self.features))
        centroids.index = [self._order[cluster] for cluster in range(self.n_clusters)]
        self._centroids = centroids.sort_index()
        self._names = _segment_names(self._centroids, data.median())
        self._pipeline = pipeline
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Segment number (1 = highest churn rate in training) for every customer."""
        raw = self._require_fitted().predict(X[list(self.features)])
        return np.array([self._order[int(cluster)] for cluster in raw], dtype="int64")

    @property
    def names(self) -> dict[int, str]:
        """Descriptive name of every segment number."""
        self._require_fitted()
        return {number: name for number, name in enumerate(self._names, start=1)}

    @property
    def centroids(self) -> pd.DataFrame:
        """Segment centres in original units, one row per segment number."""
        self._require_fitted()
        return self._centroids.copy()

    def save(self, path: Path) -> Path:
        """Save the fitted segmentation to a binary file."""
        self._require_fitted()
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self, path)
        except OSError as exc:
            raise ModelPersistenceError(f"Cannot save segmentation to {path}: {exc}") from exc
        return path

    @staticmethod
    def load(path: Path) -> "CustomerSegmentation":
        """Load a segmentation saved with ``save`` (only files created by this program)."""
        path = Path(path)
        if not path.is_file():
            raise ModelPersistenceError(f"Segmentation file not found: {path}")
        try:
            segmentation = joblib.load(path)
        except Exception as exc:  # joblib/pickle raise many unrelated exception types
            raise ModelPersistenceError(f"Cannot load segmentation from {path}: {exc}") from exc
        if not isinstance(segmentation, CustomerSegmentation) or not segmentation.is_fitted:
            raise ModelPersistenceError(f"File does not contain a fitted segmentation: {path}")
        return segmentation


def _segment_names(centroids: pd.DataFrame, medians: pd.Series) -> list[str]:
    """Names from the position of each centre against the medians of the training data."""
    if tuple(centroids.columns) != SEGMENT_FEATURES:
        return [f"Segment {number}" for number in centroids.index]
    names: list[str] = []
    for _, centre in centroids.iterrows():
        tenure = "Nowi klienci" if centre["tenure"] < medians["tenure"] else "Długoletni klienci"
        charges = (
            "wysokie opłaty"
            if centre["MonthlyCharges"] >= medians["MonthlyCharges"]
            else "niskie opłaty"
        )
        name = f"{tenure}, {charges}"
        duplicates = sum(existing.startswith(name) for existing in names)
        names.append(name if duplicates == 0 else f"{name} ({duplicates + 1})")
    return names
