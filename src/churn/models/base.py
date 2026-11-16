"""Common interface of all churn models, model registry and model persistence."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.pipeline import Pipeline

from churn.exceptions import ModelNotTrainedError, ModelPersistenceError
from churn.features.preprocessing import build_preprocessor


class BaseChurnModel(ABC):
    """A churn classifier: preprocessing and a classifier combined in one pipeline.

    Subclasses only define which classifier to use (``build_classifier``). Fitting,
    prediction and persistence are shared, so every model is used the same way.

    Args:
        random_state: seed for classifiers with randomness, for reproducible results.
        params: hyperparameters overriding the classifier's defaults, e.g. ``{"C": 0.1}``.
        threshold: decision threshold used by ``predict`` when none is given.
    """

    name: ClassVar[str] = "base"

    def __init__(
        self,
        random_state: int = 42,
        params: dict[str, Any] | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.random_state = random_state
        self.params: dict[str, Any] = dict(params or {})
        self.threshold = threshold
        self.metadata: dict[str, Any] = {}
        self._pipeline: Pipeline | None = None

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = _validate_threshold(value)

    @abstractmethod
    def build_classifier(self) -> ClassifierMixin:
        """Return a new, unfitted scikit-learn classifier with default settings."""

    def build_pipeline(self) -> Pipeline:
        """Return a new, unfitted pipeline: preprocessing followed by the classifier,
        with the model's hyperparameters applied."""
        classifier = self.build_classifier()
        if self.params:
            classifier.set_params(**self.params)
        return Pipeline([("preprocessing", build_preprocessor()), ("classifier", classifier)])

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

    @property
    def pipeline(self) -> Pipeline:
        """The fitted pipeline.

        Raises:
            ModelNotTrainedError: the model has not been fitted.
        """
        if self._pipeline is None:
            raise ModelNotTrainedError(f"Model '{self.name}' has not been trained")
        return self._pipeline

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        """Fit preprocessing and classifier on training data."""
        pipeline = self.build_pipeline()
        pipeline.fit(X, y)
        self._pipeline = pipeline
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the probability of churn for every row."""
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Return 1 (churn) where the probability of churn reaches the threshold, else 0.

        Uses the model's own ``threshold`` unless another one is given.
        """
        threshold = self.threshold if threshold is None else _validate_threshold(threshold)
        return (self.predict_proba(X) >= threshold).astype("int64")

    def save(self, path: Path) -> Path:
        """Save the fitted model to a binary file.

        Raises:
            ModelNotTrainedError: the model has not been fitted.
            ModelPersistenceError: the file cannot be written.
        """
        if not self.is_fitted:
            raise ModelNotTrainedError(f"Model '{self.name}' has not been trained")
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self, path)
        except OSError as exc:
            raise ModelPersistenceError(f"Cannot save model to {path}: {exc}") from exc
        return path

    @staticmethod
    def load(path: Path) -> "BaseChurnModel":
        """Load a fitted model saved with ``save``.

        Model files are pickles: load only files created by this program.

        Raises:
            ModelPersistenceError: the file does not exist, cannot be read or does not
                contain a fitted churn model.
        """
        path = Path(path)
        if not path.is_file():
            raise ModelPersistenceError(f"Model file not found: {path}")
        try:
            model = joblib.load(path)
        except Exception as exc:  # joblib/pickle raise many unrelated exception types
            raise ModelPersistenceError(f"Cannot load model from {path}: {exc}") from exc
        if not isinstance(model, BaseChurnModel) or not model.is_fitted:
            raise ModelPersistenceError(f"File does not contain a trained churn model: {path}")
        return model

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted else "not fitted"
        return (
            f"{type(self).__name__}(name={self.name!r}, params={self.params!r}, "
            f"threshold={self.threshold:.3f}, {state})"
        )


def _validate_threshold(value: float) -> float:
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"Threshold must be between 0 and 1, got {value}")
    return value


MODEL_REGISTRY: dict[str, type[BaseChurnModel]] = {}


def register_model(name: str) -> Callable[[type[BaseChurnModel]], type[BaseChurnModel]]:
    """Class decorator adding a model class to the registry under ``name``."""

    def decorator(cls: type[BaseChurnModel]) -> type[BaseChurnModel]:
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model name '{name}' is already registered")
        cls.name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def available_models() -> tuple[str, ...]:
    """Names of all registered models, in registration order."""
    return tuple(MODEL_REGISTRY)


def create_model(name: str, **kwargs: Any) -> BaseChurnModel:
    """Create an unfitted model by its registered name."""
    try:
        model_class = MODEL_REGISTRY[name]
    except KeyError:
        known = ", ".join(available_models())
        raise ValueError(f"Unknown model '{name}'. Available models: {known}") from None
    return model_class(**kwargs)
