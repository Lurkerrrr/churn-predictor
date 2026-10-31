"""Concrete churn models. Importing this module registers them in ``MODEL_REGISTRY``."""

from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from churn.models.base import BaseChurnModel, register_model

# No class weighting: on this data it does not improve ROC-AUC and worsens the calibration
# of predicted probabilities. Class imbalance is handled by tuning the decision threshold.


@register_model("baseline")
class BaselineModel(BaseChurnModel):
    """Reference model ignoring the features: predicts the class proportions."""

    def build_classifier(self) -> ClassifierMixin:
        return DummyClassifier(strategy="prior")


@register_model("logistic_regression")
class LogisticRegressionModel(BaseChurnModel):
    """Linear model; interpretable through its coefficients."""

    def build_classifier(self) -> ClassifierMixin:
        return LogisticRegression(max_iter=2000, random_state=self.random_state)


@register_model("random_forest")
class RandomForestModel(BaseChurnModel):
    """Ensemble of decision trees trained on bootstrap samples."""

    def build_classifier(self) -> ClassifierMixin:
        return RandomForestClassifier(n_estimators=300, random_state=self.random_state, n_jobs=-1)


@register_model("gradient_boosting")
class GradientBoostingModel(BaseChurnModel):
    """Gradient-boosted decision trees (histogram-based implementation)."""

    def build_classifier(self) -> ClassifierMixin:
        return HistGradientBoostingClassifier(random_state=self.random_state)
