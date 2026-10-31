import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from churn.data.split import stratified_split
from churn.models import available_models, create_model

EXPECTED = {
    "baseline": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": HistGradientBoostingClassifier,
}


@pytest.fixture
def split(sample_frame):
    return stratified_split(sample_frame, test_size=0.25, random_state=0)


def test_all_models_are_registered_in_order():
    assert available_models() == tuple(EXPECTED)


@pytest.mark.parametrize(("name", "classifier_type"), EXPECTED.items())
def test_model_uses_expected_classifier(name, classifier_type):
    assert isinstance(create_model(name).build_classifier(), classifier_type)


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "gradient_boosting"])
def test_models_do_not_use_class_weighting(name):
    classifier = create_model(name).build_classifier()

    assert classifier.get_params().get("class_weight") is None


@pytest.mark.parametrize("name", list(EXPECTED))
def test_every_model_fits_and_predicts(name, split):
    model = create_model(name, random_state=0).fit(split.X_train, split.y_train)
    probabilities = model.predict_proba(split.X_test)

    assert probabilities.shape == (len(split.X_test),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_baseline_predicts_class_proportion(split):
    model = create_model("baseline").fit(split.X_train, split.y_train)

    assert np.allclose(model.predict_proba(split.X_test), split.y_train.mean())


@pytest.mark.parametrize("name", ["logistic_regression", "gradient_boosting"])
def test_models_learn_the_synthetic_pattern(name, split):
    model = create_model(name, random_state=0).fit(split.X_train, split.y_train)

    assert roc_auc_score(split.y_test, model.predict_proba(split.X_test)) > 0.65


@pytest.mark.parametrize("name", ["random_forest", "gradient_boosting"])
def test_randomised_models_are_reproducible(name, split):
    first = create_model(name, random_state=3).fit(split.X_train, split.y_train)
    second = create_model(name, random_state=3).fit(split.X_train, split.y_train)

    assert np.allclose(first.predict_proba(split.X_test), second.predict_proba(split.X_test))
