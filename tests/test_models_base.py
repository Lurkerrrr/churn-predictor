import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from churn.data.split import split_features_target
from churn.exceptions import ModelNotTrainedError, ModelPersistenceError
from churn.models.base import MODEL_REGISTRY, BaseChurnModel, create_model, register_model


class SimpleModel(BaseChurnModel):
    """Minimal concrete model used to test the shared behaviour."""

    name = "simple"

    def build_classifier(self):
        return LogisticRegression(max_iter=1000)


@pytest.fixture
def data(sample_frame):
    return split_features_target(sample_frame)


@pytest.fixture
def fitted(data):
    X, y = data
    return SimpleModel().fit(X, y)


@pytest.fixture
def clean_registry():
    """Remove models registered by a test, leaving the real registry unchanged."""
    before = dict(MODEL_REGISTRY)
    yield
    MODEL_REGISTRY.clear()
    MODEL_REGISTRY.update(before)


def test_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseChurnModel()


def test_new_model_is_not_fitted():
    model = SimpleModel()

    assert not model.is_fitted
    assert "not fitted" in repr(model)


def test_prediction_before_fitting_raises(data):
    X, _ = data

    with pytest.raises(ModelNotTrainedError, match="simple"):
        SimpleModel().predict_proba(X)


def test_fit_returns_the_model(data):
    X, y = data
    model = SimpleModel()

    assert model.fit(X, y) is model
    assert model.is_fitted


def test_predict_proba_returns_churn_probabilities(fitted, data):
    X, _ = data
    probabilities = fitted.predict_proba(X)

    assert probabilities.shape == (len(X),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_predict_applies_threshold(fitted, data):
    X, _ = data
    probabilities = fitted.predict_proba(X)

    assert np.array_equal(fitted.predict(X, threshold=0.3), (probabilities >= 0.3).astype(int))
    assert fitted.predict(X, threshold=0.3).sum() >= fitted.predict(X, threshold=0.7).sum()


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.5])
def test_invalid_threshold_raises(fitted, data, threshold):
    X, _ = data

    with pytest.raises(ValueError, match="between 0 and 1"):
        fitted.predict(X, threshold=threshold)


def test_build_pipeline_returns_new_unfitted_pipeline(fitted):
    first = fitted.build_pipeline()

    assert first is not fitted.build_pipeline()
    assert first is not fitted.pipeline


def test_save_and_load_round_trip(fitted, data, tmp_path):
    X, _ = data
    path = fitted.save(tmp_path / "models" / "simple.joblib")

    loaded = BaseChurnModel.load(path)

    assert isinstance(loaded, SimpleModel)
    assert np.allclose(loaded.predict_proba(X), fitted.predict_proba(X))


def test_saving_unfitted_model_raises(tmp_path):
    with pytest.raises(ModelNotTrainedError):
        SimpleModel().save(tmp_path / "model.joblib")


def test_saving_to_invalid_location_raises(fitted, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")

    with pytest.raises(ModelPersistenceError, match="Cannot save"):
        fitted.save(blocker / "model.joblib")


def test_loading_missing_file_raises(tmp_path):
    with pytest.raises(ModelPersistenceError, match="not found"):
        BaseChurnModel.load(tmp_path / "missing.joblib")


def test_loading_corrupted_file_raises(tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"definitely not a model")

    with pytest.raises(ModelPersistenceError, match="Cannot load"):
        BaseChurnModel.load(path)


def test_loading_other_object_raises(tmp_path):
    import joblib

    path = tmp_path / "other.joblib"
    joblib.dump({"not": "a model"}, path)

    with pytest.raises(ModelPersistenceError, match="does not contain"):
        BaseChurnModel.load(path)


def test_register_model_adds_class_under_name(clean_registry):
    @register_model("test_model")
    class TestModel(SimpleModel):
        pass

    assert MODEL_REGISTRY["test_model"] is TestModel
    assert TestModel.name == "test_model"
    assert isinstance(create_model("test_model"), TestModel)


def test_register_duplicate_name_raises(clean_registry):
    register_model("duplicate")(type("First", (SimpleModel,), {}))

    with pytest.raises(ValueError, match="already registered"):
        register_model("duplicate")(type("Second", (SimpleModel,), {}))


def test_create_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        create_model("nope")


def test_create_model_passes_arguments(clean_registry):
    register_model("seeded")(type("Seeded", (SimpleModel,), {}))

    assert create_model("seeded", random_state=7).random_state == 7


def test_params_override_classifier_defaults():
    pipeline = SimpleModel(params={"C": 0.05}).build_pipeline()

    assert pipeline.named_steps["classifier"].C == 0.05


def test_params_are_copied():
    params = {"C": 0.05}
    model = SimpleModel(params=params)
    params["C"] = 99

    assert model.params == {"C": 0.05}


def test_invalid_param_name_raises():
    with pytest.raises(ValueError, match="Invalid parameter"):
        SimpleModel(params={"no_such_parameter": 1}).build_pipeline()


def test_default_threshold_is_one_half():
    assert SimpleModel().threshold == 0.5


def test_predict_uses_the_model_threshold(fitted, data):
    X, _ = data
    probabilities = fitted.predict_proba(X)

    fitted.threshold = 0.3

    assert np.array_equal(fitted.predict(X), (probabilities >= 0.3).astype(int))


@pytest.mark.parametrize("threshold", [0.0, 1.0, 2.0])
def test_invalid_model_threshold_raises(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        SimpleModel(threshold=threshold)


def test_threshold_params_and_metadata_survive_saving(data, tmp_path):
    X, y = data
    model = SimpleModel(params={"C": 0.5}, threshold=0.35).fit(X, y)
    model.metadata["note"] = "kept"

    loaded = BaseChurnModel.load(model.save(tmp_path / "model.joblib"))

    assert loaded.threshold == 0.35
    assert loaded.params == {"C": 0.5}
    assert loaded.metadata == {"note": "kept"}


def test_repr_shows_params_and_threshold():
    text = repr(SimpleModel(params={"C": 2}, threshold=0.4))

    assert "params={'C': 2}" in text
    assert "threshold=0.400" in text
