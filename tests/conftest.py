import pytest

from app import create_app


class BrokenModel:
    """Stands in for a model that crashes at prediction time."""
    classes_ = ["A", "B", "C"]

    def predict_proba(self, X):
        raise RuntimeError("simulated model failure")


@pytest.fixture
def broken_model():
    return BrokenModel()


@pytest.fixture
def app(tmp_path):
    return create_app({"TESTING": True, "DATABASE": tmp_path / "test.sqlite3"})


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def app_without_model(tmp_path):
    """App whose model file is missing, simulating a failed deployment."""
    return create_app({
        "TESTING": True,
        "DATABASE": tmp_path / "test.sqlite3",
        "MODEL_PATH": tmp_path / "does-not-exist.joblib",
    })


@pytest.fixture
def broken_client(app, broken_model):
    app.extensions["predictor"].model = broken_model
    return app.test_client()
