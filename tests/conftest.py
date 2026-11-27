import pytest

from app import create_app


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


class BrokenModel:
    """Stands in for a model that crashes at prediction time."""
    classes_ = ["A", "B", "C"]

    def predict_proba(self, X):
        raise RuntimeError("simulated model failure")


@pytest.fixture
def broken_client(app):
    app.extensions["predictor"].model = BrokenModel()
    return app.test_client()
