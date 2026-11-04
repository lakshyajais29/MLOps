# Import TestClient to send simulated HTTP requests
from fastapi.testclient import TestClient

# Import application factory
from main import create_app

import pytest


class FakeIrisModel:
    def predict(self, features):
        # Always return class 0 (Setosa)
        return [0]


def fake_model_loader():
    return FakeIrisModel()


def fake_version_loader():
    return "test-version"


@pytest.fixture
def client():
    app = create_app(
        model_loader=fake_model_loader,
        version_loader=fake_version_loader
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """
    Verify that the application is running
    and returns the correct health status.
    """

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"
    assert result["model_name"] == "iris-classifier"
    assert result["model_version"] == "test-version"


def test_valid_iris_prediction(client):
    """
    Verify that the API returns a valid Iris prediction.
    """

    payload = {
        "sepal_length": 3.4,
        "sepal_width": 1.4,
        "petal_length": 3.4,
        "petal_width": 0.4
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "class_name" in result

    assert result["prediction"] in [0, 1, 2]

    assert result["class_name"] in [
        "setosa",
        "versicolor",
        "virginica"
    ]

    # Fake model always predicts class 0
    assert result["prediction"] == 0
    assert result["class_name"] == "setosa"


def test_invalid_iris_prediction(client):
    """
    Verify that the API rejects requests with missing features.
    """

    payload = {
        "sepal_length": 3.4,
        "sepal_width": 1.4
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_feature_values(client):
    """
    Verify that the API rejects invalid feature values.
    """

    payload = {
        "sepal_length": -3.4,
        "sepal_width": 1.4,
        "petal_length": 3.4,
        "petal_width": 0.4
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422