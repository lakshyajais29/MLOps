from fastapi.testclient import TestClient
# import testClient so we can send simulated http requests
from main import app
# import application object defined in main.py

client = TestClient(app)
# reusable test client for all test functions

def test_health_endpoint():
    # Verify that the health endpoint works
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_valid_iris_prediction():
    # Input data for Iris prediction
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    # Send a simulated POST request
    response = client.post("/predict", json=payload)

    # Verify that the request succeeds
    assert response.status_code == 200

    result = response.json()

    # Verify the response contains the expected keys
    assert "prediction" in result
    assert "class_name" in result

    # Verify the prediction is valid
    assert result["class_name"] in [
        "setosa",
        "versicolor",
        "virginica"
    ]

    assert result["prediction"] in [0, 1, 2]