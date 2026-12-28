"""Automated tests for the RUL API. Run from the project root: python -m pytest -v"""
import pytest
from fastapi.testclient import TestClient

from api.main import MAX_READINGS, app

SAMPLES = ["critical", "warning", "healthy"]


@pytest.fixture(scope="module")
def client():
    # "with" runs the startup code, so the model gets loaded
    with TestClient(app) as test_client:
        yield test_client


def get_sample(client, name):
    response = client.get(f"/samples/{name}")
    assert response.status_code == 200
    return response.json()


def readings_of(body):
    """Return the list of sensor readings inside a request body."""
    return next(value for value in body.values() if isinstance(value, list))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["window"] == 30
    assert data["n_sensors"] == 14


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert len(data["sensors"]) == 14
    assert data["thresholds"] == {"critical_rul": 15, "warning_rul": 40}


@pytest.mark.parametrize("name", SAMPLES)
def test_predict_samples(client, name):
    response = client.post("/predict", json=get_sample(client, name))
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == name
    assert 0 <= data["rul_low"] <= data["rul"] <= data["rul_high"] <= 125


def test_unknown_sample(client):
    assert client.get("/samples/unknown").status_code == 404


def test_empty_body_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_text_instead_of_number_is_rejected(client):
    body = get_sample(client, "critical")
    readings_of(body)[0]["s2"] = "abc"
    assert client.post("/predict", json=body).status_code == 422


def test_missing_sensor_is_rejected(client):
    body = get_sample(client, "critical")
    del readings_of(body)[0]["s2"]
    assert client.post("/predict", json=body).status_code == 422


def test_too_many_readings_is_rejected(client):
    body = get_sample(client, "critical")
    readings = readings_of(body)
    first = readings[0]
    readings[:] = [{**first, "cycle": i} for i in range(1, MAX_READINGS + 2)]
    assert client.post("/predict", json=body).status_code == 422