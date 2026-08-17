"""
Unit tests for the /locations and /predict endpoints.

These hit the real local MySQL database (rental_prediction_db) through the
same SQLAlchemy setup used by the app (backend/app/database.py), which reads
its credentials from the project's .env file — nothing is hardcoded here.

Run with: pytest
"""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)

VALID_PROPERTY_TYPE = "Condominium"
VALID_FURNISHED = "Partially Furnished"


@pytest.fixture(scope="module")
def real_location():
    """Fetch one real location name from the running API instead of hardcoding it."""
    response = client.get("/locations")
    locations = response.json()["locations"]
    assert locations, "Expected at least one location in the database to run these tests"
    return locations[0]


@pytest.fixture
def valid_payload(real_location):
    """A baseline valid /predict request body, reused and tweaked per test."""
    return {
        "location": real_location,
        "property_type": VALID_PROPERTY_TYPE,
        "rooms": 3,
        "bathroom": 2,
        "parking": 1,
        "size_sqft": 950,
        "furnished": VALID_FURNISHED,
        "completion_year": 2018,
    }


# --- GET /locations ---------------------------------------------------------

def test_get_locations_returns_200_and_non_empty_list():
    response = client.get("/locations")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["locations"], list)
    assert len(body["locations"]) > 0


# --- POST /predict: valid inputs -------------------------------------------

def test_predict_with_valid_real_location_returns_200_with_positive_rent(valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_rent"], (int, float))
    assert body["predicted_rent"] > 0


def test_predict_with_extreme_edge_case_values_still_returns_200(valid_payload):
    """Model should not crash on unusual but structurally valid inputs."""
    edge_case_payload = {**valid_payload, "rooms": 0, "size_sqft": 1}
    response = client.post("/predict", json=edge_case_payload)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_rent"], (int, float))


# --- POST /predict: invalid inputs -----------------------------------------

def test_predict_with_unrecognized_location_returns_404(valid_payload):
    bad_payload = {**valid_payload, "location": "Nonexistent Place"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 404


def test_predict_with_invalid_property_type_returns_422(valid_payload):
    bad_payload = {**valid_payload, "property_type": "Castle"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_with_invalid_furnished_value_returns_422(valid_payload):
    bad_payload = {**valid_payload, "furnished": "Extremely Furnished"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_with_missing_required_field_returns_422(valid_payload):
    incomplete_payload = {**valid_payload}
    del incomplete_payload["location"]
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422
