import pytest
from fastapi.testclient import TestClient

from api.main import app

VALID_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_valid_response(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in ("Yes", "No")
    assert body["risk_band"] in ("low", "medium", "high")
    assert 0.0 <= body["raw_score"] <= 1.0
    assert isinstance(body["retention"]["contact"], bool)
    assert body["retention"]["contact"] == (body["retention"]["expected_value"] > 0)


def test_predict_rejects_invalid_categorical_value(client):
    bad_payload = {**VALID_PAYLOAD, "Contract": "Lifetime"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_negative_tenure(client):
    bad_payload = {**VALID_PAYLOAD, "tenure": -5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_metrics_returns_training_report(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "final_xgboost" in response.json()["model"]
