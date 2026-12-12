"""Automated tests for causal uplift feature logic and FastAPI endpoints."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, assign_quadrant
from src.train import engineer_features


def test_engineer_features():
    """Verify engineered causal features and categorical cleanup."""
    raw = pd.DataFrame(
        [
            {
                "recency": 3,
                "history": 100.0,
                "mens": 1,
                "womens": 1,
                "zip_code": "Surburban",
                "newbie": 0,
                "channel": "web",
            }
        ]
    )
    out = engineer_features(raw)
    assert out.loc[0, "zip_code"] == "Suburban"
    assert out.loc[0, "channel"] == "Web"
    assert np.isclose(out.loc[0, "log_history"], np.log1p(100.0))
    assert np.isclose(out.loc[0, "spend_velocity"], 25.0)
    assert out.loc[0, "both_mens_womens"] == 1


def test_assign_quadrant():
    """Verify all four behavioral quadrant branches."""
    assert assign_quadrant(p0=0.10, p1=0.16) == "Persuadables"
    assert assign_quadrant(p0=0.10, p1=0.05) == "Sleeping Dogs"
    assert assign_quadrant(p0=0.12, p1=0.13) == "Sure Things"
    assert assign_quadrant(p0=0.05, p1=0.06) == "Lost Causes"


def test_health_endpoint():
    """Verify GET /health returns ok status and model metrics."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert "val_auuc" in body["metrics"]
    assert "test_auuc" in body["metrics"]


def test_predict_endpoint_valid():
    """Verify POST /predict returns valid counterfactual probabilities and action."""
    payload = {
        "recency": 2,
        "history": 250.0,
        "mens": 1,
        "womens": 1,
        "zip_code": "Urban",
        "newbie": 0,
        "channel": "Web",
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["p0_control"] <= 1.0
    assert 0.0 <= body["p1_treated"] <= 1.0
    assert abs(body["uplift"] - (body["p1_treated"] - body["p0_control"])) < 1e-3
    assert body["quadrant"] in {"Persuadables", "Sleeping Dogs", "Sure Things", "Lost Causes"}
    assert body["recommended_action"] in {"Target", "Skip"}


def test_predict_endpoint_invalid_input():
    """Verify invalid customer fields are rejected with HTTP 422."""
    with TestClient(app) as client:
        bad_recency = client.post(
            "/predict",
            json={
                "recency": -1,
                "history": 100.0,
                "mens": 1,
                "womens": 0,
                "zip_code": "Urban",
                "newbie": 0,
                "channel": "Web",
            },
        )
        bad_zip = client.post(
            "/predict",
            json={
                "recency": 2,
                "history": 100.0,
                "mens": 1,
                "womens": 0,
                "zip_code": "InvalidCity",
                "newbie": 0,
                "channel": "Web",
            },
        )
    assert bad_recency.status_code == 422
    assert bad_zip.status_code == 422


def test_engineer_features_zero_edge_cases():
    """Verify zero recency and zero spend do not cause division-by-zero errors."""
    raw = pd.DataFrame(
        [
            {
                "recency": 0,
                "history": 0.0,
                "mens": 0,
                "womens": 0,
                "zip_code": "Rural",
                "newbie": 1,
                "channel": "Phone",
            }
        ]
    )
    out = engineer_features(raw)
    assert out.loc[0, "log_history"] == 0.0
    assert out.loc[0, "spend_velocity"] == 0.0
    assert out.loc[0, "both_mens_womens"] == 0


def test_assign_quadrant_boundaries():
    """Verify exact boundary values fall into Sure Things or Lost Causes."""
    assert assign_quadrant(p0=0.10, p1=0.13) == "Sure Things"
    assert assign_quadrant(p0=0.09, p1=0.06) == "Lost Causes"


def test_missing_model_returns_503():
    """Verify /health and /predict return HTTP 503 when model artifact is unavailable."""
    with TestClient(app) as client:
        original_artifact = app.state.artifact
        try:
            app.state.artifact = None
            health_res = client.get("/health")
            pred_res = client.post(
                "/predict",
                json={
                    "recency": 2,
                    "history": 100.0,
                    "mens": 1,
                    "womens": 0,
                    "zip_code": "Urban",
                    "newbie": 0,
                    "channel": "Web",
                },
            )
        finally:
            app.state.artifact = original_artifact
    assert health_res.status_code == 503
    assert pred_res.status_code == 503


def test_predict_batch_endpoint_valid():
    """Verify POST /predict/batch scores multiple customers and returns summary counts."""
    payload = {
        "customers": [
            {
                "recency": 2,
                "history": 250.0,
                "mens": 1,
                "womens": 1,
                "zip_code": "Urban",
                "newbie": 0,
                "channel": "Web",
            },
            {
                "recency": 10,
                "history": 35.0,
                "mens": 0,
                "womens": 1,
                "zip_code": "Rural",
                "newbie": 1,
                "channel": "Phone",
            },
        ]
    }
    with TestClient(app) as client:
        response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total_count"] == 2
    assert 0 <= body["target_count"] <= 2
    assert len(body["predictions"]) == 2
    expected_targets = sum(1 for p in body["predictions"] if p["recommended_action"] == "Target")
    assert body["target_count"] == expected_targets


def test_predict_batch_endpoint_empty_list():
    """Verify empty batch requests are rejected with HTTP 422."""
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"customers": []})
    assert response.status_code == 422


def test_predict_batch_missing_model_returns_503():
    """Verify POST /predict/batch returns HTTP 503 when model artifact is unavailable."""
    payload = {
        "customers": [
            {
                "recency": 2,
                "history": 100.0,
                "mens": 1,
                "womens": 0,
                "zip_code": "Urban",
                "newbie": 0,
                "channel": "Web",
            }
        ]
    }
    with TestClient(app) as client:
        original_artifact = app.state.artifact
        try:
            app.state.artifact = None
            res = client.post("/predict/batch", json=payload)
        finally:
            app.state.artifact = original_artifact
    assert res.status_code == 503
