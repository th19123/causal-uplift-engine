"""FastAPI service for real-time causal uplift scoring."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.train import MODEL_PATH, engineer_features

UPLIFT_THRESHOLD = 0.03
P0_HIGH_THRESHOLD = 0.10


class CustomerFeatures(BaseModel):
    """Input customer attributes for uplift scoring."""

    recency: int = Field(..., ge=0, description="Months since last purchase")
    history: float = Field(..., ge=0.0, description="Historical spend in dollars")
    mens: Literal[0, 1] = Field(..., description="Purchased mens merchandise (0 or 1)")
    womens: Literal[0, 1] = Field(..., description="Purchased womens merchandise (0 or 1)")
    zip_code: Literal["Urban", "Suburban", "Rural"] = Field(..., description="Customer area type")
    newbie: Literal[0, 1] = Field(..., description="New customer in past 12 months (0 or 1)")
    channel: Literal["Web", "Phone", "Multichannel"] = Field(..., description="Purchase channel")

    model_config = {
        "json_schema_extra": {
            "example": {
                "recency": 2,
                "history": 250.0,
                "mens": 1,
                "womens": 1,
                "zip_code": "Urban",
                "newbie": 0,
                "channel": "Web",
            }
        }
    }


class UpliftPrediction(BaseModel):
    """Counterfactual visit probabilities and targeting recommendation."""

    p0_control: float
    p1_treated: float
    uplift: float
    quadrant: str
    recommended_action: Literal["Target", "Skip"]


class BatchPredictRequest(BaseModel):
    """Batch of customers to score for uplift targeting."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    """Batch uplift predictions and summary counts."""

    total_count: int
    target_count: int
    predictions: list[UpliftPrediction]


def assign_quadrant(p0: float, p1: float) -> str:
    """Assign a customer to a behavioral quadrant using notebook thresholds."""
    tau = p1 - p0
    if tau > UPLIFT_THRESHOLD:
        return "Persuadables"
    if tau < -UPLIFT_THRESHOLD:
        return "Sleeping Dogs"
    if p0 >= P0_HIGH_THRESHOLD:
        return "Sure Things"
    return "Lost Causes"


def load_artifact(model_path: Path = MODEL_PATH) -> dict:
    """Load the serialized preprocessor and S-Learner model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python src/train.py` first."
        )
    return joblib.load(model_path)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the model artifact once at startup."""
    application.state.artifact = load_artifact() if MODEL_PATH.exists() else None
    yield


app = FastAPI(
    title="Causal Uplift & Targeting Engine",
    description="Email uplift scoring and targeting recommendations using an XGBoost S-Learner.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_artifact_or_503() -> dict:
    """Return loaded model artifact or raise HTTP 503."""
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run src/train.py.")
    return artifact


def _score_customers(artifact: dict, customers: list[CustomerFeatures]) -> list[UpliftPrediction]:
    """Run vectorized counterfactual uplift scoring for one or more customers."""
    raw_df = pd.DataFrame([c.model_dump() for c in customers])
    engineered_df = engineer_features(raw_df)[artifact["feature_cols"]]
    x_trans = artifact["preprocessor"].transform(engineered_df)
    n = len(customers)

    model = artifact["model"]
    p0_arr = model.predict_proba(np.column_stack([x_trans, np.zeros(n)]))[:, 1]
    p1_arr = model.predict_proba(np.column_stack([x_trans, np.ones(n)]))[:, 1]

    results = []
    for p0, p1 in zip(p0_arr, p1_arr):
        p0_f, p1_f = float(p0), float(p1)
        uplift = p1_f - p0_f
        quadrant = assign_quadrant(p0_f, p1_f)
        action: Literal["Target", "Skip"] = "Target" if quadrant == "Persuadables" else "Skip"
        results.append(
            UpliftPrediction(
                p0_control=round(p0_f, 4),
                p1_treated=round(p1_f, 4),
                uplift=round(uplift, 4),
                quadrant=quadrant,
                recommended_action=action,
            )
        )
    return results


@app.get("/health")
def health_check() -> dict:
    """Return service health and loaded model metrics."""
    artifact = _get_artifact_or_503()
    return {
        "status": "ok",
        "model_loaded": True,
        "metrics": artifact.get("metrics", {}),
    }


@app.post("/predict", response_model=UpliftPrediction)
def predict_uplift(customer: CustomerFeatures) -> UpliftPrediction:
    """Predict counterfactual visit probabilities, uplift, and targeting action."""
    artifact = _get_artifact_or_503()
    return _score_customers(artifact, [customer])[0]


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_uplift_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Score a batch of customers and return predictions with target summary counts."""
    artifact = _get_artifact_or_503()
    predictions = _score_customers(artifact, request.customers)
    target_count = sum(1 for p in predictions if p.recommended_action == "Target")
    return BatchPredictResponse(
        total_count=len(predictions),
        target_count=target_count,
        predictions=predictions,
    )
