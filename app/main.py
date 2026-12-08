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
    title="Incremental — Causal Uplift ML & Email Targeting API",
    description="Real-time counterfactual email uplift scoring powered by an XGBoost S-Learner.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict:
    """Return service health and loaded model metrics."""
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run src/train.py.")
    return {
        "status": "ok",
        "model_loaded": True,
        "metrics": artifact.get("metrics", {}),
    }


@app.post("/predict", response_model=UpliftPrediction)
def predict_uplift(customer: CustomerFeatures) -> UpliftPrediction:
    """Predict counterfactual visit probabilities, uplift, and targeting action."""
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run src/train.py.")

    raw_df = pd.DataFrame([customer.model_dump()])
    engineered_df = engineer_features(raw_df)[artifact["feature_cols"]]
    x_trans = artifact["preprocessor"].transform(engineered_df)

    model = artifact["model"]
    p0 = float(model.predict_proba(np.column_stack([x_trans, np.zeros(1)]))[:, 1][0])
    p1 = float(model.predict_proba(np.column_stack([x_trans, np.ones(1)]))[:, 1][0])
    uplift = p1 - p0
    quadrant = assign_quadrant(p0, p1)
    action = "Target" if quadrant == "Persuadables" else "Skip"

    return UpliftPrediction(
        p0_control=round(p0, 4),
        p1_treated=round(p1, 4),
        uplift=round(uplift, 4),
        quadrant=quadrant,
        recommended_action=action,
    )
