"""Data contract and schema validation tests for the raw dataset and feature pipeline."""

import pandas as pd
import pytest

from src.train import DATA_PATH, engineer_features

REQUIRED_COLUMNS = {
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
}


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Load the raw Hillstrom CSV once for schema and contract checks."""
    if not DATA_PATH.exists():
        pytest.skip(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def test_raw_data_schema_and_nulls(raw_df: pd.DataFrame):
    """Verify all required columns exist, dataset is non-empty, and zero nulls are present."""
    assert len(raw_df) > 0
    assert REQUIRED_COLUMNS.issubset(set(raw_df.columns))
    assert raw_df[list(REQUIRED_COLUMNS)].isnull().sum().sum() == 0


def test_raw_data_value_ranges_and_categories(raw_df: pd.DataFrame):
    """Verify numeric bounds, binary indicators, and expected categorical values."""
    assert (raw_df["recency"] >= 0).all()
    assert (raw_df["history"] >= 0).all()
    assert (raw_df["spend"] >= 0).all()

    for col in ["mens", "womens", "newbie", "visit", "conversion"]:
        assert set(raw_df[col].unique()).issubset({0, 1})

    assert set(raw_df["segment"].unique()) == {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
    assert set(raw_df["zip_code"].unique()) == {"Urban", "Surburban", "Rural"}
    assert set(raw_df["channel"].unique()) == {"Web", "Phone", "Multichannel"}


def test_treatment_control_arms_present(raw_df: pd.DataFrame):
    """Verify both treatment and control arms are well-represented."""
    treated_share = (raw_df["segment"] != "No E-Mail").mean()
    assert 0.20 <= treated_share <= 0.80


def test_engineered_features_contract(raw_df: pd.DataFrame):
    """Verify engineer_features maps all raw rows cleanly with zero NaNs."""
    engineered = engineer_features(raw_df)
    check_cols = ["zip_code", "channel", "log_history", "spend_velocity", "both_mens_womens"]
    assert engineered[check_cols].isnull().sum().sum() == 0
    assert set(engineered["zip_code"].unique()) == {"Urban", "Suburban", "Rural"}
    assert set(engineered["channel"].unique()) == {"Web", "Phone", "Multichannel"}
