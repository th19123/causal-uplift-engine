"""Train and export the production S-Learner causal uplift pipeline."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_PATH = Path("data/minethatdata.csv")
MODEL_PATH = Path("models/uplift_pipeline.joblib")

NUMERICAL_COLS = ["recency", "history", "log_history", "spend_velocity"]
CATEGORICAL_COLS = ["zip_code", "channel"]
BINARY_COLS = ["mens", "womens", "both_mens_womens", "newbie"]
FEATURE_COLS = [
    "recency",
    "history",
    "log_history",
    "spend_velocity",
    "mens",
    "womens",
    "both_mens_womens",
    "zip_code",
    "newbie",
    "channel",
]

BEST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.03,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw columns and add engineered causal features."""
    zip_map = {"urban": "Urban", "surburban": "Suburban", "suburban": "Suburban", "rural": "Rural"}
    chan_map = {"web": "Web", "phone": "Phone", "multichannel": "Multichannel"}

    out = df.copy()
    out.columns = out.columns.str.strip().str.lower().str.replace(" ", "_")
    out["zip_code"] = out["zip_code"].astype(str).str.strip().str.lower().map(zip_map)
    out["channel"] = out["channel"].astype(str).str.strip().str.lower().map(chan_map)
    out["log_history"] = np.log1p(out["history"])
    out["spend_velocity"] = out["history"] / (out["recency"] + 1)
    out["both_mens_womens"] = (out["mens"] * out["womens"]).astype(int)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Create the preprocessing ColumnTransformer matching notebook training."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("bin", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_auuc(y: np.ndarray, treatment: np.ndarray, uplift_scores: np.ndarray) -> float:
    """Compute Area Under the Uplift Curve (AUUC) above random baseline."""
    df_eval = pd.DataFrame({"y": y, "t": treatment, "score": uplift_scores})
    df_eval = df_eval.sort_values("score", ascending=False).reset_index(drop=True)
    df_eval["cum_t"] = df_eval["t"].cumsum()
    df_eval["cum_c"] = (1 - df_eval["t"]).cumsum()
    df_eval["cum_y_t"] = (df_eval["y"] * df_eval["t"]).cumsum()
    df_eval["cum_y_c"] = (df_eval["y"] * (1 - df_eval["t"])).cumsum()
    scaling = df_eval["cum_t"] / df_eval["cum_c"].clip(lower=1)
    df_eval["qini"] = df_eval["cum_y_t"] - (df_eval["cum_y_c"] * scaling)

    n = len(df_eval)
    frac_targeted = np.r_[0, np.arange(1, n + 1) / n]
    qini_values = np.r_[0, df_eval["qini"].values]
    random_line = np.linspace(0, qini_values[-1], len(frac_targeted))
    return float(np.trapezoid(qini_values - random_line, frac_targeted))


def train_and_export(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> None:
    """Train the S-Learner pipeline on a 60/20/20 split and save it to disk."""
    df_raw = pd.read_csv(data_path)
    df = engineer_features(df_raw)
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)

    X = df[FEATURE_COLS]
    y = df["visit"].values
    t = df["treatment"].values

    X_train_val, X_test, y_train_val, y_test, t_train_val, t_test = train_test_split(
        X, y, t, test_size=0.20, random_state=RANDOM_STATE, stratify=t
    )
    X_train, X_val, y_train, y_val, t_train, t_val = train_test_split(
        X_train_val, y_train_val, t_train_val, test_size=0.25, random_state=RANDOM_STATE, stratify=t_train_val
    )

    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    X_train_s = np.column_stack([X_train_trans, t_train])
    model = XGBClassifier(**BEST_PARAMS)
    model.fit(X_train_s, y_train)

    val_uplift = (
        model.predict_proba(np.column_stack([X_val_trans, np.ones(len(X_val_trans))]))[:, 1]
        - model.predict_proba(np.column_stack([X_val_trans, np.zeros(len(X_val_trans))]))[:, 1]
    )
    test_uplift = (
        model.predict_proba(np.column_stack([X_test_trans, np.ones(len(X_test_trans))]))[:, 1]
        - model.predict_proba(np.column_stack([X_test_trans, np.zeros(len(X_test_trans))]))[:, 1]
    )

    val_auuc = compute_auuc(y_val, t_val, val_uplift)
    test_auuc = compute_auuc(y_test, t_test, test_uplift)

    min_test_auuc = 40.0
    if test_auuc <= min_test_auuc:
        raise ValueError(f"Model quality gate failed: Test AUUC {test_auuc:.2f} <= {min_test_auuc}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "feature_cols": FEATURE_COLS,
        "feature_names": feature_names,
        "best_params": BEST_PARAMS,
        "metrics": {
            "val_auuc": round(val_auuc, 4),
            "test_auuc": round(test_auuc, 4),
        },
    }
    joblib.dump(artifact, model_path)

    print(f"Saved S-Learner pipeline to {model_path}")
    print(f"Validation AUUC: {val_auuc:.2f}")
    print(f"Test AUUC:       {test_auuc:.2f}")


if __name__ == "__main__":
    train_and_export()
