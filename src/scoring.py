"""Shared model loading and customer ranking for the API and Streamlit UI."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.churn_features import FEATURE_COLUMNS, ID_COLUMN, prepare_features


@lru_cache(maxsize=2)
def load_model_bundle(path: str) -> dict[str, Any]:
    """Load a serialized model once per process and path."""
    return joblib.load(Path(path))


def missing_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in FEATURE_COLUMNS if column not in frame.columns]


def rank_customers(
    frame: pd.DataFrame,
    model_bundle: dict[str, Any],
    top_n: int | None = None,
) -> pd.DataFrame:
    """Return CRM-safe customer IDs and scores ordered from highest risk."""
    if frame.empty:
        raise ValueError("At least one customer record is required.")
    missing = missing_feature_columns(frame)
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    if "customer_id" in frame.columns:
        customer_ids = frame["customer_id"].astype(str).to_numpy()
    elif ID_COLUMN in frame.columns:
        customer_ids = frame[ID_COLUMN].astype(str).to_numpy()
    else:
        customer_ids = [f"batch-{index + 1}" for index in range(len(frame))]

    features = prepare_features(frame)
    probabilities = model_bundle["model"].predict_proba(features)[:, 1]
    threshold = float(model_bundle.get("risk_threshold", 0.5))
    ranked = pd.DataFrame({
        "customer_id": customer_ids,
        "churn_probability": probabilities.astype(float),
    }).sort_values("churn_probability", ascending=False, kind="stable")
    if top_n is not None:
        ranked = ranked.head(top_n)
    ranked = ranked.reset_index(drop=True)
    ranked["risk_band"] = ranked["churn_probability"].map(
        lambda probability: "high" if probability >= threshold else "watch"
    )
    ranked["risk_rank"] = range(1, len(ranked) + 1)
    ranked["churn_probability"] = ranked["churn_probability"].round(6)
    return ranked[["customer_id", "churn_probability", "risk_band", "risk_rank"]]
