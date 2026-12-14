"""FastAPI endpoint used by the CRM to rank a batch of customers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from src.churn_features import FEATURE_COLUMNS
from src.scoring import load_model_bundle, missing_feature_columns, rank_customers

MODEL_PATH = Path(os.environ.get(
    "CHURN_MODEL_PATH",
    Path(__file__).resolve().parents[1] / "artifacts" / "churn_model.joblib",
))
app = FastAPI(title="Telecom Churn Retention Engine", version="1.0.0")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    customers: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_loaded": str(MODEL_PATH.exists()).lower()}


@app.post("/predict")
def predict(request: PredictionRequest, top_n: int = Query(default=500, ge=1, le=5000)) -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Model file not found: {MODEL_PATH}")
    if not request.customers:
        raise HTTPException(status_code=422, detail="customers must contain at least one customer")
    records = pd.DataFrame(request.customers)
    missing_fields = [
        f"customers[{index}].{column}"
        for index, customer in enumerate(request.customers)
        for column in missing_feature_columns(pd.DataFrame([customer]))
    ]
    if missing_fields:
        raise HTTPException(status_code=422, detail={"missing_fields": missing_fields})
    bundle = load_model_bundle(str(MODEL_PATH))
    results = rank_customers(records, bundle, top_n=top_n)
    return {
        "model_name": bundle["model_name"],
        "count": len(results),
        "customers": results.to_dict(orient="records"),
    }
