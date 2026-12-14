"""Shared data preparation for training and online scoring."""
from __future__ import annotations

import pandas as pd

TARGET = "Churn Label"
ID_COLUMN = "CustomerID"
FEATURE_COLUMNS = [
    "Gender", "Senior Citizen", "Partner", "Dependents", "Tenure Months",
    "Phone Service", "Multiple Lines", "Internet Service", "Online Security",
    "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies", "Contract", "Paperless Billing", "Payment Method",
    "Monthly Charges", "Total Charges",
]
NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]
CATEGORICAL_FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents", "Phone Service",
    "Multiple Lines", "Internet Service", "Online Security", "Online Backup",
    "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
    "Contract", "Paperless Billing", "Payment Method", "Tenure Band",
]


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select approved predictors, coerce charges, and add tenure bands."""
    result = frame.reindex(columns=FEATURE_COLUMNS).copy()
    for column in ["Total Charges", "Tenure Months", "Monthly Charges"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["Tenure Band"] = pd.cut(
        result["Tenure Months"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"],
        include_lowest=True,
    ).astype("object")
    return result
