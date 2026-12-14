"""Exploratory data analysis tables and plots for the churn assignment."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.churn_features import ID_COLUMN, TARGET, prepare_features


def load_source(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)


def _rate_plot(frame: pd.DataFrame, column: str, output: Path, title: str) -> pd.Series:
    rate = frame.groupby(column, dropna=False)[TARGET].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(rate.index.astype(str), rate.values * 100, color="#177E89")
    ax.set_title(title)
    ax.set_ylabel("Customers labeled churned (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, max(35, float(rate.max() * 115)))
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rate


def generate_eda(data_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = load_source(data_path)
    if TARGET not in raw:
        raise ValueError(f"Dataset must contain {TARGET!r}.")
    target = raw[TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if target.isna().any():
        raise ValueError("Churn Label must contain only Yes/No values.")
    frame = raw.copy()
    frame[TARGET] = target.astype(int)
    frame["Total Charges"] = pd.to_numeric(frame["Total Charges"], errors="coerce")
    features = prepare_features(frame)
    frame["Tenure Band"] = features["Tenure Band"]

    counts = frame[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    bars = ax.bar(["Stayed", "Churned"], counts.values, color=["#6B8E9B", "#C65350"])
    ax.set_title("Target distribution")
    ax.set_ylabel("Customer records")
    ax.bar_label(bars, fmt="%d", padding=3)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_target_balance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    contract_rates = _rate_plot(
        frame, "Contract", output_dir / "eda_churn_by_contract.png",
        "Observed churn label rate by contract",
    )
    payment_rates = _rate_plot(
        frame, "Payment Method", output_dir / "eda_churn_by_payment.png",
        "Observed churn label rate by payment method",
    )
    tenure_rates = _rate_plot(
        frame, "Tenure Band", output_dir / "eda_churn_by_tenure_band.png",
        "Observed churn label rate by tenure band",
    )

    target_counts = {("Stayed" if key == 0 else "Churned"): int(value) for key, value in counts.items()}
    profile = {
        "rows": int(len(frame)),
        "columns": int(raw.shape[1]),
        "churn_rate": float(target.mean()),
        "target_counts": target_counts,
        "missing_total_charges_after_numeric_conversion": int(frame["Total Charges"].isna().sum()),
        "duplicate_customer_ids": int(frame[ID_COLUMN].duplicated().sum()) if ID_COLUMN in frame else None,
        "contract_churn_rate": {str(key): float(value) for key, value in contract_rates.items()},
        "payment_method_churn_rate": {str(key): float(value) for key, value in payment_rates.items()},
        "tenure_band_churn_rate": {str(key): float(value) for key, value in tenure_rates.items()},
    }
    (output_dir / "eda_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "Telco_customer_churn.xlsx")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    args = parser.parse_args()
    print(json.dumps(generate_eda(args.data, args.output), indent=2))
