"""Streamlit UI for bulk churn ranking and single-customer scoring."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.churn_features import FEATURE_COLUMNS
from src.scoring import load_model_bundle, rank_customers


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "churn_model.joblib"

ALIASES = {
    "customerid": "CustomerID",
    "customer": "CustomerID",
    "gender": "Gender",
    "seniorcitizen": "Senior Citizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "Tenure Months",
    "tenuremonths": "Tenure Months",
    "phoneservice": "Phone Service",
    "multiplelines": "Multiple Lines",
    "internetservice": "Internet Service",
    "onlinesecurity": "Online Security",
    "onlinebackup": "Online Backup",
    "deviceprotection": "Device Protection",
    "techsupport": "Tech Support",
    "streamingtv": "Streaming TV",
    "streamingmovies": "Streaming Movies",
    "contract": "Contract",
    "paperlessbilling": "Paperless Billing",
    "paymentmethod": "Payment Method",
    "monthlycharges": "Monthly Charges",
    "totalcharges": "Total Charges",
    "churn": "Churn Label",
}

CATEGORY_VALUES = {
    "Gender": ["Female", "Male"],
    "Senior Citizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "Phone Service": ["No", "Yes"],
    "Multiple Lines": ["No", "Yes", "No phone service"],
    "Internet Service": ["DSL", "Fiber optic", "No"],
    "Online Security": ["No", "Yes", "No internet service"],
    "Online Backup": ["No", "Yes", "No internet service"],
    "Device Protection": ["No", "Yes", "No internet service"],
    "Tech Support": ["No", "Yes", "No internet service"],
    "Streaming TV": ["No", "Yes", "No internet service"],
    "Streaming Movies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "Paperless Billing": ["No", "Yes"],
    "Payment Method": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}


def _header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def normalize_upload_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept both the provided workbook headers and standard IBM Telco headers."""
    renames = {}
    for column in frame.columns:
        key = _header_key(column)
        if key in ALIASES:
            renames[column] = ALIASES[key]
    frame = frame.rename(columns=renames).copy()
    if "Senior Citizen" in frame:
        senior = frame["Senior Citizen"].astype(str).str.strip().str.casefold()
        frame["Senior Citizen"] = senior.map({
            "0": "No", "0.0": "No", "false": "No", "no": "No",
            "1": "Yes", "1.0": "Yes", "true": "Yes", "yes": "Yes",
        }).fillna(frame["Senior Citizen"])
    for column, options in CATEGORY_VALUES.items():
        if column not in frame:
            continue
        value_lookup = {value.casefold(): value for value in options}
        frame[column] = frame[column].map(
            lambda value: value_lookup.get(str(value).strip().casefold(), value)
            if pd.notna(value) else value
        )
    return frame


def read_uploaded_frame(uploaded_file) -> tuple[pd.DataFrame, str]:
    raw = uploaded_file.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    suffix = Path(uploaded_file.name).suffix.casefold()
    if suffix == ".csv":
        frame = pd.read_csv(io.BytesIO(raw))
    elif suffix == ".xlsx":
        frame = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
    else:
        raise ValueError("Upload a .csv or .xlsx file.")
    return normalize_upload_columns(frame), digest


@st.cache_resource(show_spinner="Loading the trained churn model...")
def get_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run python -m src.train first."
        )
    return load_model_bundle(str(MODEL_PATH))


def download_xlsx(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


def show_ranked_results(frame: pd.DataFrame, source_label: str) -> None:
    st.subheader("Ranked churn-risk customers")
    st.caption(f"Scores for {source_label}; higher scores appear first.")
    high_count = int((frame["risk_band"] == "high").sum())
    first, second, third = st.columns(3)
    first.metric("Customers returned", f"{len(frame):,}")
    second.metric("High risk (score ≥ 0.5)", f"{high_count:,}")
    third.metric("Highest churn score", f"{frame['churn_probability'].max():.3f}")
    st.dataframe(frame, hide_index=True, width="stretch")
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    csv_col, xlsx_col = st.columns(2)
    csv_col.download_button(
        "Download ranked CSV", data=csv_bytes,
        file_name="ranked_churn_customers.csv", mime="text/csv",
    )
    xlsx_col.download_button(
        "Download ranked Excel", data=download_xlsx(frame),
        file_name="ranked_churn_customers.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def bulk_mode(bundle) -> None:
    st.markdown("Upload a customer cohort to score and rank it. The model accepts the provided workbook columns and standard IBM Telco field names.")
    with st.expander("Required customer fields and accepted headers"):
        st.write(", ".join(FEATURE_COLUMNS))
        st.caption(
            "Headers such as tenure, MonthlyCharges, TotalCharges, SeniorCitizen, "
            "PaymentMethod, and customerID are mapped automatically."
        )
    uploaded = st.file_uploader(
        "Upload customer data",
        type=["csv", "xlsx"],
        help="Upload a CSV or Excel workbook with one customer per row.",
    )
    if uploaded is None:
        st.info("Upload a CSV or XLSX file to start. File upload is the default scoring mode.")
        return
    try:
        customers, digest = read_uploaded_frame(uploaded)
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
        return
    if customers.empty:
        st.error("The uploaded file has no customer rows.")
        return
    missing = [column for column in FEATURE_COLUMNS if column not in customers.columns]
    if missing:
        st.error("Required fields are missing: " + ", ".join(missing))
        return

    state_key = "bulk_result"
    source_key = "bulk_source_digest"
    if st.session_state.get(source_key) != digest:
        st.session_state.pop(state_key, None)
        st.session_state[source_key] = digest
    st.success(f"Loaded {len(customers):,} customer rows from {uploaded.name}.")
    with st.expander("Preview uploaded rows", expanded=False):
        st.dataframe(customers.head(10), hide_index=True, width="stretch")

    max_rows = min(5000, len(customers))
    top_n = st.number_input(
        "Customers to include in the ranked output",
        min_value=1,
        max_value=max_rows,
        value=min(500, max_rows),
        step=1,
    )
    if st.button("Score and rank uploaded customers", type="primary"):
        with st.spinner("Scoring customers..."):
            st.session_state[state_key] = rank_customers(customers, bundle, top_n=int(top_n))
    if state_key in st.session_state:
        show_ranked_results(st.session_state[state_key], uploaded.name)


def single_customer_mode(bundle) -> None:
    st.markdown("Enter one customer's details to get an individual churn-risk score.")
    with st.form("single_customer_form"):
        customer_id = st.text_input("Customer ID (optional)", value="CUSTOMER-001")
        col1, col2, col3 = st.columns(3)
        values = {}
        for index, column in enumerate(CATEGORY_VALUES):
            target = [col1, col2, col3][index % 3]
            values[column] = target.selectbox(column, CATEGORY_VALUES[column], key=f"single_{column}")
        values["Tenure Months"] = col1.number_input("Tenure Months", min_value=0, max_value=72, value=12)
        values["Monthly Charges"] = col2.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
        values["Total Charges"] = col3.number_input("Total Charges", min_value=0.0, value=840.0, step=10.0)
        submitted = st.form_submit_button("Score this customer", type="primary")
    if submitted:
        values["customer_id"] = customer_id.strip() or "CUSTOMER-001"
        scored = rank_customers(pd.DataFrame([values]), bundle, top_n=1).iloc[0]
        st.subheader("Individual churn-risk result")
        left, middle, right = st.columns(3)
        left.metric("Churn score", f"{scored['churn_probability']:.3f}")
        middle.metric("Risk band", str(scored["risk_band"]).title())
        right.metric("Customer rank", str(scored["risk_rank"]))
        st.caption("This is a ranking score from the assignment model, not a calibrated Indian-operator probability.")


def main() -> None:
    st.set_page_config(page_title="Telecom Churn Retention Engine", page_icon="📞", layout="wide")
    st.title("Telecom Customer Churn Retention Engine")
    st.caption("Rank customer records by churn risk and prepare the weekly retention call list.")
    mode = st.radio(
        "Scoring mode",
        ["Upload CSV / XLSX cohort", "Enter one customer"],
        horizontal=True,
        index=0,
    )
    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.subheader("Model and capacity")
        st.write(f"**Model:** {bundle['model_name']}")
        st.write("**Weekly call capacity:** 500 customers")
        st.write("**Default output:** top 500 by score")
        st.warning("Prototype trained on a US cohort. Refit and validate with Indian postpaid data before operational use.")

    if mode == "Upload CSV / XLSX cohort":
        bulk_mode(bundle)
    else:
        single_customer_mode(bundle)


if __name__ == "__main__":
    main()
