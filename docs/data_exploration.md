# Data Exploration Summary

The downloaded workbook contains 7,043 customer records and 33 source columns. The target has 5,174 stayed customers and 1,869 churned customers, for a dataset-level churn share of 26.5%. Customer IDs are unique. Total Charges is text in the workbook; numeric coercion identifies 11 blank or invalid values, which the model pipeline imputes using training data.

Observed churn label rates vary substantially across the supplied cohort:

- Contract: 42.7% month-to-month, 11.3% one-year, and 2.8% two-year.
- Tenure band: 52.9% for 0–6 months, 35.9% for 7–12 months, 28.7% for 13–24 months, 20.4% for 25–48 months, and 9.5% for 49–72 months.
- Payment method: 45.3% for electronic check, 19.1% mailed check, 16.7% automatic bank transfer, and 15.2% automatic credit card.

The plots are descriptive and do not show causal effects. They motivate checking contract, early tenure, and payment-related patterns in the fitted model and validating any retention offer in a randomized pilot.

Generated outputs: artifacts/eda_target_balance.png, artifacts/eda_churn_by_contract.png, artifacts/eda_churn_by_payment.png, artifacts/eda_churn_by_tenure_band.png, and artifacts/eda_profile.json. Rebuild them with python -m src.eda.
