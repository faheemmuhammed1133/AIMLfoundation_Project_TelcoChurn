# Telecom Customer Churn Retention Engine

This project trains a churn-risk ranking model from the provided workbook, exports the 500 highest-scoring customers, and serves batch predictions from a FastAPI endpoint.

## Run it

From this folder, activate the virtual environment the assignment setup already created one level above:

~~~bash
source ../.venv/bin/activate
brew install libomp  # macOS only; XGBoost needs the OpenMP runtime
python -m pip install -r requirements.txt
python -m src.train --data Telco_customer_churn.xlsx
uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000/docs for the interactive API. The POST /predict endpoint accepts a customers array and returns customers sorted by predicted churn risk. It defaults to returning up to 500 entries. See demo/sample_requests.json and demo/run_api_demo.py for five individual request examples plus a batch ranking call. demo/api_demo_results.json records the live HTTP responses; demo/api_demo_preview.png is a visual summary.

## Streamlit interface

Run the interface in a second terminal:

~~~bash
source ../.venv/bin/activate
streamlit run streamlit_app.py
~~~

Upload CSV/XLSX is selected by default. Upload one customer per row; the app previews the data, scores and sorts the cohort, and provides ranked CSV and Excel downloads. It accepts the provided workbook's headers and standard IBM Telco headers such as tenure, MonthlyCharges, TotalCharges, SeniorCitizen, and PaymentMethod. Choose Enter one customer to open the manual form instead.

## API Demo deliverable

The demo folder is the assignment's API Demo deliverable. Its guide explains the six live API calls (five individual requests plus one batch ranking request), how to replay them, and what the response fields mean. Start with docs/api_demo_guide.md. The saved JSON contains the actual HTTP responses; the PNG is a visual summary built from the batch response.

## Project contents

- docs/problem_framing.md: business framing, objective, metrics, and dataset limitations.
- docs/evaluation_checklist.md: coverage map for every stated evaluation parameter, objective, outcome, and deliverable.
- docs/data_exploration.md: EDA findings and generated visualization references.
- docs/api_demo_guide.md and docs/viva_guide.md: demonstration and oral-defense support.
- exaplination/: focused notes on CRISP-DM business understanding, metric interpretation, preprocessing, ensemble tuning, and FastAPI deployment.
- notebooks/telecom_churn_model.ipynb: end-to-end model notebook.
- src/eda.py: EDA profile and visualizations.
- src/train.py: preprocessing, baseline comparisons, randomized searches, ranking, and SHAP exports.
- app/main.py: health and prediction endpoints.
- streamlit_app.py: file-upload ranking and individual-customer scoring UI.
- demo/: the assignment's API Demo evidence and replay script; see demo/README.md.
- artifacts/: generated model, validation metrics, top-500 ranking, SHAP summary/beeswarm reports, and directional contribution exports.
- docs/retention_brief.md: one-page recommendations for the retention team.

## Data and modeling decisions

The supplied workbook has 7,043 rows and 33 columns. It contains US customer geography and churn fields. The churn label is the target. Churn Value duplicates the label, Churn Score is an existing churn score, and Churn Reason is known after churn; all are excluded to prevent leakage. CLTV and direct geography fields are also excluded. Total Charges is coerced to numeric and missing or blank values are imputed inside the training pipeline. Tenure is retained as numeric and also grouped into five tenure bands. Contract and payment method are one-hot encoded.

Exploration artifacts include the target distribution and observed churn-rate charts by contract, payment method, and tenure band. The notebook shows these plots alongside the feature-selection rationale and the model comparison.

The model uses a stratified 80/20 holdout. Weighted Logistic Regression is compared with its unweighted version. Random Forest and XGBoost use class weighting and are tuned with RandomizedSearchCV, scoring average precision in 3-fold cross-validation. The final champion is selected by training-fold cross-validation average precision. The reported holdout Precision@500 and Recall@500 measure the first 500 records in the 1,409-customer test split. The exported top-500 ranking scores the supplied cohort for demonstration; it is not an out-of-sample estimate.

SHAP values explain model contributions in this dataset. They describe associations learned by the model, not causal reasons that a customer will leave. Validate suggested offers through a randomized retention pilot.

## Known limits

This workbook reflects US customer accounts, not an Indian operator. Its label is a dataset-level churn flag, not a verified monthly churn outcome. The 2% monthly business context therefore cannot be inferred from the workbook's 26.5% overall churn label rate. Refit and calibrate on the operator's Indian postpaid records before using risk probabilities or customer contact policies in production.
