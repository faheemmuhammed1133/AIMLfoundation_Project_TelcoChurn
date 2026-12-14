# Assignment Coverage and Evidence

This checklist maps the case-study objectives, evaluation parameters, outcomes, and deliverables to the project files.

## Evaluation parameters

| Evaluation parameter | Evidence in this project |
| --- | --- |
| Problem definition and understanding | Problem Framing Doc defines the operator problem, six-month pilot business target, weekly 500-call decision, ML ranking objective, and success metrics. |
| Data collection, exploration, and preprocessing | Provided workbook is the project dataset. The EDA script and profile report describe the 7,043 rows, target balance, missing charges, duplicate IDs, and category rates. The shared pipeline fixes Total Charges, imputes missing values, encodes categorical fields, and makes tenure bands. |
| Exploratory data analysis and visualization | Four generated charts show target balance, churn label rates by contract, payment method, and tenure band. See artifacts/eda_*.png and artifacts/eda_profile.json. |
| Feature selection and data preparation | src/churn_features.py defines the 19 predictors. The framing document explains why IDs, location, CLTV, duplicate target, existing churn score, and post-churn reason are excluded. Preprocessing is fitted inside each model pipeline. |
| Algorithm selection and justification | The notebook compares Logistic Regression as an interpretable baseline with class-weighted Random Forest and tuned, class-weighted XGBoost. The notebook explains the different roles of linear and tree ensembles. |
| Model development and implementation | src/train.py builds preprocessing/model pipelines, compares class weighting, tunes ensembles with RandomizedSearchCV, writes a joblib bundle, and exports a ranked 500-row list. |
| Model evaluation, performance metrics, and validation | A stratified 80/20 holdout is kept outside parameter search. Three-fold training CV selects the champion by average precision. metrics.json reports threshold metrics, ROC AUC, average precision, Precision@500, and Recall@500 for both ensembles and the Logistic Regression weighting comparison. |
| Documentation, demonstration, and viva | README, API Demo Guide, Viva Guide, live HTTP response record, preview image, notebook, and one-page Retention Brief are included. |

## Case-study objectives and outcomes

| Assignment item | Evidence |
| --- | --- |
| FDS-CO2 business understanding | Measurable 20% relative reduction in 90-day churn versus randomized control during a six-month pilot; model ranking supports the fixed weekly call capacity. |
| FDS-CO3 metric interpretation | Precision@500 and Recall@500 are primary capacity measures; framing and notebook explain why accuracy alone hides missed churners and ignores call capacity. |
| MLB-CO1 preprocessing | Numeric coercion for text-form Total Charges, imputation, one-hot encoding of contract/payment, and five tenure bands. |
| MLB-CO3 ensembles and tuning | Weighted Random Forest and scale-positive-weight XGBoost; both tuned with 3-fold RandomizedSearchCV. |
| MLB-CO4 deployment | FastAPI POST /predict, joblib model, requirements file, README, and Streamlit interface. |
| Ranked top-500 customers | artifacts/ranked_top500.csv contains 500 rows sorted by churn score. |
| Class weighting before/after comparison | metrics.json and the notebook show unweighted versus balanced Logistic Regression recall on the same split. |
| At least five REST requests | demo/run_api_demo.py sends five individual POST calls and one batch ranking call; demo/api_demo_results.json records six HTTP 200 responses. |
| SHAP summary | artifacts/shap_summary.png and artifacts/shap_beeswarm.png; feature and directional contribution tables accompany the plots. |

## Dataset caveat

The supplied workbook has US telecom records and a dataset-level churn flag. It is not a verified Indian postpaid monthly-churn sample. Results demonstrate the requested workflow but do not validate the model for the Indian operator. Any substitute dataset approval is an instructor decision; the project uses the downloaded workbook and documents this limitation.

## Submission checklist

- Problem Framing Doc: docs/problem_framing.md
- Model Notebook: notebooks/telecom_churn_model.ipynb
- API Code and setup: app/main.py, streamlit_app.py, requirements.txt, README.md
- Serialized model and metrics: artifacts/churn_model.joblib and artifacts/metrics.json
- API Demo explanation and evidence: docs/api_demo_guide.md and demo/
- Retention Brief: docs/retention_brief.md
- Viva support: docs/viva_guide.md
- Requested concept explanations: exaplination/
