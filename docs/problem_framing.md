# Problem Framing: Telecom Customer Churn

## Business understanding

**Business problem.** A mid-sized Indian operator reports about 2% monthly postpaid churn and can contact 500 customers per week. If calls are assigned without a risk ranking, limited retention capacity may be spent on customers who would stay anyway.

**Business objective.** In a six-month pilot, reduce 90-day churn among the contacted high-risk cohort by at least 20% relative to a randomized control group drawn from the same risk bands. This is a pilot target, not a result established by the supplied data. Compare treatment and control on the same eligibility rules and record offer cost and retained margin.

**ML objective.** For each eligible customer at a weekly scoring date, estimate a churn risk score from information available before the call. Rank customers from highest to lowest risk so the retention team can select up to 500 for outreach.

**Decision rule.** The first 500 ranked eligible customers form the weekly call list. A score threshold alone does not set workload; rank determines who fits capacity. The API exposes top_n for a CRM batch and sorts responses by score.

## Success measures

The primary model capacity metric is **Precision@500**: the share of the 500 customers with the highest scores who churn in the evaluation set. **Recall@500** is the share of all held-out churners captured in those calls. Report both together: precision reflects productive calls, while recall reflects churn coverage. Also report average precision (ranking quality across thresholds), recall at 0.5, and ROC AUC as supporting metrics.

Overall accuracy is not the operating objective. A majority-class model could score well by predicting that most customers stay while missing many churners. Accuracy also ignores the 500-call constraint and treats a false positive as equivalent to a missed churner. In deployment, compare the contacted group's retention against a randomized control; predictive lift alone does not prove that calls prevent churn.

## Data understanding and scope

The provided Excel workbook contains 7,043 US telecom customer records. Its churn label is Churn Label (Yes/No); 1,869 records are churners. This is a single dataset-level outcome, not a monthly label, and its 26.5% churn share is not comparable to the operator's 2% monthly rate. Geography and the feature distribution also do not represent Indian postpaid customers. The model is an assignment prototype, not an India-ready production model.

Excluded fields:

- Churn Value: duplicate encoding of the target.
- Churn Score: existing churn score that may encode target information.
- Churn Reason: post-outcome explanation unavailable at scoring time.
- CLTV, customer identifiers, location fields, and dataset bookkeeping columns: excluded from the initial model to limit leakage and avoid geography memorization.

## Modeling and evaluation plan

Use a stratified 80/20 train/test split with a fixed random seed. The preprocessing pipeline coerces Total Charges to numeric, imputes missing numeric and categorical values, one-hot encodes contract and payment types, and adds tenure bands (0–6, 7–12, 13–24, 25–48, 49–72 months). Compare unweighted and class_weight=balanced Logistic Regression on the same split to show the recall trade-off. Then tune class-weighted Random Forest and scale-positive-weight XGBoost with 3-fold RandomizedSearchCV, optimizing average precision. Select the champion using training cross-validation only, then report holdout results.

Show a SHAP summary for global model contributions. Use it to form testable outreach hypotheses, not to claim causes. Before operational deployment, validate calibration and ranking on a time-based split from Indian postpaid records, evaluate subgroup performance, and run a randomized treatment/control pilot.
