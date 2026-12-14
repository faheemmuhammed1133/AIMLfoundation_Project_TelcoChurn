# Retention Brief: Churn Risk Pilot

## Decision

Use a weekly model ranking to prioritize the 500 available retention calls. The supplied data is a US telecom cohort; use this as a classroom prototype and retrain on Indian postpaid records before operational use.

## What the model tells us

The tuned, class-weighted XGBoost model was selected by 3-fold training cross-validation average precision (0.689, versus 0.678 for Random Forest). On the 1,409-record stratified holdout, ROC AUC was 0.855 and average precision was 0.671. At the default 0.5 threshold, recall was 79.4%, precision was 52.6%, and accuracy was 75.5%.

Under the call-capacity view, the first 500 holdout customers contained 276 churners: Precision@500 was 55.2% and Recall@500 was 73.8%. The holdout churn share was 26.5%, so the top 500's churn share was about 2.1 times the cohort rate. This is retrospective ranking performance on this US dataset, not projected lift for Indian customers or proof that calls prevent churn.

Weighting improved Logistic Regression recall at 0.5 from 55.1% to 78.9% (+23.8 percentage points). Precision fell from 65.4% to 52.6%, and accuracy from 80.3% to 75.5%. Precision@500 was nearly unchanged (54.8% to 55.0%). This shows why threshold-based recall and capacity-based ranking need separate reports.

The SHAP summary and beeswarm in artifacts/shap_summary.png and artifacts/shap_beeswarm.png rank contract, dependents, tenure, monthly charges, internet service, online security, tech support, and payment method among the strongest score drivers. In the sampled holdout, month-to-month contracts, no dependents, tenure under six months, high monthly charges, fiber-optic service, no online security or tech support, and electronic-check payment tended to push model output upward. These are model associations that can interact; review each customer's values and contributions before designing an offer.

## Recommended pilot actions

1. Prioritize customers in the top 500 risk ranks, while checking eligibility and recent contact history.
2. For new month-to-month customers, test an onboarding check-in and a clear annual-plan option. For high-charge or fiber-service customers, test a bill review and a service-quality check. Offer online-security or technical-support guidance and optional automatic payment where relevant.
3. Randomly hold out a share of eligible high-risk customers. Compare 90-day churn, retained margin, and offer cost against the contacted group before scaling an offer.
4. Refresh the model on Indian postpaid data, then monitor top-500 precision, recall, calibration, and performance across customer segments every month.

The business pilot target remains a 20% relative reduction in 90-day churn versus randomized control. The model run alone cannot establish that lift. The supplied workbook has a US customer cohort and 26.5% dataset-level churn; retrain, validate calibration, and evaluate a time-based holdout from Indian postpaid records before operational use.
