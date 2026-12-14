# Viva Guide: Churn Retention Engine

## Questions to prepare for

**1. What is the business problem and what is the ML objective?**  
The operator reports about 2% monthly postpaid churn but can call only 500 customers weekly. The model estimates relative churn risk and ranks eligible customers so the team can prioritize the fixed call capacity. The business outcome is measured separately in a six-month randomized pilot.

**2. Why focus on recall and Precision@500 instead of accuracy?**  
Recall shows how many eventual churners are found. Precision@500 shows how productive the 500 available calls are. Accuracy can look acceptable by predicting the majority class and ignores the capacity constraint.

**3. Why does class weighting change recall?**  
It makes errors on minority-class churners matter more during fitting. In this run, balanced Logistic Regression increased recall at 0.5 from 55.1% to 78.9%; precision and accuracy decreased. Precision@500 changed much less because the ranking order is evaluated at a fixed capacity.

**4. How did you prevent target leakage?**  
Churn Value duplicates the target, Churn Score is an existing risk score, and Churn Reason is known only after churn. These are excluded. IDs, geography, and CLTV are also excluded from the first model.

**5. How were Total Charges and categories prepared?**  
Total Charges is converted with numeric coercion; blanks become missing and the numeric pipeline imputes them. Contract and payment method are one-hot encoded. Tenure is kept numeric and grouped into five bands.

**6. Why compare Logistic Regression, Random Forest, and XGBoost?**  
Logistic Regression is a simple interpretable baseline. Random Forest models nonlinear interactions through bagged trees. XGBoost builds trees sequentially to correct prior errors and is tuned as the boosted ensemble. The two tree ensembles use class weighting and randomized search.

**7. How was the champion selected and evaluated?**  
RandomizedSearchCV uses three stratified folds on the training split and average precision for tuning. The champion is selected by training-fold average precision. The separate 20% stratified holdout reports threshold metrics, ROC AUC, average precision, Precision@500, and Recall@500.

**8. What does SHAP say?**  
Contract, dependents, tenure, monthly charges, internet service, online security, tech support, and payment method had the largest global contributions in the sampled holdout. Positive contributions push the model output toward churn. SHAP explains model behavior; it does not prove that these fields cause churn.

**9. How does deployment work?**  
The fitted preprocessing and classifier are saved together with joblib. FastAPI exposes POST /predict for CRM batches. Streamlit provides a file-upload workflow and an individual-customer form. Both use the same shared scoring function.

**10. What is the most important limitation?**  
The supplied records are US telecom customers with a dataset-level churn label, not Indian postpaid records with monthly labels. Recalibration and a time-based local validation set are needed before operational decisions. A randomized treatment/control test is needed to prove calls reduce churn.

## Demo sequence

1. Show the problem framing and the 500-call decision.
2. Show target balance and churn-rate plots in the notebook.
3. Explain leakage exclusions and the Total Charges/tenure preprocessing.
4. Compare unweighted and weighted Logistic Regression recall.
5. Compare tuned Random Forest and XGBoost using validation metrics.
6. Show the top-500 file and SHAP summary.
7. Run the FastAPI demo script or open the saved response preview.
8. Open Streamlit, upload a CSV/XLSX, download the ranked list, then switch to the individual form.
9. Close with the dataset limitation and pilot design.
