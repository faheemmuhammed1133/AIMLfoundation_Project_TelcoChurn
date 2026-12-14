"""Train, evaluate, explain, and export the telecom churn retention engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.churn_features import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, ID_COLUMN, NUMERIC_FEATURES,
    TARGET, prepare_features,
)

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    if TARGET not in frame:
        raise ValueError(f"Dataset must contain target column {TARGET!r}.")
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required feature columns: {missing}")
    frame[TARGET] = frame[TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if frame[TARGET].isna().any():
        raise ValueError("Churn Label must contain only Yes/No values.")
    return frame


def precision_recall_at_k(y_true: np.ndarray, probability: np.ndarray, k: int) -> tuple[float, float]:
    k = min(max(int(k), 1), len(y_true))
    top = np.argsort(probability)[::-1][:k]
    true_positive = int(np.asarray(y_true)[top].sum())
    return true_positive / k, true_positive / max(int(np.asarray(y_true).sum()), 1)


def binary_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predicted = (probability >= threshold).astype(int)
    precision_500, recall_500 = precision_recall_at_k(y_true, probability, 500)
    return {
        "accuracy_at_0_5": float(accuracy_score(y_true, predicted)),
        "precision_at_0_5": float(precision_score(y_true, predicted, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "precision_at_500": float(precision_500),
        "recall_at_500": float(recall_500),
        "test_positive_count": int(np.asarray(y_true).sum()),
        "test_customer_count": int(len(y_true)),
        "k_used_for_top_500": int(min(500, len(y_true))),
    }


def _make_xgb(pos_weight: float):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required. Install project requirements with python -m pip install -r requirements.txt."
        ) from exc
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        scale_pos_weight=pos_weight, random_state=RANDOM_STATE, n_jobs=1, verbosity=0,
    )


def _randomized_search(pipeline, params: dict, n_iter: int, x_train, y_train):
    search = RandomizedSearchCV(
        pipeline, params, n_iter=n_iter, scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=1, verbose=0, refit=True,
    )
    search.fit(x_train, y_train)
    return search


def _rf_search(x_train, y_train):
    pipeline = Pipeline([
        ("preprocess", make_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1, class_weight="balanced"
        )),
    ])
    params = {
        "classifier__n_estimators": randint(150, 451),
        "classifier__max_depth": [None, 6, 10, 14, 18],
        "classifier__min_samples_split": randint(2, 14),
        "classifier__min_samples_leaf": randint(1, 9),
        "classifier__max_features": ["sqrt", 0.7, 1.0],
    }
    return _randomized_search(pipeline, params, 10, x_train, y_train)


def _xgb_search(x_train, y_train):
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    pipeline = Pipeline([
        ("preprocess", make_preprocessor()),
        ("classifier", _make_xgb(pos_weight)),
    ])
    params = {
        "classifier__n_estimators": randint(120, 401),
        "classifier__max_depth": randint(2, 7),
        "classifier__learning_rate": uniform(0.025, 0.105),
        "classifier__subsample": uniform(0.68, 0.32),
        "classifier__colsample_bytree": uniform(0.68, 0.32),
        "classifier__min_child_weight": randint(1, 7),
        "classifier__reg_lambda": uniform(0.5, 9.5),
    }
    return _randomized_search(pipeline, params, 12, x_train, y_train), pos_weight


def _group_feature(name: str) -> str:
    name = name.replace("num__", "").replace("cat__", "")
    candidates = FEATURE_COLUMNS + ["Tenure Band"]
    for column in sorted(candidates, key=len, reverse=True):
        if name == column or name.startswith(column + "_"):
            return column
    return name


def _shap_values(model: Pipeline, x_explain: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return TreeSHAP values for XGBoost or Random Forest."""
    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(x_explain)
    feature_names = preprocessor.get_feature_names_out().tolist()
    if classifier.__class__.__module__.startswith("xgboost"):
        import xgboost as xgb
        dmatrix = xgb.DMatrix(transformed)
        contribution = classifier.get_booster().predict(dmatrix, pred_contribs=True)
        values = contribution[:, :-1]
    else:
        try:
            import shap
        except ImportError as exc:
            raise RuntimeError("Install shap to explain a Random Forest champion.") from exc
        explanation = shap.TreeExplainer(classifier).shap_values(transformed)
        values = explanation[1] if isinstance(explanation, list) else explanation
        if values.ndim == 3:
            values = values[:, :, 1]
    return np.asarray(values), [_group_feature(name) for name in feature_names]


def write_shap_summary(model: Pipeline, x_explain: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    values, names = _shap_values(model, x_explain)
    grouped = pd.DataFrame(values, columns=names).T.groupby(level=0).sum().T
    importance = grouped.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    importance = importance.rename(columns={"index": "feature"})
    top = importance.head(12).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#177E89")
    ax.set_title("Global feature importance from SHAP values")
    ax.set_xlabel("Mean absolute SHAP contribution (model output scale)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    # Signed per-customer contributions provide the direction view commonly
    # used in a SHAP beeswarm summary. Positive values push the churn score up.
    ordered = importance.head(12)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    rng = np.random.default_rng(RANDOM_STATE)
    for row, feature in enumerate(reversed(ordered)):
        jitter = rng.uniform(-0.22, 0.22, size=len(grouped))
        ax.scatter(grouped[feature], row + jitter, s=11, alpha=0.45, color="#177E89", linewidths=0)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(range(len(ordered)), labels=list(reversed(ordered)))
    ax.set_title("SHAP summary: signed contribution by customer")
    ax.set_xlabel("SHAP contribution to churn model output (log-odds scale)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path.with_name("shap_beeswarm.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    contribution_export = pd.concat(
        [x_explain.reset_index(drop=True), grouped.add_prefix("SHAP ").reset_index(drop=True)],
        axis=1,
    )
    contribution_export.to_csv(output_path.with_name("shap_sample_contributions.csv"), index=False)
    direction_rows = []
    for feature in importance.head(10)["feature"]:
        raw_values = x_explain[feature].reset_index(drop=True)
        if feature in NUMERIC_FEATURES:
            numeric_values = pd.to_numeric(raw_values, errors="coerce")
            groups = pd.qcut(numeric_values, 4, duplicates="drop").astype(str)
            groups = groups.where(numeric_values.notna(), "Missing")
        else:
            groups = raw_values.fillna("Missing").astype(str)
        summary = pd.DataFrame({
            "observed_group": groups,
            "mean_shap": grouped[feature].to_numpy(),
        }).groupby("observed_group", dropna=False).agg(
            mean_shap=("mean_shap", "mean"),
            customer_count=("mean_shap", "size"),
        ).reset_index()
        for record in summary.to_dict(orient="records"):
            direction_rows.append({"feature": feature, **record})
    pd.DataFrame(direction_rows).to_csv(
        output_path.with_name("shap_directional_summary.csv"), index=False
    )
    return importance


def _json_default(value):
    return value.item() if hasattr(value, "item") else str(value)


def run_training(dataset_path: Path, output_dir: Path = ARTIFACTS) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(dataset_path)
    x, y = prepare_features(frame), frame[TARGET].to_numpy(dtype=int)
    ids = frame[ID_COLUMN].astype(str).to_numpy() if ID_COLUMN in frame else np.arange(len(frame)).astype(str)
    x_train, x_test, y_train, y_test, _, _ = train_test_split(
        x, y, ids, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # A fixed logistic baseline on one split isolates the effect of class weighting.
    logistic_metrics = {}
    for label, weight in [("unweighted", None), ("class_weight_balanced", "balanced")]:
        baseline = Pipeline([
            ("preprocess", make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1500, class_weight=weight, random_state=RANDOM_STATE)),
        ])
        baseline.fit(x_train, y_train)
        logistic_metrics[label] = binary_metrics(y_test, baseline.predict_proba(x_test)[:, 1])

    rf_search = _rf_search(x_train, y_train)
    xgb_search, pos_weight = _xgb_search(x_train, y_train)
    candidates = {
        "random_forest_tuned_weighted": rf_search,
        "xgboost_tuned_weighted": xgb_search,
    }
    winner_name, winner_search = max(candidates.items(), key=lambda item: item[1].best_score_)
    winner = winner_search.best_estimator_

    rf_probability = rf_search.best_estimator_.predict_proba(x_test)[:, 1]
    xgb_probability = xgb_search.best_estimator_.predict_proba(x_test)[:, 1]
    test_probability = winner.predict_proba(x_test)[:, 1]
    metrics = {
        "dataset": {
            "path": str(dataset_path), "rows": int(len(frame)),
            "target_churn_count": int(y.sum()), "target_churn_rate": float(y.mean()),
            "total_charges_coercion_missing": int(pd.to_numeric(frame["Total Charges"], errors="coerce").isna().sum()),
            "split": {"train": int(len(x_train)), "test": int(len(x_test)), "random_state": RANDOM_STATE},
        },
        "class_weighting_logistic_regression": logistic_metrics,
        "random_forest": {
            "best_cv_average_precision": float(rf_search.best_score_),
            "best_params": rf_search.best_params_, "test": binary_metrics(y_test, rf_probability),
        },
        "xgboost": {
            "best_cv_average_precision": float(xgb_search.best_score_),
            "best_params": xgb_search.best_params_, "scale_pos_weight": pos_weight,
            "test": binary_metrics(y_test, xgb_probability),
        },
        "champion": {
            "name": winner_name, "test": binary_metrics(y_test, test_probability),
            "selection": "highest 3-fold CV average precision on training split",
        },
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )

    probabilities = winner.predict_proba(x)[:, 1]
    ranking = pd.DataFrame({
        "CustomerID": ids,
        "churn_probability": probabilities,
        "risk_rank": np.argsort(np.argsort(-probabilities)) + 1,
    }).sort_values("churn_probability", ascending=False).head(500)
    ranking.to_csv(output_dir / "ranked_top500.csv", index=False)

    bundle = {
        "model": winner, "model_name": winner_name, "feature_columns": FEATURE_COLUMNS,
        "risk_threshold": 0.5, "created_by": "src/train.py",
        "training_rows": int(len(x_train)), "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, output_dir / "churn_model.joblib", compress=3)

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(len(x_test), size=min(400, len(x_test)), replace=False)
    importance = write_shap_summary(winner, x_test.iloc[indices], output_dir / "shap_summary.png")
    importance.to_csv(output_dir / "shap_global_importance.csv", index=False)
    report = classification_report(
        y_test, (test_probability >= 0.5).astype(int),
        target_names=["No churn", "Churn"], zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Telco_customer_churn.xlsx", help="Input XLSX or CSV")
    parser.add_argument("--output", type=Path, default=ARTIFACTS, help="Artifact output folder")
    args = parser.parse_args()
    print(json.dumps(run_training(args.data, args.output), indent=2, default=_json_default))


if __name__ == "__main__":
    main()
