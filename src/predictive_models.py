"""Intermediate ML predictive models for Customer Churn & Employee Attrition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED


def _evaluate_binary_model(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
    }


def _extract_feature_importances(pipeline: Pipeline, cat_cols: list[str], num_cols: list[str]) -> pd.DataFrame:
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(cat_cols))
    all_names = num_cols + cat_names

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    else:
        importances = np.abs(clf.coef_[0])
        importances = importances / (importances.sum() or 1.0)

    return (
        pd.DataFrame({"feature": all_names, "importance": np.round(importances, 4)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def train_customer_churn_models(
    customers_df: pd.DataFrame, employees_df: pd.DataFrame
) -> dict[str, object]:
    """Train Logistic Regression and Random Forest churn models bridging company & job signals."""
    owner_cols = employees_df[["employee_id", "performance_rating", "job_level"]].rename(
        columns={
            "employee_id": "account_manager_id",
            "performance_rating": "owner_performance_rating",
            "job_level": "owner_job_level",
        }
    )
    df = customers_df.merge(owner_cols, on="account_manager_id", how="left")
    df["owner_performance_rating"] = df["owner_performance_rating"].fillna(3.5)
    df["owner_job_level"] = df["owner_job_level"].fillna("Mid")

    num_cols = [
        "contract_months",
        "monthly_price_usd",
        "acquisition_cost_usd",
        "nps_score",
        "total_tickets",
        "sla_breaches",
        "avg_resolution_hours",
        "avg_csat",
        "owner_performance_rating",
    ]
    cat_cols = ["plan_tier", "region", "acquisition_channel", "owner_job_level"]

    X = df[num_cols + cat_cols]
    y = df["is_churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    lr_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=7,
                    min_samples_leaf=8,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    rf_probs = rf_pipe.predict_proba(X_test)[:, 1]

    lr_metrics = _evaluate_binary_model(y_test, lr_probs)
    rf_metrics = _evaluate_binary_model(y_test, rf_probs)

    best_name = "Random Forest" if rf_metrics["roc_auc"] >= lr_metrics["roc_auc"] else "Logistic Regression"
    best_pipe = rf_pipe if best_name == "Random Forest" else lr_pipe

    # Score full customer base for operational risk flagging
    df["predicted_churn_prob"] = np.round(best_pipe.predict_proba(X)[:, 1], 3)
    df["churn_risk_tier"] = pd.cut(
        df["predicted_churn_prob"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)

    importances = _extract_feature_importances(rf_pipe, cat_cols, num_cols)

    return {
        "best_model_name": best_name,
        "best_pipeline": best_pipe,
        "metrics": {"logistic_regression": lr_metrics, "random_forest": rf_metrics},
        "feature_importances": importances,
        "scored_customers": df[
            [
                "customer_id",
                "company_name",
                "plan_tier",
                "region",
                "avg_monthly_mrr_usd",
                "sla_breaches",
                "avg_csat",
                "nps_score",
                "is_churned",
                "predicted_churn_prob",
                "churn_risk_tier",
            ]
        ],
    }


def train_employee_attrition_model(employees_df: pd.DataFrame) -> dict[str, object]:
    """Train Logistic Regression & Random Forest attrition models using 5-fold stratified CV."""
    df = employees_df.copy()
    num_cols = [
        "tenure_months",
        "annual_salary_usd",
        "utilization_pct",
        "performance_rating",
        "tickets_handled",
        "managed_accounts",
    ]
    cat_cols = ["department", "job_level", "region"]

    X = df[num_cols + cat_cols]
    y = df["attrition_flag"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    lr_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=5,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    lr_oof_probs = cross_val_predict(lr_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    rf_oof_probs = cross_val_predict(rf_pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    lr_metrics = _evaluate_binary_model(y, lr_oof_probs)
    rf_metrics = _evaluate_binary_model(y, rf_oof_probs)

    best_name = "Logistic Regression" if lr_metrics["roc_auc"] >= rf_metrics["roc_auc"] else "Random Forest"
    best_probs = lr_oof_probs if best_name == "Logistic Regression" else rf_oof_probs

    rf_pipe.fit(X, y)
    df["predicted_attrition_prob"] = np.round(best_probs, 3)
    importances = _extract_feature_importances(rf_pipe, cat_cols, num_cols)

    return {
        "best_model_name": best_name,
        "metrics": {"logistic_regression": lr_metrics, "random_forest": rf_metrics},
        "feature_importances": importances,
        "scored_employees": df[
            [
                "employee_id",
                "department",
                "job_title",
                "job_level",
                "utilization_pct",
                "performance_rating",
                "attrition_flag",
                "predicted_attrition_prob",
            ]
        ],
    }
