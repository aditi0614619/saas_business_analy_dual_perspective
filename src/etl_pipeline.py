"""ETL pipeline: cleans raw datasets, engineers business features, and loads SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SQLITE_DB_PATH

REGION_NORMALIZATION = {
    "north america": "North America",
    "europe": "Europe",
    "apac": "APAC",
    "latam": "LATAM",
}

PLAN_NORMALIZATION = {
    "starter": "Starter",
    "growth": "Growth",
    "enterprise": "Enterprise",
}


def _clean_employees(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["region"] = (
        out["region"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(REGION_NORMALIZATION)
        .fillna(out["region"].astype(str).str.strip())
    )
    out["department"] = out["department"].astype(str).str.strip()
    out["job_level"] = out["job_level"].astype(str).str.strip()
    out["hire_date"] = pd.to_datetime(out["hire_date"]).dt.date.astype(str)

    # Feature engineering: effective hourly cost, utilization band, quota attainment
    out["hourly_cost_usd"] = (out["annual_salary_usd"] / (out["monthly_capacity_hours"] * 12.0)).round(2)
    out["utilization_band"] = pd.cut(
        out["utilization_pct"],
        bins=[0, 75, 90, 200],
        labels=["Underutilized (<75%)", "Optimal (75-90%)", "Overloaded (>90%)"],
    ).astype(str)
    out["quota_attainment_pct"] = np.where(
        out["quota_usd"].notna() & (out["quota_usd"] > 0),
        (out["attained_revenue_usd"] / out["quota_usd"] * 100.0).round(2),
        np.nan,
    )
    return out


def _clean_customers(df: pd.DataFrame, transactions_df: pd.DataFrame, tickets_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["region"] = (
        out["region"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(REGION_NORMALIZATION)
        .fillna(out["region"].astype(str).str.strip())
    )
    out["plan_tier"] = (
        out["plan_tier"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(PLAN_NORMALIZATION)
        .fillna(out["plan_tier"].astype(str).str.strip())
    )
    # Impute missing NPS with plan_tier median
    out["nps_score"] = out["nps_score"].fillna(out.groupby("plan_tier")["nps_score"].transform("median")).round(0)
    out["signup_month"] = pd.to_datetime(out["signup_date"]).dt.to_period("M").astype(str)

    # Customer lifetime & revenue summary
    tx_agg = (
        transactions_df.groupby("customer_id")
        .agg(
            active_months=("billing_month", "nunique"),
            lifetime_revenue_usd=("net_revenue_usd", "sum"),
            lifetime_cogs_usd=("cogs_usd", "sum"),
            avg_monthly_mrr_usd=("mrr_usd", "mean"),
            total_expansion_usd=("expansion_mrr_usd", "sum"),
            failed_payments=("payment_status", lambda s: int((s == "Failed").sum())),
        )
        .reset_index()
    )
    tkt_agg = (
        tickets_df.groupby("customer_id")
        .agg(
            total_tickets=("ticket_id", "count"),
            sla_breaches=("sla_breached", "sum"),
            avg_resolution_hours=("resolution_hours", "mean"),
            avg_csat=("csat_score", "mean"),
        )
        .reset_index()
    )

    out = out.merge(tx_agg, on="customer_id", how="left").merge(tkt_agg, on="customer_id", how="left")
    for col in ("active_months", "total_tickets", "sla_breaches", "failed_payments"):
        out[col] = out[col].fillna(0).astype(int)
    for col in ("lifetime_revenue_usd", "lifetime_cogs_usd", "avg_monthly_mrr_usd", "total_expansion_usd"):
        out[col] = out[col].fillna(0.0).round(2)
    out["avg_resolution_hours"] = out["avg_resolution_hours"].fillna(0.0).round(2)
    out["avg_csat"] = out["avg_csat"].fillna(out["avg_csat"].median() if out["avg_csat"].notna().any() else 4.2).round(2)
    out["lifetime_gross_profit_usd"] = (out["lifetime_revenue_usd"] - out["lifetime_cogs_usd"]).round(2)
    out["ltv_to_cac_ratio"] = np.where(
        out["acquisition_cost_usd"] > 0,
        (out["lifetime_gross_profit_usd"] / out["acquisition_cost_usd"]).round(2),
        0.0,
    )
    return out


def _clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["plan_tier"] = (
        out["plan_tier"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(PLAN_NORMALIZATION)
        .fillna(out["plan_tier"].astype(str).str.strip())
    )
    out["gross_profit_usd"] = (out["net_revenue_usd"] - out["cogs_usd"]).round(2)
    out["gross_margin_pct"] = np.where(
        out["net_revenue_usd"] > 0,
        (out["gross_profit_usd"] / out["net_revenue_usd"] * 100.0).round(2),
        0.0,
    )
    return out


def _clean_tickets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Impute missing CSAT with priority-level median
    out["csat_score"] = (
        out["csat_score"]
        .fillna(out.groupby("priority")["csat_score"].transform("median"))
        .round(0)
        .astype(int)
    )
    out["created_month"] = pd.to_datetime(out["created_date"]).dt.to_period("M").astype(str)
    return out


def run_etl(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Execute end-to-end cleaning, feature engineering, CSV export, and SQLite loading."""
    r_dir = raw_dir or RAW_DATA_DIR
    p_dir = processed_dir or PROCESSED_DATA_DIR
    sqlite_path = db_path or SQLITE_DB_PATH
    p_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    emp_raw = pd.read_csv(r_dir / "employees_jobs.csv")
    cust_raw = pd.read_csv(r_dir / "customers.csv")
    tx_raw = pd.read_csv(r_dir / "company_transactions.csv")
    tkt_raw = pd.read_csv(r_dir / "support_tickets.csv")

    tx_clean = _clean_transactions(tx_raw)
    tkt_clean = _clean_tickets(tkt_raw)
    emp_clean = _clean_employees(emp_raw)
    cust_clean = _clean_customers(cust_raw, tx_clean, tkt_clean)

    # Enrich employees with ticket volume & SLA performance where applicable
    emp_tkt = (
        tkt_clean.groupby("assigned_employee_id")
        .agg(
            tickets_handled=("ticket_id", "count"),
            emp_sla_breach_rate=("sla_breached", "mean"),
            emp_avg_csat=("csat_score", "mean"),
        )
        .reset_index()
        .rename(columns={"assigned_employee_id": "employee_id"})
    )
    emp_clean = emp_clean.merge(emp_tkt, on="employee_id", how="left")
    emp_clean["tickets_handled"] = emp_clean["tickets_handled"].fillna(0).astype(int)
    emp_clean["emp_sla_breach_rate"] = (emp_clean["emp_sla_breach_rate"] * 100.0).round(2)
    emp_clean["emp_avg_csat"] = emp_clean["emp_avg_csat"].round(2)

    # Enrich employees with managed customers count & churn rate
    emp_cust = (
        cust_clean.groupby("account_manager_id")
        .agg(
            managed_accounts=("customer_id", "count"),
            managed_churn_rate=("is_churned", "mean"),
            managed_ltv_usd=("lifetime_revenue_usd", "sum"),
        )
        .reset_index()
        .rename(columns={"account_manager_id": "employee_id"})
    )
    emp_clean = emp_clean.merge(emp_cust, on="employee_id", how="left")
    emp_clean["managed_accounts"] = emp_clean["managed_accounts"].fillna(0).astype(int)
    emp_clean["managed_churn_rate"] = (emp_clean["managed_churn_rate"] * 100.0).round(2)
    emp_clean["managed_ltv_usd"] = emp_clean["managed_ltv_usd"].fillna(0.0).round(2)

    emp_clean.to_csv(p_dir / "employees_jobs_clean.csv", index=False)
    cust_clean.to_csv(p_dir / "customers_clean.csv", index=False)
    tx_clean.to_csv(p_dir / "transactions_clean.csv", index=False)
    tkt_clean.to_csv(p_dir / "support_tickets_clean.csv", index=False)

    with sqlite3.connect(sqlite_path) as conn:
        emp_clean.to_sql("employees_jobs", conn, if_exists="replace", index=False)
        cust_clean.to_sql("customers", conn, if_exists="replace", index=False)
        tx_clean.to_sql("company_transactions", conn, if_exists="replace", index=False)
        tkt_clean.to_sql("support_tickets", conn, if_exists="replace", index=False)

    return {
        "employees": emp_clean,
        "customers": cust_clean,
        "transactions": tx_clean,
        "tickets": tkt_clean,
    }


if __name__ == "__main__":
    tables = run_etl()
    for name, df in tables.items():
        print(f"Processed {name}: {df.shape[0]} rows x {df.shape[1]} cols")
