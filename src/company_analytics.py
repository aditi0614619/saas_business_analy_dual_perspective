"""Company-level Business Analytics: KPIs, unit economics, cohorts, and segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_company_kpis(customers_df: pd.DataFrame, transactions_df: pd.DataFrame) -> dict[str, float]:
    """Compute executive company-level SaaS & financial KPIs."""
    tx_sorted = transactions_df.sort_values("billing_month")
    latest_month = tx_sorted["billing_month"].max()
    first_month = tx_sorted["billing_month"].min()

    latest_mrr = float(tx_sorted.loc[tx_sorted["billing_month"] == latest_month, "mrr_usd"].sum())
    first_mrr = float(tx_sorted.loc[tx_sorted["billing_month"] == first_month, "mrr_usd"].sum())

    total_net_revenue = float(tx_sorted["net_revenue_usd"].sum())
    total_gross_profit = float(tx_sorted["gross_profit_usd"].sum())
    gross_margin_pct = (total_gross_profit / total_net_revenue * 100.0) if total_net_revenue > 0 else 0.0

    # Net Revenue Retention (compare active cohort from 12 months earlier vs latest month)
    periods = sorted(tx_sorted["billing_month"].unique())
    if len(periods) >= 13:
        base_period = periods[-13]
        base_cohort_ids = set(tx_sorted.loc[tx_sorted["billing_month"] == base_period, "customer_id"])
        base_mrr = float(tx_sorted.loc[tx_sorted["billing_month"] == base_period, "mrr_usd"].sum())
        retained_mrr = float(
            tx_sorted.loc[
                (tx_sorted["billing_month"] == latest_month) & (tx_sorted["customer_id"].isin(base_cohort_ids)),
                "mrr_usd",
            ].sum()
        )
        nrr_pct = (retained_mrr / base_mrr * 100.0) if base_mrr > 0 else 100.0
    else:
        nrr_pct = 100.0

    avg_cac = float(customers_df["acquisition_cost_usd"].mean())
    avg_ltv = float(customers_df["lifetime_gross_profit_usd"].mean())
    ltv_cac_ratio = (avg_ltv / avg_cac) if avg_cac > 0 else 0.0
    churn_rate_pct = float(customers_df["is_churned"].mean() * 100.0)
    avg_nps = float(customers_df["nps_score"].mean())

    return {
        "latest_month": latest_month,
        "total_customers": int(len(customers_df)),
        "active_customers_latest": int(
            tx_sorted.loc[tx_sorted["billing_month"] == latest_month, "customer_id"].nunique()
        ),
        "latest_mrr_usd": round(latest_mrr, 2),
        "latest_arr_usd": round(latest_mrr * 12.0, 2),
        "mrr_growth_since_start_pct": round(((latest_mrr - first_mrr) / first_mrr * 100.0) if first_mrr > 0 else 0.0, 2),
        "total_net_revenue_usd": round(total_net_revenue, 2),
        "total_gross_profit_usd": round(total_gross_profit, 2),
        "gross_margin_pct": round(gross_margin_pct, 2),
        "nrr_12m_pct": round(nrr_pct, 2),
        "customer_churn_rate_pct": round(churn_rate_pct, 2),
        "avg_cac_usd": round(avg_cac, 2),
        "avg_ltv_usd": round(avg_ltv, 2),
        "ltv_to_cac_ratio": round(ltv_cac_ratio, 2),
        "avg_nps_score": round(avg_nps, 1),
    }


def monthly_revenue_trend(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly MRR, net revenue, gross margin, expansion, and MoM growth."""
    monthly = (
        transactions_df.groupby("billing_month", as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            mrr_usd=("mrr_usd", "sum"),
            net_revenue_usd=("net_revenue_usd", "sum"),
            gross_profit_usd=("gross_profit_usd", "sum"),
            expansion_mrr_usd=("expansion_mrr_usd", "sum"),
            contraction_mrr_usd=("contraction_mrr_usd", "sum"),
        )
        .sort_values("billing_month")
        .reset_index(drop=True)
    )
    monthly["gross_margin_pct"] = (monthly["gross_profit_usd"] / monthly["net_revenue_usd"] * 100.0).round(2)
    monthly["mom_mrr_growth_pct"] = (monthly["mrr_usd"].pct_change() * 100.0).round(2)
    return monthly


def segment_unit_economics(customers_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Summarize unit economics (CAC, LTV, LTV:CAC, churn, ARPU) by a dimension column."""
    summary = (
        customers_df.groupby(group_col, as_index=False)
        .agg(
            customers=("customer_id", "count"),
            churned=("is_churned", "sum"),
            churn_rate_pct=("is_churned", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_mrr_usd=("avg_monthly_mrr_usd", "mean"),
            total_revenue_usd=("lifetime_revenue_usd", "sum"),
            avg_cac_usd=("acquisition_cost_usd", "mean"),
            avg_ltv_usd=("lifetime_gross_profit_usd", "mean"),
            avg_nps=("nps_score", "mean"),
        )
    )
    summary["ltv_to_cac_ratio"] = np.where(
        summary["avg_cac_usd"] > 0,
        (summary["avg_ltv_usd"] / summary["avg_cac_usd"]).round(2),
        0.0,
    )
    for col in ("avg_mrr_usd", "total_revenue_usd", "avg_cac_usd", "avg_ltv_usd", "avg_nps"):
        summary[col] = summary[col].round(2)
    return summary.sort_values("total_revenue_usd", ascending=False).reset_index(drop=True)


def build_cohort_retention_matrix(
    customers_df: pd.DataFrame, transactions_df: pd.DataFrame, max_months: int = 12
) -> pd.DataFrame:
    """Build a signup-month cohort retention matrix (%) over customer tenure months."""
    cust_signup = customers_df[["customer_id", "signup_month"]].copy()
    merged = transactions_df[["customer_id", "billing_month"]].drop_duplicates().merge(
        cust_signup, on="customer_id", how="inner"
    )
    s_period = pd.PeriodIndex(merged["signup_month"], freq="M")
    b_period = pd.PeriodIndex(merged["billing_month"], freq="M")
    merged["cohort_index"] = (b_period - s_period).map(lambda x: x.n)
    merged = merged[(merged["cohort_index"] >= 0) & (merged["cohort_index"] < max_months)]

    cohort_counts = (
        merged.groupby(["signup_month", "cohort_index"])["customer_id"]
        .nunique()
        .unstack(fill_value=np.nan)
    )
    if 0 not in cohort_counts.columns:
        return cohort_counts
    cohort_sizes = cohort_counts[0]
    retention = cohort_counts.divide(cohort_sizes, axis=0) * 100.0
    return retention.round(1)


def segment_customer_health(customers_df: pd.DataFrame) -> pd.DataFrame:
    """Create intermediate RFM/Health customer segments combining spend, tenure, and SLA experience."""
    df = customers_df.copy()
    spend_q = df["lifetime_revenue_usd"].quantile(0.65)
    tenure_q = df["active_months"].quantile(0.50)

    conditions = [
        (df["is_churned"] == 1),
        (df["sla_breaches"] >= 2) | (df["avg_csat"] < 3.4),
        (df["lifetime_revenue_usd"] >= spend_q) & (df["active_months"] >= tenure_q),
        (df["lifetime_revenue_usd"] >= spend_q),
    ]
    labels = ["Churned", "At Risk (Support/CSAT)", "Champions", "High-Value Growth"]
    df["health_segment"] = np.select(conditions, labels, default="Core Steady")

    summary = (
        df.groupby("health_segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            share_pct=("customer_id", lambda s: round(len(s) / len(df) * 100.0, 2)),
            total_revenue_usd=("lifetime_revenue_usd", "sum"),
            avg_mrr_usd=("avg_monthly_mrr_usd", "mean"),
            avg_sla_breaches=("sla_breaches", "mean"),
            avg_csat=("avg_csat", "mean"),
            avg_nps=("nps_score", "mean"),
        )
        .sort_values("total_revenue_usd", ascending=False)
        .reset_index(drop=True)
    )
    for col in ("total_revenue_usd", "avg_mrr_usd", "avg_sla_breaches", "avg_csat", "avg_nps"):
        summary[col] = summary[col].round(2)
    return summary
