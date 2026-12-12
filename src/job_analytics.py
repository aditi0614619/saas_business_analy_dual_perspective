"""Job-level & workforce Business Analytics + cross-level company impact analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

JOB_LEVEL_ORDER = {"Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4}


def compute_workforce_kpis(
    employees_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
) -> dict[str, float]:
    """Compute executive job/workforce-level KPIs and efficiency ratios."""
    tx_2025 = transactions_df[transactions_df["billing_month"].str.startswith("2025")]
    annual_rev_2025 = float(tx_2025["net_revenue_usd"].sum())

    headcount = int(len(employees_df))
    total_payroll = float(employees_df["annual_salary_usd"].sum())
    rev_per_employee = (annual_rev_2025 / headcount) if headcount > 0 else 0.0
    rev_to_payroll = (annual_rev_2025 / total_payroll) if total_payroll > 0 else 0.0

    sales_df = employees_df[employees_df["department"] == "Sales"]
    avg_quota_attainment = float(sales_df["quota_attainment_pct"].mean()) if len(sales_df) > 0 else 0.0

    sla_breach_rate = float(tickets_df["sla_breached"].mean() * 100.0) if len(tickets_df) > 0 else 0.0
    avg_csat = float(tickets_df["csat_score"].mean()) if len(tickets_df) > 0 else 0.0

    return {
        "total_headcount": headcount,
        "total_annual_payroll_usd": round(total_payroll, 2),
        "annual_revenue_2025_usd": round(annual_rev_2025, 2),
        "revenue_per_employee_usd": round(rev_per_employee, 2),
        "revenue_to_payroll_ratio": round(rev_to_payroll, 2),
        "avg_utilization_pct": round(float(employees_df["utilization_pct"].mean()), 1),
        "overloaded_staff_pct": round(float((employees_df["utilization_pct"] > 90.0).mean() * 100.0), 1),
        "employee_attrition_rate_pct": round(float(employees_df["attrition_flag"].mean() * 100.0), 2),
        "avg_sales_quota_attainment_pct": round(avg_quota_attainment, 1),
        "support_sla_breach_rate_pct": round(sla_breach_rate, 2),
        "support_avg_csat": round(avg_csat, 2),
    }


def department_job_level_summary(employees_df: pd.DataFrame) -> pd.DataFrame:
    """Break down workforce metrics by department and job level (Junior -> Lead)."""
    summary = (
        employees_df.groupby(["department", "job_level"], as_index=False)
        .agg(
            headcount=("employee_id", "count"),
            avg_salary_usd=("annual_salary_usd", "mean"),
            total_payroll_usd=("annual_salary_usd", "sum"),
            avg_tenure_months=("tenure_months", "mean"),
            avg_utilization_pct=("utilization_pct", "mean"),
            avg_performance=("performance_rating", "mean"),
            attrition_rate_pct=("attrition_flag", lambda s: round(float(s.mean() * 100.0), 2)),
        )
    )
    summary["_lvl_order"] = summary["job_level"].map(JOB_LEVEL_ORDER).fillna(99)
    summary = summary.sort_values(["department", "_lvl_order"]).drop(columns=["_lvl_order"]).reset_index(drop=True)
    for col in ("avg_salary_usd", "total_payroll_usd", "avg_tenure_months", "avg_utilization_pct", "avg_performance"):
        summary[col] = summary[col].round(2)
    return summary


def sales_productivity_by_job_level(employees_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze Sales quota attainment and revenue per salary dollar by job level."""
    sales = employees_df[employees_df["department"] == "Sales"].copy()
    if sales.empty:
        return pd.DataFrame()

    summary = (
        sales.groupby("job_level", as_index=False)
        .agg(
            sales_reps=("employee_id", "count"),
            avg_salary_usd=("annual_salary_usd", "mean"),
            avg_quota_usd=("quota_usd", "mean"),
            avg_attained_revenue_usd=("attained_revenue_usd", "mean"),
            avg_quota_attainment_pct=("quota_attainment_pct", "mean"),
            pct_hitting_quota=("quota_attainment_pct", lambda s: round(float((s >= 100.0).mean() * 100.0), 1)),
            managed_churn_rate_pct=("managed_churn_rate", "mean"),
        )
    )
    summary["revenue_per_salary_dollar"] = (
        summary["avg_attained_revenue_usd"] / summary["avg_salary_usd"]
    ).round(2)
    summary["_lvl_order"] = summary["job_level"].map(JOB_LEVEL_ORDER).fillna(99)
    summary = summary.sort_values("_lvl_order").drop(columns=["_lvl_order"]).reset_index(drop=True)
    for col in (
        "avg_salary_usd",
        "avg_quota_usd",
        "avg_attained_revenue_usd",
        "avg_quota_attainment_pct",
        "managed_churn_rate_pct",
    ):
        summary[col] = summary[col].round(2)
    return summary


def support_sla_by_job_level(tickets_df: pd.DataFrame, employees_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate support SLA breach rate, resolution speed, and CSAT by rep job level & workload."""
    merged = tickets_df.merge(
        employees_df[["employee_id", "job_level", "utilization_band"]],
        left_on="assigned_employee_id",
        right_on="employee_id",
        how="left",
    )
    summary = (
        merged.groupby(["job_level", "utilization_band"], as_index=False)
        .agg(
            tickets_handled=("ticket_id", "count"),
            avg_first_response_hrs=("first_response_hours", "mean"),
            avg_resolution_hrs=("resolution_hours", "mean"),
            sla_breach_rate_pct=("sla_breached", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_csat=("csat_score", "mean"),
        )
    )
    summary["_lvl_order"] = summary["job_level"].map(JOB_LEVEL_ORDER).fillna(99)
    summary = summary.sort_values(["_lvl_order", "utilization_band"]).drop(columns=["_lvl_order"]).reset_index(drop=True)
    for col in ("avg_first_response_hrs", "avg_resolution_hrs", "avg_csat"):
        summary[col] = summary[col].round(2)
    return summary


def cross_perspective_impact_analysis(
    customers_df: pd.DataFrame,
    employees_df: pd.DataFrame,
) -> dict[str, object]:
    """Quantify how job-level execution (SLA breaches, rep performance, burnout) impacts company KPIs."""
    # 1. SLA breach buckets -> company churn & LTV
    cust = customers_df.copy()
    cust["sla_bucket"] = np.where(
        cust["sla_breaches"] == 0,
        "0 Breaches",
        np.where(cust["sla_breaches"] == 1, "1 Breach", "2+ Breaches"),
    )
    sla_to_churn = (
        cust.groupby("sla_bucket", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=("is_churned", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_csat=("avg_csat", "mean"),
            avg_ltv_usd=("lifetime_gross_profit_usd", "mean"),
        )
    )
    sla_to_churn["avg_csat"] = sla_to_churn["avg_csat"].round(2)
    sla_to_churn["avg_ltv_usd"] = sla_to_churn["avg_ltv_usd"].round(2)

    # Statistical Test A: Chi-square test of SLA breaches (0 vs >=1) on customer churn
    has_breach = cust["sla_breaches"] > 0
    ct_sla = pd.crosstab(has_breach, cust["is_churned"])
    chi2_sla, p_sla, _, _ = stats.chi2_contingency(ct_sla)
    churn_no_breach = float(cust.loc[~has_breach, "is_churned"].mean() * 100.0)
    churn_with_breach = float(cust.loc[has_breach, "is_churned"].mean() * 100.0)

    # Statistical Test B: Chi-square test of employee overload (>90% utilization) on attrition
    overloaded = employees_df["utilization_pct"] > 90.0
    ct_attr = pd.crosstab(overloaded, employees_df["attrition_flag"])
    chi2_attr, p_attr, _, _ = stats.chi2_contingency(ct_attr)
    attr_normal = float(employees_df.loc[~overloaded, "attrition_flag"].mean() * 100.0)
    attr_overloaded = float(employees_df.loc[overloaded, "attrition_flag"].mean() * 100.0)

    # Statistical Test C: Correlation between account owner performance rating and managed churn
    mgr_df = employees_df[employees_df["managed_accounts"] >= 3]
    if len(mgr_df) >= 5:
        corr_r, corr_p = stats.pearsonr(mgr_df["performance_rating"], mgr_df["managed_churn_rate"])
    else:
        corr_r, corr_p = 0.0, 1.0

    return {
        "sla_to_churn_table": sla_to_churn,
        "hypothesis_tests": {
            "sla_breach_vs_churn": {
                "churn_0_breaches_pct": round(churn_no_breach, 2),
                "churn_with_breaches_pct": round(churn_with_breach, 2),
                "chi2_stat": round(float(chi2_sla), 3),
                "p_value": float(p_sla),
                "significant_at_0_05": bool(p_sla < 0.05),
            },
            "overload_vs_attrition": {
                "attrition_under_90pct_util": round(attr_normal, 2),
                "attrition_over_90pct_util": round(attr_overloaded, 2),
                "chi2_stat": round(float(chi2_attr), 3),
                "p_value": float(p_attr),
                "significant_at_0_05": bool(p_attr < 0.05),
            },
            "owner_perf_vs_managed_churn": {
                "pearson_r": round(float(corr_r), 3),
                "p_value": float(corr_p),
                "significant_at_0_05": bool(corr_p < 0.05),
            },
        },
    }
