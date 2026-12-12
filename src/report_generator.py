"""End-to-end pipeline runner & automated Executive Summary report generator."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.company_analytics import (
    build_cohort_retention_matrix,
    compute_company_kpis,
    monthly_revenue_trend,
    segment_customer_health,
    segment_unit_economics,
)
from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR, SQLITE_DB_PATH
from src.data_generator import generate_all_raw_datasets
from src.etl_pipeline import run_etl
from src.job_analytics import (
    compute_workforce_kpis,
    cross_perspective_impact_analysis,
    department_job_level_summary,
    sales_productivity_by_job_level,
    support_sla_by_job_level,
)
from src.predictive_models import train_customer_churn_models, train_employee_attrition_model
from src.visualizations import generate_all_charts


def run_full_pipeline(regenerate_raw: bool = False) -> dict[str, object]:
    """Execute data generation (if needed), ETL, analytics, ML models, charts, and report."""
    if regenerate_raw or not (RAW_DATA_DIR / "customers.csv").exists():
        generate_all_raw_datasets()

    tables = run_etl()
    employees_df = tables["employees"]
    customers_df = tables["customers"]
    transactions_df = tables["transactions"]
    tickets_df = tables["tickets"]

    # Company-level analytics
    company_kpis = compute_company_kpis(customers_df, transactions_df)
    monthly_df = monthly_revenue_trend(transactions_df)
    plan_econ_df = segment_unit_economics(customers_df, "plan_tier")
    channel_econ_df = segment_unit_economics(customers_df, "acquisition_channel")
    region_econ_df = segment_unit_economics(customers_df, "region")
    cohort_df = build_cohort_retention_matrix(customers_df, transactions_df)
    health_segments_df = segment_customer_health(customers_df)

    # Job-level & cross-perspective analytics
    workforce_kpis = compute_workforce_kpis(employees_df, transactions_df, tickets_df)
    dept_job_df = department_job_level_summary(employees_df)
    sales_job_df = sales_productivity_by_job_level(employees_df)
    support_sla_df = support_sla_by_job_level(tickets_df, employees_df)
    cross_impact = cross_perspective_impact_analysis(customers_df, employees_df)

    # Predictive models
    churn_ml = train_customer_churn_models(customers_df, employees_df)
    attrition_ml = train_employee_attrition_model(employees_df)

    # Save scored tables for downstream inspection / BI
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    churn_ml["scored_customers"].to_csv(PROCESSED_DATA_DIR / "scored_customer_churn_risk.csv", index=False)
    attrition_ml["scored_employees"].to_csv(PROCESSED_DATA_DIR / "scored_employee_attrition_risk.csv", index=False)

    # Generate visual charts
    chart_paths = generate_all_charts(
        monthly_df=monthly_df,
        channel_econ_df=channel_econ_df,
        cohort_df=cohort_df,
        dept_job_df=dept_job_df,
        sales_job_df=sales_job_df,
        support_sla_df=support_sla_df,
        sla_to_churn_df=cross_impact["sla_to_churn_table"],
        churn_importances_df=churn_ml["feature_importances"],
        output_dir=FIGURES_DIR,
    )

    # Build Executive Summary Markdown
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    hyp = cross_impact["hypothesis_tests"]
    sla_test = hyp["sla_breach_vs_churn"]
    attr_test = hyp["overload_vs_attrition"]
    best_churn_metrics = churn_ml["metrics"][
        "random_forest" if churn_ml["best_model_name"] == "Random Forest" else "logistic_regression"
    ]
    best_attr_metrics = attrition_ml["metrics"][
        "logistic_regression" if attrition_ml["best_model_name"] == "Logistic Regression" else "random_forest"
    ]

    high_risk_accounts = int((churn_ml["scored_customers"]["churn_risk_tier"] == "High Risk").sum())
    high_risk_mrr = float(
        churn_ml["scored_customers"].loc[
            churn_ml["scored_customers"]["churn_risk_tier"] == "High Risk", "avg_monthly_mrr_usd"
        ].sum()
    )

    md_lines = [
        "# Executive Business Analytics Report: NovaPulse Cloud Inc.",
        "",
        "This report synthesizes **Company-Level** financial/customer health and **Job-Level** workforce execution into unified strategic recommendations.",
        "",
        "## 1. Company-Level Financial & Customer KPIs",
        f"- **Latest Month ({company_kpis['latest_month']}) MRR / ARR**: `${company_kpis['latest_mrr_usd']:,.2f}` MRR (`${company_kpis['latest_arr_usd']:,.2f}` ARR)",
        f"- **24-Month Cumulative Net Revenue**: `${company_kpis['total_net_revenue_usd']:,.2f}` (Gross Margin: **{company_kpis['gross_margin_pct']}%**)",
        f"- **12-Month Net Revenue Retention (NRR)**: **{company_kpis['nrr_12m_pct']}%**",
        f"- **Customer Churn Rate**: **{company_kpis['customer_churn_rate_pct']}%** | Avg NPS: **{company_kpis['avg_nps_score']}**",
        f"- **Unit Economics**: Avg CAC `${company_kpis['avg_cac_usd']:,.2f}` vs. Avg LTV `${company_kpis['avg_ltv_usd']:,.2f}` (**{company_kpis['ltv_to_cac_ratio']}x LTV:CAC**)",
        "",
        "### Plan Tier Breakdown",
        plan_econ_df.to_markdown(index=False, floatfmt=",.2f"),
        "",
        "### Acquisition Channel Efficiency",
        channel_econ_df.to_markdown(index=False, floatfmt=",.2f"),
        "",
        "## 2. Job-Level Workforce & Operational Perspective",
        f"- **Total Headcount**: {workforce_kpis['total_headcount']} employees | Total Annual Payroll: `${workforce_kpis['total_annual_payroll_usd']:,.2f}`",
        f"- **2025 Revenue per Employee**: `${workforce_kpis['revenue_per_employee_usd']:,.2f}` (Revenue-to-Payroll Ratio: **{workforce_kpis['revenue_to_payroll_ratio']}x**)",
        f"- **Workforce Utilization**: Avg **{workforce_kpis['avg_utilization_pct']}%** | Overloaded (>90%): **{workforce_kpis['overloaded_staff_pct']}%** of staff",
        f"- **Employee Attrition Rate**: **{workforce_kpis['employee_attrition_rate_pct']}%**",
        f"- **Sales Quota Attainment (Avg)**: **{workforce_kpis['avg_sales_quota_attainment_pct']}%**",
        f"- **Support SLA Breach Rate**: **{workforce_kpis['support_sla_breach_rate_pct']}%** | Avg CSAT: **{workforce_kpis['support_avg_csat']} / 5.0**",
        "",
        "### Sales Productivity by Job Level",
        sales_job_df.to_markdown(index=False, floatfmt=",.2f"),
        "",
        "## 3. Cross-Perspective Impact & Statistical Validation",
        f"- **Support SLA Breaches Drive Customer Churn**: Customers with 0 SLA breaches churn at **{sla_test['churn_0_breaches_pct']}%**, whereas customers with >=1 SLA breach churn at **{sla_test['churn_with_breaches_pct']}%** (`chi2={sla_test['chi2_stat']}`, `p={sla_test['p_value']:.2e}`).",
        f"- **Workforce Overload Drives Attrition**: Employees above 90% utilization have an attrition rate of **{attr_test['attrition_over_90pct_util']}%** vs. **{attr_test['attrition_under_90pct_util']}%** under 90% (`chi2={attr_test['chi2_stat']}`, `p={attr_test['p_value']:.2e}`).",
        "",
        "## 4. Predictive Modeling Summary (Intermediate ML)",
        f"- **Customer Churn Model ({churn_ml['best_model_name']})**: ROC-AUC **{best_churn_metrics['roc_auc']}**, Recall **{best_churn_metrics['recall']}**, F1 **{best_churn_metrics['f1']}**.",
        f"- **Immediate Actionable Pipeline**: **{high_risk_accounts}** accounts flagged as **High Risk** representing **`${high_risk_mrr:,.2f}`/month** in exposed MRR.",
        f"- **Employee Attrition Model ({attrition_ml['best_model_name']})**: ROC-AUC **{best_attr_metrics['roc_auc']}**, F1 **{best_attr_metrics['f1']}**.",
        "",
        "## 5. Strategic Recommendations",
        "1. **Rebalance Support & CS Capacity**: Shift workload off overloaded (>90% utilization) Junior/Mid Support reps to cut SLA breaches—reducing SLA breaches directly protects customer retention.",
        "2. **Optimize Marketing Spend by LTV:CAC**: Reallocate acquisition budget toward top-LTV:CAC channels (`Organic Search` & `Partner Referral`) while tightening Paid Ads qualification.",
        "3. **Enable Junior Sales & Standardize Annual Contracts**: Pair Junior SDRs with Senior/Lead mentors and incentivize 12-month contracts on Growth/Starter plans where monthly churn is highest.",
        "4. **Deploy Churn Playbook on High-Risk Accounts**: Trigger proactive CSM outreach for accounts with >=2 SLA breaches or predicted churn probability >=0.65.",
        "",
    ]

    report_path = REPORTS_DIR / "executive_summary.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    metrics_payload = {
        "company_kpis": company_kpis,
        "workforce_kpis": workforce_kpis,
        "hypothesis_tests": hyp,
        "churn_model_metrics": churn_ml["metrics"],
        "attrition_model_metrics": attrition_ml["metrics"],
        "charts": [str(p) for p in chart_paths],
    }
    metrics_path = REPORTS_DIR / "metrics_summary.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Quick sanity check on SQLite tables
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        db_tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()

    return {
        "company_kpis": company_kpis,
        "workforce_kpis": workforce_kpis,
        "report_path": report_path,
        "metrics_path": metrics_path,
        "chart_paths": chart_paths,
        "sqlite_tables": db_tables,
    }


if __name__ == "__main__":
    result = run_full_pipeline(regenerate_raw=False)
    print("=== PIPELINE COMPLETE ===")
    print("SQLite tables:", result["sqlite_tables"])
    print("Company KPIs:", result["company_kpis"])
    print("Workforce KPIs:", result["workforce_kpis"])
    print(f"Report saved: {result['report_path']}")
    print(f"Charts generated: {len(result['chart_paths'])}")
