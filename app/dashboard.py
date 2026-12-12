"""Interactive Business Analytics Dashboard (Company & Job Perspectives)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.company_analytics import (  # noqa: E402
    build_cohort_retention_matrix,
    compute_company_kpis,
    monthly_revenue_trend,
    segment_customer_health,
    segment_unit_economics,
)
from src.config import PROCESSED_DATA_DIR  # noqa: E402
from src.job_analytics import (  # noqa: E402
    compute_workforce_kpis,
    cross_perspective_impact_analysis,
    department_job_level_summary,
    sales_productivity_by_job_level,
    support_sla_by_job_level,
)
from src.report_generator import run_full_pipeline  # noqa: E402

st.set_page_config(
    page_title="NovaPulse Business Analytics | Company & Job Perspectives",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    if not (PROCESSED_DATA_DIR / "customers_clean.csv").exists():
        run_full_pipeline(regenerate_raw=False)

    return {
        "employees": pd.read_csv(PROCESSED_DATA_DIR / "employees_jobs_clean.csv"),
        "customers": pd.read_csv(PROCESSED_DATA_DIR / "customers_clean.csv"),
        "transactions": pd.read_csv(PROCESSED_DATA_DIR / "transactions_clean.csv"),
        "tickets": pd.read_csv(PROCESSED_DATA_DIR / "support_tickets_clean.csv"),
        "churn_scored": pd.read_csv(PROCESSED_DATA_DIR / "scored_customer_churn_risk.csv"),
        "attrition_scored": pd.read_csv(PROCESSED_DATA_DIR / "scored_employee_attrition_risk.csv"),
    }


data = load_data()
employees_df = data["employees"]
customers_df = data["customers"]
transactions_df = data["transactions"]
tickets_df = data["tickets"]

st.title("📊 NovaPulse Cloud Inc. — Business Analytics Dashboard")
st.caption("Dual-Perspective Analytics: **Company Financial & Customer Health** + **Job-Level Workforce Execution**")

# Sidebar Filters
st.sidebar.header("Global Filters")
selected_regions = st.sidebar.multiselect(
    "Region",
    options=sorted(customers_df["region"].unique()),
    default=sorted(customers_df["region"].unique()),
)
selected_tiers = st.sidebar.multiselect(
    "Plan Tier",
    options=["Starter", "Growth", "Enterprise"],
    default=["Starter", "Growth", "Enterprise"],
)

filtered_cust = customers_df[
    customers_df["region"].isin(selected_regions) & customers_df["plan_tier"].isin(selected_tiers)
]
filtered_tx = transactions_df[transactions_df["customer_id"].isin(filtered_cust["customer_id"])]
filtered_emp = employees_df[employees_df["region"].isin(selected_regions)]
filtered_tkt = tickets_df[tickets_df["customer_id"].isin(filtered_cust["customer_id"])]

tab_company, tab_job, tab_cross = st.tabs(
    ["🏢 Company Perspective", "👔 Job & Workforce Perspective", "🔗 Cross-Perspective & ML Risk"]
)

with tab_company:
    kpis = compute_company_kpis(filtered_cust, filtered_tx)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest MRR", f"${kpis['latest_mrr_usd']:,.0f}", f"{kpis['mrr_growth_since_start_pct']}% vs start")
    c2.metric("Annualized ARR", f"${kpis['latest_arr_usd']:,.0f}")
    c3.metric("Gross Margin", f"{kpis['gross_margin_pct']}%")
    c4.metric("12M NRR", f"{kpis['nrr_12m_pct']}%")
    c5.metric("LTV : CAC", f"{kpis['ltv_to_cac_ratio']}x", f"Churn {kpis['customer_churn_rate_pct']}%")

    monthly = monthly_revenue_trend(filtered_tx)
    fig_rev = go.Figure()
    fig_rev.add_trace(go.Bar(x=monthly["billing_month"], y=monthly["net_revenue_usd"], name="Net Revenue ($)"))
    fig_rev.add_trace(
        go.Scatter(x=monthly["billing_month"], y=monthly["mrr_usd"], name="MRR ($)", mode="lines+markers")
    )
    fig_rev.update_layout(title="Monthly Net Revenue & MRR Trajectory", xaxis_title="Month", yaxis_title="USD")
    st.plotly_chart(fig_rev, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        plan_econ = segment_unit_economics(filtered_cust, "plan_tier")
        st.subheader("Unit Economics by Plan Tier")
        st.dataframe(plan_econ, width="stretch", hide_index=True)
    with col_b:
        chan_econ = segment_unit_economics(filtered_cust, "acquisition_channel")
        fig_chan = px.bar(
            chan_econ,
            x="acquisition_channel",
            y="ltv_to_cac_ratio",
            color="churn_rate_pct",
            title="LTV:CAC Ratio & Churn by Acquisition Channel",
        )
        st.plotly_chart(fig_chan, width="stretch")

    st.subheader("Customer Health & RFM Segments")
    st.dataframe(segment_customer_health(filtered_cust), width="stretch", hide_index=True)

    st.subheader("Monthly Cohort Retention (%)")
    cohort = build_cohort_retention_matrix(filtered_cust, filtered_tx).tail(12)
    fig_coh = px.imshow(cohort, text_auto=True, aspect="auto", color_continuous_scale="YlGnBu")
    st.plotly_chart(fig_coh, width="stretch")

with tab_job:
    wkpis = compute_workforce_kpis(filtered_emp, filtered_tx, filtered_tkt)
    j1, j2, j3, j4, j5 = st.columns(5)
    j1.metric("Headcount", f"{wkpis['total_headcount']}")
    j2.metric("Revenue / Employee", f"${wkpis['revenue_per_employee_usd']:,.0f}")
    j3.metric("Avg Utilization", f"{wkpis['avg_utilization_pct']}%", f"{wkpis['overloaded_staff_pct']}% overloaded")
    j4.metric("Employee Attrition", f"{wkpis['employee_attrition_rate_pct']}%")
    j5.metric("Support SLA Breach", f"{wkpis['support_sla_breach_rate_pct']}%", f"CSAT {wkpis['support_avg_csat']}/5")

    dept_job = department_job_level_summary(filtered_emp)
    col_j1, col_j2 = st.columns(2)
    with col_j1:
        fig_util = px.bar(
            dept_job,
            x="department",
            y="avg_utilization_pct",
            color="job_level",
            barmode="group",
            title="Average Utilization (%) by Department & Job Level",
        )
        st.plotly_chart(fig_util, width="stretch")
    with col_j2:
        fig_attr = px.bar(
            dept_job,
            x="department",
            y="attrition_rate_pct",
            color="job_level",
            barmode="group",
            title="Attrition Rate (%) by Department & Job Level",
        )
        st.plotly_chart(fig_attr, width="stretch")

    st.subheader("Sales Quota Attainment by Job Level")
    st.dataframe(sales_productivity_by_job_level(filtered_emp), width="stretch", hide_index=True)

    st.subheader("Support Operations SLA & CSAT by Rep Level & Workload Band")
    st.dataframe(support_sla_by_job_level(filtered_tkt, filtered_emp), width="stretch", hide_index=True)

with tab_cross:
    impact = cross_perspective_impact_analysis(filtered_cust, filtered_emp)
    st.subheader("How Job-Level Support SLA Breaches Drive Company Churn")
    col_c1, col_c2 = st.columns([1.1, 1.4])
    with col_c1:
        st.dataframe(impact["sla_to_churn_table"], width="stretch", hide_index=True)
        st.json(impact["hypothesis_tests"])
    with col_c2:
        fig_sla = px.bar(
            impact["sla_to_churn_table"],
            x="sla_bucket",
            y="churn_rate_pct",
            color="avg_csat",
            title="Customer Churn Rate (%) vs. Support SLA Breaches",
        )
        st.plotly_chart(fig_sla, width="stretch")

    st.subheader("ML-Scored High-Risk Customer Accounts")
    risk_filter = st.selectbox("Risk Tier Filter", ["High Risk", "Medium Risk", "Low Risk", "All"])
    churn_view = data["churn_scored"]
    if risk_filter != "All":
        churn_view = churn_view[churn_view["churn_risk_tier"] == risk_filter]
    st.dataframe(
        churn_view.sort_values("predicted_churn_prob", ascending=False).head(50),
        width="stretch",
        hide_index=True,
    )
