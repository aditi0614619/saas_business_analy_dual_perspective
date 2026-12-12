"""End-to-end tests for Company-Level & Job-Level Business Analytics pipeline."""

from __future__ import annotations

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
from src.config import SQL_DIR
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


def test_end_to_end_pipeline_and_sqlite(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = proc_dir / "test_analytics.db"

    raw_paths = generate_all_raw_datasets(output_dir=raw_dir, seed=42)
    assert all(p.exists() for p in raw_paths.values())

    tables = run_etl(raw_dir=raw_dir, processed_dir=proc_dir, db_path=db_path)
    employees = tables["employees"]
    customers = tables["customers"]
    transactions = tables["transactions"]
    tickets = tables["tickets"]

    # Data cleaning assertions
    assert not customers["nps_score"].isna().any()
    assert not tickets["csat_score"].isna().any()
    assert set(customers["plan_tier"].unique()) == {"Starter", "Growth", "Enterprise"}
    assert set(employees["region"].unique()) <= {"North America", "Europe", "APAC", "LATAM"}

    # SQLite tables & SQL scripts validation
    with sqlite3.connect(db_path) as conn:
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            statements = [s.strip() for s in sql_file.read_text(encoding="utf-8").split(";") if s.strip()]
            for stmt in statements:
                df = pd.read_sql(stmt, conn)
                assert not df.empty, f"Empty result for query in {sql_file.name}"

    # Company-level analytics assertions
    kpis = compute_company_kpis(customers, transactions)
    assert kpis["latest_mrr_usd"] > 0
    assert kpis["latest_arr_usd"] == round(kpis["latest_mrr_usd"] * 12.0, 2)
    assert 0 < kpis["gross_margin_pct"] < 100
    assert kpis["ltv_to_cac_ratio"] > 1.0

    monthly = monthly_revenue_trend(transactions)
    assert len(monthly) == 24

    cohort = build_cohort_retention_matrix(customers, transactions)
    assert (cohort.dropna().to_numpy() >= 0).all()
    assert (cohort.dropna().to_numpy() <= 100.0).all()

    plan_econ = segment_unit_economics(customers, "plan_tier")
    assert len(plan_econ) == 3

    health = segment_customer_health(customers)
    assert health["customer_count"].sum() == len(customers)

    # Job-level analytics assertions
    wkpis = compute_workforce_kpis(employees, transactions, tickets)
    assert wkpis["total_headcount"] == len(employees)
    assert wkpis["revenue_per_employee_usd"] > 0

    dept_job = department_job_level_summary(employees)
    assert not dept_job.empty

    sales_job = sales_productivity_by_job_level(employees)
    assert not sales_job.empty

    support_sla = support_sla_by_job_level(tickets, employees)
    assert not support_sla.empty

    impact = cross_perspective_impact_analysis(customers, employees)
    sla_test = impact["hypothesis_tests"]["sla_breach_vs_churn"]
    assert sla_test["churn_with_breaches_pct"] > sla_test["churn_0_breaches_pct"]

    # ML models assertions
    churn_res = train_customer_churn_models(customers, employees)
    assert churn_res["metrics"]["random_forest"]["roc_auc"] > 0.55
    assert churn_res["scored_customers"]["predicted_churn_prob"].between(0, 1).all()

    attr_res = train_employee_attrition_model(employees)
    assert attr_res["metrics"]["logistic_regression"]["roc_auc"] > 0.55
    assert attr_res["scored_employees"]["predicted_attrition_prob"].between(0, 1).all()


def test_streamlit_dashboard_renders_without_errors() -> None:
    from streamlit.testing.v1 import AppTest

    dashboard_path = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"
    at = AppTest.from_file(dashboard_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.metric) == 10
