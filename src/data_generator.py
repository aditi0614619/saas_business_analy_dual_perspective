"""Reproducible synthetic dataset generator for NovaPulse Cloud Inc.

Generates realistic raw datasets bridging both Company-Level (customers, SaaS
revenue transactions, churn) and Job-Level (employees, job tiers, utilization,
sales quota, support ticket SLA & CSAT) perspectives.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RAW_DATA_DIR

DEPARTMENTS = ["Sales", "Customer Success", "Support", "Engineering", "Marketing"]
JOB_LEVELS = ["Junior", "Mid", "Senior", "Lead"]
REGIONS = ["North America", "Europe", "APAC", "LATAM"]
INDUSTRIES = ["FinTech", "E-Commerce", "Healthcare", "Logistics", "SaaS", "Media"]
PLAN_TIERS = ["Starter", "Growth", "Enterprise"]
CHANNELS = ["Organic Search", "Paid Ads", "Outbound Sales", "Partner Referral"]

JOB_TITLES = {
    "Sales": {
        "Junior": "Sales Development Rep",
        "Mid": "Account Executive",
        "Senior": "Senior Account Executive",
        "Lead": "Sales Team Lead",
    },
    "Customer Success": {
        "Junior": "Associate CSM",
        "Mid": "Customer Success Manager",
        "Senior": "Senior CSM",
        "Lead": "Head of Customer Success",
    },
    "Support": {
        "Junior": "Support Specialist I",
        "Mid": "Support Specialist II",
        "Senior": "Senior Support Engineer",
        "Lead": "Support Operations Lead",
    },
    "Engineering": {
        "Junior": "Junior Software Engineer",
        "Mid": "Software Engineer",
        "Senior": "Senior Software Engineer",
        "Lead": "Engineering Lead",
    },
    "Marketing": {
        "Junior": "Marketing Coordinator",
        "Mid": "Growth Marketing Specialist",
        "Senior": "Senior Product Marketer",
        "Lead": "Marketing Lead",
    },
}

BASE_SALARY = {
    "Sales": {"Junior": 58000, "Mid": 88000, "Senior": 122000, "Lead": 158000},
    "Customer Success": {"Junior": 55000, "Mid": 82000, "Senior": 112000, "Lead": 145000},
    "Support": {"Junior": 46000, "Mid": 66000, "Senior": 90000, "Lead": 118000},
    "Engineering": {"Junior": 78000, "Mid": 118000, "Senior": 156000, "Lead": 195000},
    "Marketing": {"Junior": 54000, "Mid": 80000, "Senior": 108000, "Lead": 142000},
}

PLAN_PRICES = {"Starter": 249.0, "Growth": 899.0, "Enterprise": 2999.0}
PLAN_COGS_RATE = {"Starter": 0.28, "Growth": 0.22, "Enterprise": 0.17}


def _generate_employees(rng: np.random.Generator, n_employees: int = 160) -> pd.DataFrame:
    dept_probs = [0.24, 0.18, 0.24, 0.22, 0.12]
    level_probs = [0.26, 0.36, 0.26, 0.12]
    region_probs = [0.46, 0.27, 0.17, 0.10]

    depts = rng.choice(DEPARTMENTS, size=n_employees, p=dept_probs)
    levels = rng.choice(JOB_LEVELS, size=n_employees, p=level_probs)
    regions = rng.choice(REGIONS, size=n_employees, p=region_probs)

    ref_date = date(2025, 12, 31)
    records = []
    for idx in range(n_employees):
        emp_id = f"EMP-{1001 + idx}"
        dept = str(depts[idx])
        level = str(levels[idx])
        region = str(regions[idx])

        tenure_base = {"Junior": 10, "Mid": 22, "Senior": 38, "Lead": 52}[level]
        tenure_months = int(np.clip(rng.normal(tenure_base, 9), 2, 72))
        hire_date = ref_date - timedelta(days=tenure_months * 30)

        reg_mult = {"North America": 1.05, "Europe": 0.94, "APAC": 0.88, "LATAM": 0.78}[region]
        salary = round(BASE_SALARY[dept][level] * reg_mult * rng.uniform(0.92, 1.12), -2)

        # Utilization tends to run hotter for Support & Junior/Mid roles
        util_mean = 80.0 + (6.0 if dept in ("Support", "Sales") else 0.0) + (4.0 if level == "Mid" else 0.0)
        utilization_pct = round(float(np.clip(rng.normal(util_mean, 9.5), 55.0, 108.0)), 1)

        # Performance rating (1.0 - 5.0) rises modestly with tenure and dips under extreme burnout
        burnout_penalty = 0.35 if utilization_pct > 96.0 else 0.0
        level_boost = {"Junior": -0.15, "Mid": 0.05, "Senior": 0.25, "Lead": 0.4}[level]
        perf_rating = round(float(np.clip(rng.normal(3.6 + level_boost - burnout_penalty, 0.52), 1.5, 5.0)), 2)

        # Attrition probability driven by high utilization, lower pay/level, lower performance
        attrition_logit = (
            -2.45
            + 0.14 * max(0.0, utilization_pct - 85.0)
            + (0.85 if level == "Junior" else 0.0)
            + (0.75 if dept == "Support" else 0.0)
            - 0.85 * (perf_rating - 3.5)
        )
        attrition_prob = 1.0 / (1.0 + np.exp(-attrition_logit))
        attrition_flag = int(rng.random() < attrition_prob)

        if dept == "Sales":
            quota_base = {"Junior": 165000, "Mid": 310000, "Senior": 440000, "Lead": 380000}[level]
            quota_usd = float(round(quota_base * reg_mult, -2))
        else:
            quota_usd = np.nan

        records.append(
            {
                "employee_id": emp_id,
                "full_name": f"Employee {1001 + idx}",
                "department": dept,
                "job_title": JOB_TITLES[dept][level],
                "job_level": level,
                "region": region,
                "hire_date": hire_date.isoformat(),
                "tenure_months": tenure_months,
                "annual_salary_usd": float(salary),
                "monthly_capacity_hours": 160,
                "utilization_pct": utilization_pct,
                "performance_rating": perf_rating,
                "attrition_flag": attrition_flag,
                "quota_usd": quota_usd,
            }
        )

    return pd.DataFrame(records)


def _generate_customers(
    rng: np.random.Generator, employees_df: pd.DataFrame, n_customers: int = 1500
) -> pd.DataFrame:
    owners = employees_df[employees_df["department"].isin(["Sales", "Customer Success"])].copy()
    owner_perf = owners.set_index("employee_id")["performance_rating"].to_dict()
    owner_level = owners.set_index("employee_id")["job_level"].to_dict()

    # Route Enterprise/Growth accounts more often to Senior/Lead reps, Starter to Junior/Mid
    tier_owner_pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tier, lvl_weights in [
        ("Starter", {"Junior": 0.48, "Mid": 0.36, "Senior": 0.12, "Lead": 0.04}),
        ("Growth", {"Junior": 0.14, "Mid": 0.44, "Senior": 0.30, "Lead": 0.12}),
        ("Enterprise", {"Junior": 0.04, "Mid": 0.20, "Senior": 0.48, "Lead": 0.28}),
    ]:
        weights = owners["job_level"].map(lvl_weights).fillna(0.1).to_numpy()
        weights = weights / weights.sum()
        tier_owner_pools[tier] = (owners["employee_id"].to_numpy(), weights)

    region_probs = [0.45, 0.27, 0.18, 0.10]
    tier_probs = [0.50, 0.35, 0.15]
    channel_probs = [0.32, 0.28, 0.24, 0.16]

    start_date = date(2024, 1, 1)
    records = []
    for idx in range(n_customers):
        cust_id = f"CUST-{20001 + idx}"
        region = str(rng.choice(REGIONS, p=region_probs))
        plan_tier = str(rng.choice(PLAN_TIERS, p=tier_probs))
        channel = str(rng.choice(CHANNELS, p=channel_probs))
        industry = str(rng.choice(INDUSTRIES))

        # Signup distributed across Jan 2024 - Oct 2025 so everyone has >= 2 months tenure
        signup_offset = int(rng.integers(0, 650))
        signup_date = start_date + timedelta(days=signup_offset)

        # CAC varies by acquisition channel & tier
        channel_cac = {
            "Organic Search": 340,
            "Partner Referral": 520,
            "Paid Ads": 860,
            "Outbound Sales": 1350,
        }[channel]
        tier_mult = {"Starter": 0.65, "Growth": 1.15, "Enterprise": 2.4}[plan_tier]
        cac_usd = round(float(channel_cac * tier_mult * rng.uniform(0.8, 1.25)), 2)

        monthly_price = PLAN_PRICES[plan_tier] * rng.uniform(0.92, 1.15)
        contract_months = int(rng.choice([1, 12, 24], p=[0.45, 0.42, 0.13]) if plan_tier != "Starter" else rng.choice([1, 12], p=[0.8, 0.2]))
        if contract_months >= 12:
            monthly_price *= 0.90  # annual commitment discount

        pool_ids, pool_probs = tier_owner_pools[plan_tier]
        owner_id = str(rng.choice(pool_ids, p=pool_probs))
        perf = owner_perf[owner_id]
        lvl = owner_level[owner_id]

        # NPS influenced by plan fit and account owner performance
        nps_raw = rng.normal(38 + (perf - 3.5) * 18 + (8 if lvl in ("Senior", "Lead") else 0), 26)
        nps_score = int(np.clip(round(nps_raw), -100, 100))

        records.append(
            {
                "customer_id": cust_id,
                "company_name": f"Account_{20001 + idx}_{industry}",
                "industry": industry,
                "region": region,
                "plan_tier": plan_tier,
                "acquisition_channel": channel,
                "acquisition_cost_usd": cac_usd,
                "signup_date": signup_date.isoformat(),
                "contract_months": contract_months,
                "monthly_price_usd": round(float(monthly_price), 2),
                "account_manager_id": owner_id,
                "nps_score": nps_score,
            }
        )

    return pd.DataFrame(records)


def _generate_support_tickets(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    employees_df: pd.DataFrame,
    n_tickets: int = 4400,
) -> pd.DataFrame:
    support_staff = employees_df[employees_df["department"].isin(["Support", "Customer Success"])].copy()
    staff_ids = support_staff["employee_id"].to_numpy()
    staff_util = support_staff.set_index("employee_id")["utilization_pct"].to_dict()
    staff_level = support_staff.set_index("employee_id")["job_level"].to_dict()

    cust_ids = customers_df["customer_id"].to_numpy()
    cust_signup = pd.to_datetime(customers_df["signup_date"]).dt.date.to_numpy()
    cust_tier = customers_df["plan_tier"].to_numpy()

    categories = ["Billing", "Integration", "Performance", "Bug", "Onboarding", "Security"]
    priorities = ["Low", "Medium", "High", "Critical"]
    sla_limits = {"Low": 48.0, "Medium": 24.0, "High": 8.0, "Critical": 4.0}

    end_date = date(2025, 12, 31)
    records = []
    for idx in range(n_tickets):
        c_idx = int(rng.integers(0, len(cust_ids)))
        cust_id = str(cust_ids[c_idx])
        s_date = cust_signup[c_idx]
        max_days = max(5, (end_date - s_date).days)
        created = s_date + timedelta(days=int(rng.integers(0, max_days)))

        emp_id = str(rng.choice(staff_ids))
        util = staff_util[emp_id]
        level = staff_level[emp_id]

        priority = str(rng.choice(priorities, p=[0.25, 0.42, 0.23, 0.10]))
        category = str(rng.choice(categories, p=[0.16, 0.24, 0.18, 0.20, 0.14, 0.08]))

        # Resolution hours depend on priority, rep job level, and rep workload (utilization)
        base_res = {"Low": 26.0, "Medium": 15.0, "High": 6.2, "Critical": 3.1}[priority]
        level_speed = {"Junior": 1.32, "Mid": 1.05, "Senior": 0.82, "Lead": 0.72}[level]
        overload_mult = 1.0 + max(0.0, (util - 85.0) * 0.025)
        resolution_hours = round(float(np.clip(rng.gamma(3.2, (base_res * level_speed * overload_mult) / 3.2), 0.5, 120.0)), 2)

        first_response_hours = round(float(np.clip(resolution_hours * rng.uniform(0.08, 0.28), 0.1, 24.0)), 2)
        sla_breached = int(resolution_hours > sla_limits[priority])

        # Enterprise customers expect slightly tighter experience; SLA breach tanks CSAT
        tier_adj = -0.25 if cust_tier[c_idx] == "Enterprise" and sla_breached else 0.0
        csat_mean = 4.45 - (1.45 * sla_breached) + (0.2 if level in ("Senior", "Lead") else 0.0) + tier_adj
        csat_score = int(np.clip(round(rng.normal(csat_mean, 0.65)), 1, 5))

        records.append(
            {
                "ticket_id": f"TKT-{50001 + idx}",
                "customer_id": cust_id,
                "assigned_employee_id": emp_id,
                "created_date": created.isoformat(),
                "category": category,
                "priority": priority,
                "first_response_hours": first_response_hours,
                "resolution_hours": resolution_hours,
                "sla_breached": sla_breached,
                "csat_score": csat_score,
            }
        )

    return pd.DataFrame(records)


def _assign_churn_and_transactions(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
    employees_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Aggregate ticket experience per customer so job-level SLA breaches drive churn
    ticket_stats = (
        tickets_df.groupby("customer_id")
        .agg(
            ticket_count=("ticket_id", "count"),
            sla_breaches=("sla_breached", "sum"),
            avg_csat=("csat_score", "mean"),
        )
        .reset_index()
    )
    cust_merged = customers_df.merge(ticket_stats, on="customer_id", how="left")
    cust_merged["ticket_count"] = cust_merged["ticket_count"].fillna(0)
    cust_merged["sla_breaches"] = cust_merged["sla_breaches"].fillna(0)
    cust_merged["avg_csat"] = cust_merged["avg_csat"].fillna(4.2)

    emp_perf = employees_df.set_index("employee_id")["performance_rating"].to_dict()

    months = pd.period_range("2024-01", "2025-12", freq="M")
    churn_flags = []
    churn_dates = []
    transactions = []
    tx_counter = 100001

    for row in cust_merged.itertuples(index=False):
        s_period = pd.Period(row.signup_date[:7], freq="M")
        owner_p = emp_perf.get(row.account_manager_id, 3.5)

        # Realistic churn probability: higher for Starter, monthly contracts, SLA breaches, low NPS/CSAT
        tier_effect = {"Starter": 0.75, "Growth": 0.0, "Enterprise": -0.85}[row.plan_tier]
        contract_effect = 0.55 if row.contract_months == 1 else -0.50
        logit = (
            -2.15
            + tier_effect
            + contract_effect
            + 0.42 * min(row.sla_breaches, 5)
            - 0.45 * (row.avg_csat - 3.8)
            - 0.015 * (row.nps_score - 25)
            - 0.35 * (owner_p - 3.5)
        )
        churn_prob = 1.0 / (1.0 + np.exp(-logit))
        is_churned = int(rng.random() < churn_prob)

        active_months = [m for m in months if m >= s_period]
        if is_churned and len(active_months) > 2:
            churn_idx = int(rng.integers(2, len(active_months)))
            churn_period = active_months[churn_idx]
            active_months = active_months[:churn_idx]
            churn_date_str = churn_period.to_timestamp(how="end").date().isoformat()
        elif is_churned:
            # Too recent to have churned within window
            is_churned = 0
            churn_date_str = None
        else:
            churn_date_str = None

        churn_flags.append(is_churned)
        churn_dates.append(churn_date_str)

        current_mrr = float(row.monthly_price_usd)
        for m_idx, period in enumerate(active_months):
            expansion = 0.0
            contraction = 0.0
            # Occasional expansion/contraction after month 3
            if m_idx >= 3 and rng.random() < 0.06:
                expansion = round(current_mrr * rng.uniform(0.10, 0.28), 2)
                current_mrr += expansion
            elif m_idx >= 4 and rng.random() < 0.025:
                contraction = round(current_mrr * rng.uniform(0.08, 0.18), 2)
                current_mrr = max(99.0, current_mrr - contraction)

            # Q4 enterprise / growth promotional discount or seasonal uplift
            seasonal_mult = 1.04 if period.month in (11, 12) else 1.0
            gross_mrr = round(current_mrr * seasonal_mult, 2)
            discount = round(gross_mrr * 0.05, 2) if (m_idx == 0 and row.acquisition_channel == "Paid Ads") else 0.0
            net_rev = round(gross_mrr - discount, 2)
            cogs = round(net_rev * PLAN_COGS_RATE[row.plan_tier] * rng.uniform(0.95, 1.05), 2)
            payment_status = "Failed" if (is_churned and m_idx == len(active_months) - 1 and rng.random() < 0.35) else "Paid"

            transactions.append(
                {
                    "transaction_id": f"TXN-{tx_counter}",
                    "customer_id": row.customer_id,
                    "billing_month": str(period),
                    "plan_tier": row.plan_tier,
                    "mrr_usd": gross_mrr,
                    "discount_usd": discount,
                    "net_revenue_usd": net_rev,
                    "cogs_usd": cogs,
                    "expansion_mrr_usd": expansion,
                    "contraction_mrr_usd": contraction,
                    "payment_status": payment_status,
                }
            )
            tx_counter += 1

    customers_out = customers_df.copy()
    customers_out["is_churned"] = churn_flags
    customers_out["churn_date"] = churn_dates
    return customers_out, pd.DataFrame(transactions)


def _inject_realistic_raw_imperfections(
    rng: np.random.Generator,
    employees_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Introduce minor realistic raw-data flaws for the ETL cleaning stage to fix."""
    emp = employees_df.copy()
    cust = customers_df.copy()
    tkt = tickets_df.copy()

    # Whitespace & casing variations
    emp.loc[emp.sample(frac=0.03, random_state=RANDOM_SEED).index, "region"] = " north america "
    cust.loc[cust.sample(frac=0.02, random_state=RANDOM_SEED).index, "plan_tier"] = "enterprise "

    # Missing survey values (~2% missing NPS / CSAT)
    nps_miss_idx = rng.choice(cust.index, size=max(1, int(0.02 * len(cust))), replace=False)
    cust.loc[nps_miss_idx, "nps_score"] = np.nan

    csat_miss_idx = rng.choice(tkt.index, size=max(1, int(0.02 * len(tkt))), replace=False)
    tkt.loc[csat_miss_idx, "csat_score"] = np.nan

    return emp, cust, tkt


def generate_all_raw_datasets(output_dir: Path | None = None, seed: int = RANDOM_SEED) -> dict[str, Path]:
    """Generate and save all four raw CSV datasets."""
    target_dir = output_dir or RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    employees_df = _generate_employees(rng, n_employees=160)
    customers_df = _generate_customers(rng, employees_df, n_customers=1700)
    tickets_df = _generate_support_tickets(rng, customers_df, employees_df, n_tickets=5200)
    customers_df, transactions_df = _assign_churn_and_transactions(rng, customers_df, tickets_df, employees_df)

    # Update Sales attained_revenue_usd from owned customer transactions (2025 annualized view)
    tx_2025 = transactions_df[transactions_df["billing_month"].str.startswith("2025")]
    cust_rev_2025 = tx_2025.groupby("customer_id")["net_revenue_usd"].sum().to_dict()
    customers_df["_rev_2025"] = customers_df["customer_id"].map(cust_rev_2025).fillna(0.0)
    owner_rev = customers_df.groupby("account_manager_id")["_rev_2025"].sum().to_dict()
    customers_df = customers_df.drop(columns=["_rev_2025"])

    def _calc_attained(row: pd.Series) -> float:
        if row["department"] not in ("Sales", "Customer Success"):
            return 0.0
        base_rev = float(owner_rev.get(row["employee_id"], 0.0))
        # Performance-linked multiplier so Sales attained revenue reflects both portfolio and closing effectiveness
        perf_mult = 0.85 + 0.14 * (row["performance_rating"] - 3.0)
        return round(float(base_rev * perf_mult * rng.uniform(0.95, 1.15)), 2)

    employees_df["attained_revenue_usd"] = employees_df.apply(_calc_attained, axis=1)

    emp_raw, cust_raw, tkt_raw = _inject_realistic_raw_imperfections(
        rng, employees_df, customers_df, tickets_df
    )

    paths = {
        "employees": target_dir / "employees_jobs.csv",
        "customers": target_dir / "customers.csv",
        "transactions": target_dir / "company_transactions.csv",
        "tickets": target_dir / "support_tickets.csv",
    }

    emp_raw.to_csv(paths["employees"], index=False)
    cust_raw.to_csv(paths["customers"], index=False)
    transactions_df.to_csv(paths["transactions"], index=False)
    tkt_raw.to_csv(paths["tickets"], index=False)

    return paths


if __name__ == "__main__":
    generated = generate_all_raw_datasets()
    for name, path in generated.items():
        print(f"Generated {name}: {path}")
