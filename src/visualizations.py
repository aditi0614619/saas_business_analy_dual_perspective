"""Publication-quality charts for Company-Level and Job-Level Business Analytics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def generate_all_charts(
    monthly_df: pd.DataFrame,
    channel_econ_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    dept_job_df: pd.DataFrame,
    sales_job_df: pd.DataFrame,
    support_sla_df: pd.DataFrame,
    sla_to_churn_df: pd.DataFrame,
    churn_importances_df: pd.DataFrame,
    output_dir: Path | None = None,
) -> list[Path]:
    """Create and save all 6 analytical figures in PNG format."""
    out_dir = output_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Company MRR & Gross Margin Trend
    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    x = range(len(monthly_df))
    ax1.bar(x, monthly_df["net_revenue_usd"] / 1000.0, color="#3b82f6", alpha=0.82, label="Net Revenue ($K)")
    ax1.plot(x, monthly_df["mrr_usd"] / 1000.0, color="#1d4ed8", marker="o", linewidth=2.2, label="MRR ($K)")
    ax1.set_ylabel("USD (Thousands)", fontweight="bold")
    ax1.set_xticks(list(x)[::2])
    ax1.set_xticklabels(monthly_df["billing_month"].iloc[::2], rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly_df["gross_margin_pct"], color="#10b981", linestyle="--", marker="s", linewidth=2, label="Gross Margin (%)")
    ax2.set_ylabel("Gross Margin (%)", color="#047857", fontweight="bold")
    ax2.set_ylim(60, 90)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title("Company Perspective: Monthly Revenue Growth & Gross Margin Trend", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    p1 = out_dir / "01_company_mrr_margin_trend.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Acquisition Channel Unit Economics (CAC vs LTV & Ratio)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    melted = channel_econ_df.melt(
        id_vars="acquisition_channel",
        value_vars=["avg_cac_usd", "avg_ltv_usd"],
        var_name="Metric",
        value_name="USD",
    )
    melted["Metric"] = melted["Metric"].map({"avg_cac_usd": "Avg CAC ($)", "avg_ltv_usd": "Avg LTV ($)"})
    sns.barplot(data=melted, x="acquisition_channel", y="USD", hue="Metric", ax=axes[0], palette=["#f97316", "#2563eb"])
    axes[0].set_title("Avg CAC vs. LTV by Acquisition Channel", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(data=channel_econ_df, x="acquisition_channel", y="ltv_to_cac_ratio", ax=axes[1], color="#10b981")
    axes[1].axhline(3.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Healthy SaaS Benchmark (3.0x)")
    axes[1].set_title("LTV : CAC Efficiency Ratio", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("LTV / CAC Ratio")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()

    plt.suptitle("Company Perspective: Unit Economics by Channel", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p2 = out_dir / "02_company_unit_economics_channel.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Cohort Retention Heatmap (latest 12 cohorts)
    cohort_view = cohort_df.tail(12)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.heatmap(cohort_view, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "Retention (%)"}, ax=ax)
    ax.set_title("Company Perspective: Monthly Customer Cohort Retention (%)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Months Since Signup")
    ax.set_ylabel("Signup Cohort")
    plt.tight_layout()
    p3 = out_dir / "03_company_cohort_retention_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Job-Level Department Utilization & Attrition Rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    pivot_util = dept_job_df.pivot(index="department", columns="job_level", values="avg_utilization_pct")[
        ["Junior", "Mid", "Senior", "Lead"]
    ]
    sns.heatmap(pivot_util, annot=True, fmt=".1f", cmap="OrRd", ax=axes[0], cbar_kws={"label": "Utilization (%)"})
    axes[0].set_title("Avg Utilization (%) by Dept & Job Level", fontweight="bold")
    axes[0].set_xlabel("Job Level")
    axes[0].set_ylabel("Department")

    pivot_attr = dept_job_df.pivot(index="department", columns="job_level", values="attrition_rate_pct")[
        ["Junior", "Mid", "Senior", "Lead"]
    ]
    sns.heatmap(pivot_attr, annot=True, fmt=".1f", cmap="PuRd", ax=axes[1], cbar_kws={"label": "Attrition (%)"})
    axes[1].set_title("Attrition Rate (%) by Dept & Job Level", fontweight="bold")
    axes[1].set_xlabel("Job Level")
    axes[1].set_ylabel("")

    plt.suptitle("Job-Level Perspective: Workforce Workload & Attrition Hotspots", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p4 = out_dir / "04_job_department_level_utilization_attrition.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Sales Quota Attainment & Support SLA by Job Level
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    if not sales_job_df.empty:
        sns.barplot(data=sales_job_df, x="job_level", y="avg_quota_attainment_pct", ax=axes[0], color="#6366f1")
        axes[0].axhline(100.0, color="#10b981", linestyle="--", linewidth=1.5, label="100% Quota Target")
        axes[0].set_title("Sales Quota Attainment (%) by Job Level", fontweight="bold")
        axes[0].set_xlabel("Job Level")
        axes[0].set_ylabel("Avg Quota Attainment (%)")
        axes[0].legend()

    sns.barplot(
        data=support_sla_df,
        x="job_level",
        y="sla_breach_rate_pct",
        hue="utilization_band",
        ax=axes[1],
        palette="viridis",
    )
    axes[1].set_title("Support SLA Breach Rate by Level & Workload", fontweight="bold")
    axes[1].set_xlabel("Job Level")
    axes[1].set_ylabel("SLA Breach Rate (%)")
    axes[1].legend(title="Workload Band", fontsize=8)

    plt.suptitle("Job-Level Perspective: Commercial & Operational Execution", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p5 = out_dir / "05_job_sales_quota_and_support_sla.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Cross-Perspective Bridge: SLA Breaches -> Churn & Top ML Churn Drivers
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    order = ["0 Breaches", "1 Breach", "2+ Breaches"]
    sns.barplot(
        data=sla_to_churn_df,
        x="sla_bucket",
        y="churn_rate_pct",
        order=[o for o in order if o in sla_to_churn_df["sla_bucket"].values],
        ax=axes[0],
        palette=["#10b981", "#f59e0b", "#ef4444"],
        hue="sla_bucket",
        legend=False,
    )
    axes[0].set_title("Customer Churn Rate by Support SLA Breaches", fontweight="bold")
    axes[0].set_xlabel("Support SLA Breaches per Account")
    axes[0].set_ylabel("Customer Churn Rate (%)")

    top_feats = churn_importances_df.head(8).iloc[::-1]
    axes[1].barh(top_feats["feature"], top_feats["importance"], color="#2563eb")
    axes[1].set_title("Top Churn Drivers (Random Forest Importance)", fontweight="bold")
    axes[1].set_xlabel("Relative Importance")

    plt.suptitle("Cross-Perspective Link: Job Execution Driving Company Churn", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p6 = out_dir / "06_cross_perspective_sla_churn_and_drivers.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    return saved
