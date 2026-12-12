# 📊 Dual-Perspective Business Analytics: Company & Job Level (NovaPulse Cloud Inc.)

An end-to-end **Beginner-to-Intermediate Business Analytics** portfolio project that connects **Company-Level** financial & customer health with **Job-Level** workforce & operational execution.

Designed for aspiring and junior-to-mid **Business Analysts**, **Data Analysts**, and **Operations Analysts**, this repository progresses cleanly from foundational SQL/pandas KPI reporting up to cohort retention, Chi-Square hypothesis testing, supervised ML churn/attrition modeling, and an interactive Streamlit dashboard.

---

## 🎯 Project Perspectives & Business Questions

### 1. Company-Level Perspective (Executive & Financial)
- **Revenue & Profitability**: How are MRR, ARR, and Gross Margin trending over 24 months?
- **Unit Economics**: Which subscription tiers (`Starter`, `Growth`, `Enterprise`) and acquisition channels (`Organic Search`, `Paid Ads`, `Outbound Sales`, `Partner Referral`) deliver the healthiest **LTV : CAC** ratios?
- **Retention & Health**: What does monthly cohort retention look like, and which accounts sit in `Champions`, `High-Value Growth`, or `At Risk` segments?

### 2. Job-Level Perspective (Workforce & Operations)
- **Role & Seniority Economics**: How do headcount, payroll, utilization, and attrition vary across 5 departments and 4 job levels (`Junior`, `Mid`, `Senior`, `Lead`)?
- **Commercial Productivity**: How does **Sales Quota Attainment** and **Revenue per Salary Dollar** scale from `Junior` SDRs to `Senior` Account Executives?
- **Operational SLA Execution**: How do rep seniority and workload overload (`>90%` utilization) impact Support ticket resolution time, **SLA breach rate**, and **CSAT**?

### 3. Cross-Perspective Bridge (Job Execution → Company Outcomes)
- Do Support **SLA breaches** caused by overloaded teams measurably increase **Customer Churn**?
- Does workforce overload (`>90%` utilization) significantly increase **Employee Attrition**?
- Can we predict **High-Risk Customer Accounts** and **At-Risk Employees** before churn or turnover happens?

---

## 🛠️ Skill Progression (Beginner → Intermediate)

| Track | Techniques Covered | Files |
| :--- | :--- | :--- |
| **Beginner** | Data cleaning, CSV-to-SQLite ETL, SQL `GROUP BY` & `JOIN` KPIs, descriptive EDA, bar/line visualizations | `sql/01_company_kpis.sql`, `notebooks/01_beginner_eda_and_sql_kpis.ipynb`, `src/etl_pipeline.py` |
| **Intermediate** | SQL Window Functions (`LAG`, `RANK`, CTEs), 12-month Cohort Retention Matrix, RFM/Health Segmentation, Chi-Square & Pearson Hypothesis Testing, Logistic Regression & Random Forest Churn/Attrition Modeling (with Stratified 5-Fold CV), Interactive Plotly/Streamlit Dashboard | `sql/02_job_and_cross_perspective.sql`, `notebooks/02_intermediate_segmentation_and_ml.ipynb`, `src/company_analytics.py`, `src/job_analytics.py`, `src/predictive_models.py`, `app/dashboard.py` |

---

## 📁 Repository Structure

```text
├── app/
│   └── dashboard.py                  # Interactive Streamlit dashboard (3 perspectives)
├── data/
│   ├── raw/                          # Raw generated CSVs (with realistic imperfections)
│   └── processed/                    # Cleaned CSVs, ML risk scores & SQLite warehouse
├── notebooks/
│   ├── 01_beginner_eda_and_sql_kpis.ipynb
│   └── 02_intermediate_segmentation_and_ml.ipynb
├── reports/
│   ├── executive_summary.md          # Auto-generated executive report
│   ├── metrics_summary.json          # Machine-readable KPI & model metrics
│   └── figures/                      # 6 publication-ready PNG charts
├── sql/
│   ├── 01_company_kpis.sql           # Company-level KPIs & window functions
│   └── 02_job_and_cross_perspective.sql
├── src/
│   ├── config.py                     # Central paths & seed config
│   ├── data_generator.py             # Reproducible synthetic B2B SaaS dataset generator
│   ├── etl_pipeline.py               # Data cleaning, feature engineering & SQLite loader
│   ├── company_analytics.py          # MRR/ARR, LTV:CAC, cohorts & health segmentation
│   ├── job_analytics.py              # Department/job-level metrics & SciPy tests
│   ├── predictive_models.py          # Churn & Attrition classifiers (scikit-learn)
│   ├── visualizations.py             # Matplotlib/Seaborn figure suite
│   └── report_generator.py           # Single-command end-to-end pipeline runner
├── tests/
│   └── test_analytics_pipeline.py    # Automated pytest suite
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 📈 Key Findings (Snapshot from Verified Run)

- **Company Scale & Margin**: Reached **`$1,487,530` MRR (`$17.85M` ARR)** in `2025-12` with **79.7%** gross margin and **11.48x** overall LTV:CAC across 1,700 accounts.
- **Channel & Tier Insights**: `Enterprise` churns at only **6.05%** vs. **26.84%** for `Starter`; `Organic Search` delivers the highest efficiency (**24.93x** LTV:CAC).
- **Workforce & Job-Level Execution**: 160 employees generating **`$94,209` revenue per employee** (`1.02x` revenue-to-payroll). `Senior` Sales reps achieve **97.61%** avg quota attainment with `$3.55` attained revenue per salary dollar and only **5.61%** managed churn.
- **Statistically Validated Cross-Level Links**:
  - Customers experiencing `>=1` Support SLA breach churn at **25.7%** vs. **12.8%** for accounts with `0` breaches (`chi2 = 44.625, p = 2.39e-11`).
  - Overloaded employees (`>90%` utilization) experience **32.5%** attrition vs. **12.5%** below 90% (`chi2 = 6.984, p = 8.22e-03`).
- **Predictive Pipeline**:
  - Customer Churn Model (**Logistic Regression**): **0.765 ROC-AUC**, flagging **359 High-Risk accounts** representing **`$154,735`/month** in exposed MRR.
  - Employee Attrition Model (**Random Forest**, 5-fold CV): **0.735 ROC-AUC**.

![Company Revenue and Gross Margin Trend](reports/figures/01_company_mrr_margin_trend.png)
![Workforce Utilization and Attrition Hotspots](reports/figures/04_job_department_level_utilization_attrition.png)
![Cross-Perspective SLA Breaches Driving Churn](reports/figures/06_cross_perspective_sla_churn_and_drivers.png)

---

## 🚀 Quickstart

### 1. Set Up Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
Generates/loads raw data, runs ETL + SQLite warehouse creation, computes Company & Job KPIs, runs hypothesis tests & ML models, creates all 6 charts, and writes `reports/executive_summary.md`:
```bash
python -m src.report_generator
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app/dashboard.py
```

### 5. Explore Notebooks & SQL
- Open `notebooks/01_beginner_eda_and_sql_kpis.ipynb` and `notebooks/02_intermediate_segmentation_and_ml.ipynb` in Jupyter or VS Code.
- Query `data/processed/business_analytics.db` directly using the scripts in `sql/`.

---

## 🐙 Pushing to GitHub

```bash
git init
git add .
git commit -m "feat: add end-to-end company & job-level business analytics project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
