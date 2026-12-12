# Executive Business Analytics Report: NovaPulse Cloud Inc.

This report synthesizes **Company-Level** financial/customer health and **Job-Level** workforce execution into unified strategic recommendations.

## 1. Company-Level Financial & Customer KPIs
- **Latest Month (2025-12) MRR / ARR**: `$1,487,530.09` MRR (`$17,850,361.08` ARR)
- **24-Month Cumulative Net Revenue**: `$20,620,424.46` (Gross Margin: **79.7%**)
- **12-Month Net Revenue Retention (NRR)**: **99.67%**
- **Customer Churn Rate**: **19.29%** | Avg NPS: **41.5**
- **Unit Economics**: Avg CAC `$842.39` vs. Avg LTV `$9,667.69` (**11.48x LTV:CAC**)

### Plan Tier Breakdown
| plan_tier   |   customers |   churned |   churn_rate_pct |   avg_mrr_usd |   total_revenue_usd |   avg_cac_usd |   avg_ltv_usd |   avg_nps |   ltv_to_cac_ratio |
|:------------|------------:|----------:|-----------------:|--------------:|--------------------:|--------------:|--------------:|----------:|-------------------:|
| Enterprise  |         281 |        17 |             6.05 |      2,809.24 |       10,699,491.93 |      1,717.02 |     31,542.43 |     47.86 |              18.37 |
| Growth      |         588 |        88 |            14.97 |        917.22 |        7,138,335.68 |        892.17 |      9,469.55 |     41.18 |              10.61 |
| Starter     |         831 |       223 |            26.84 |        263.51 |        2,782,596.85 |        511.41 |      2,411.02 |     39.48 |               4.71 |

### Acquisition Channel Efficiency
| acquisition_channel   |   customers |   churned |   churn_rate_pct |   avg_mrr_usd |   total_revenue_usd |   avg_cac_usd |   avg_ltv_usd |   avg_nps |   ltv_to_cac_ratio |
|:----------------------|------------:|----------:|-----------------:|--------------:|--------------------:|--------------:|--------------:|----------:|-------------------:|
| Organic Search        |         537 |       102 |            18.99 |        933.13 |        6,404,334.04 |        381.56 |      9,513.30 |     40.17 |              24.93 |
| Outbound Sales        |         430 |        86 |            20.00 |        927.94 |        5,459,601.71 |      1,503.14 |     10,150.22 |     40.72 |               6.75 |
| Paid Ads              |         455 |        83 |            18.24 |        868.03 |        5,443,722.96 |        926.47 |      9,511.38 |     42.67 |              10.27 |
| Partner Referral      |         278 |        57 |            20.50 |        908.78 |        3,312,765.75 |        572.90 |      9,475.40 |     43.09 |              16.54 |

## 2. Job-Level Workforce & Operational Perspective
- **Total Headcount**: 160 employees | Total Annual Payroll: `$14,833,200.00`
- **2025 Revenue per Employee**: `$94,209.34` (Revenue-to-Payroll Ratio: **1.02x**)
- **Workforce Utilization**: Avg **83.0%** | Overloaded (>90%): **25.0%** of staff
- **Employee Attrition Rate**: **17.5%**
- **Sales Quota Attainment (Avg)**: **80.6%**
- **Support SLA Breach Rate**: **22.96%** | Avg CSAT: **4.13 / 5.0**

### Sales Productivity by Job Level
| job_level   |   sales_reps |   avg_salary_usd |   avg_quota_usd |   avg_attained_revenue_usd |   avg_quota_attainment_pct |   pct_hitting_quota |   managed_churn_rate_pct |   revenue_per_salary_dollar |
|:------------|-------------:|-----------------:|----------------:|---------------------------:|---------------------------:|--------------------:|-------------------------:|----------------------------:|
| Junior      |           12 |        57,016.67 |      158,658.33 |                 101,316.07 |                      64.46 |                0.00 |                    29.25 |                        1.78 |
| Mid         |           14 |        89,257.14 |      298,485.71 |                 262,726.74 |                      89.05 |               42.90 |                    19.74 |                        2.94 |
| Senior      |            9 |       116,066.67 |      420,933.33 |                 411,661.53 |                      97.61 |               33.30 |                     5.61 |                        3.55 |
| Lead        |            4 |       160,725.00 |      388,550.00 |                 238,416.51 |                      61.41 |                0.00 |                    13.29 |                        1.48 |

## 3. Cross-Perspective Impact & Statistical Validation
- **Support SLA Breaches Drive Customer Churn**: Customers with 0 SLA breaches churn at **12.8%**, whereas customers with >=1 SLA breach churn at **25.7%** (`chi2=44.625`, `p=2.39e-11`).
- **Workforce Overload Drives Attrition**: Employees above 90% utilization have an attrition rate of **32.5%** vs. **12.5%** under 90% (`chi2=6.984`, `p=8.22e-03`).

## 4. Predictive Modeling Summary (Intermediate ML)
- **Customer Churn Model (Logistic Regression)**: ROC-AUC **0.765**, Recall **0.72**, F1 **0.472**.
- **Immediate Actionable Pipeline**: **359** accounts flagged as **High Risk** representing **`$154,735.41`/month** in exposed MRR.
- **Employee Attrition Model (Random Forest)**: ROC-AUC **0.735**, F1 **0.513**.

## 5. Strategic Recommendations
1. **Rebalance Support & CS Capacity**: Shift workload off overloaded (>90% utilization) Junior/Mid Support reps to cut SLA breaches—reducing SLA breaches directly protects customer retention.
2. **Optimize Marketing Spend by LTV:CAC**: Reallocate acquisition budget toward top-LTV:CAC channels (`Organic Search` & `Partner Referral`) while tightening Paid Ads qualification.
3. **Enable Junior Sales & Standardize Annual Contracts**: Pair Junior SDRs with Senior/Lead mentors and incentivize 12-month contracts on Growth/Starter plans where monthly churn is highest.
4. **Deploy Churn Playbook on High-Risk Accounts**: Trigger proactive CSM outreach for accounts with >=2 SLA breaches or predicted churn probability >=0.65.
