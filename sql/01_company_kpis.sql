-- ============================================================================
-- 01_company_kpis.sql
-- Level: Beginner to Intermediate
-- Perspective: Company-Level Business Analytics (Revenue, Margin, Churn, CAC/LTV)
-- ============================================================================

-- 1. Monthly Recurring Revenue (MRR), Net Revenue, Gross Profit & Margin Trend
SELECT
    billing_month,
    COUNT(DISTINCT customer_id) AS active_customers,
    ROUND(SUM(mrr_usd), 2) AS total_mrr_usd,
    ROUND(SUM(net_revenue_usd), 2) AS net_revenue_usd,
    ROUND(SUM(gross_profit_usd), 2) AS gross_profit_usd,
    ROUND(SUM(gross_profit_usd) * 100.0 / NULLIF(SUM(net_revenue_usd), 0), 2) AS gross_margin_pct,
    ROUND(SUM(expansion_mrr_usd), 2) AS expansion_mrr_usd,
    ROUND(SUM(contraction_mrr_usd), 2) AS contraction_mrr_usd
FROM company_transactions
GROUP BY billing_month
ORDER BY billing_month;

-- 2. Plan Tier Performance & Churn Rate (Beginner Aggregation)
SELECT
    plan_tier,
    COUNT(*) AS total_customers,
    SUM(is_churned) AS churned_customers,
    ROUND(AVG(is_churned) * 100.0, 2) AS churn_rate_pct,
    ROUND(AVG(avg_monthly_mrr_usd), 2) AS avg_mrr_usd,
    ROUND(AVG(acquisition_cost_usd), 2) AS avg_cac_usd,
    ROUND(AVG(lifetime_gross_profit_usd), 2) AS avg_ltv_usd,
    ROUND(AVG(ltv_to_cac_ratio), 2) AS avg_ltv_cac_ratio
FROM customers
GROUP BY plan_tier
ORDER BY avg_mrr_usd DESC;

-- 3. Acquisition Channel Unit Economics (CAC vs LTV & Payback Ranking)
SELECT
    acquisition_channel,
    COUNT(*) AS acquired_customers,
    ROUND(SUM(lifetime_revenue_usd), 2) AS total_revenue_usd,
    ROUND(AVG(acquisition_cost_usd), 2) AS avg_cac_usd,
    ROUND(AVG(lifetime_gross_profit_usd), 2) AS avg_ltv_usd,
    ROUND(AVG(ltv_to_cac_ratio), 2) AS ltv_to_cac_ratio,
    ROUND(AVG(is_churned) * 100.0, 2) AS churn_rate_pct,
    RANK() OVER (ORDER BY AVG(ltv_to_cac_ratio) DESC) AS efficiency_rank
FROM customers
GROUP BY acquisition_channel;

-- 4. Regional Revenue & MoM Growth (Intermediate Window Functions)
WITH monthly_region AS (
    SELECT
        t.billing_month,
        c.region,
        ROUND(SUM(t.net_revenue_usd), 2) AS net_revenue_usd
    FROM company_transactions t
    JOIN customers c ON t.customer_id = c.customer_id
    GROUP BY t.billing_month, c.region
)
SELECT
    billing_month,
    region,
    net_revenue_usd,
    LAG(net_revenue_usd) OVER (PARTITION BY region ORDER BY billing_month) AS prev_month_rev,
    ROUND(
        (net_revenue_usd - LAG(net_revenue_usd) OVER (PARTITION BY region ORDER BY billing_month))
        * 100.0 / NULLIF(LAG(net_revenue_usd) OVER (PARTITION BY region ORDER BY billing_month), 0),
        2
    ) AS mom_growth_pct
FROM monthly_region
ORDER BY region, billing_month;
