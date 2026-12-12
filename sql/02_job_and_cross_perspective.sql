-- ============================================================================
-- 02_job_and_cross_perspective.sql
-- Level: Beginner to Intermediate
-- Perspective: Job-Level Workforce Analytics & Cross-Level Business Impact
-- ============================================================================

-- 1. Headcount, Payroll Cost, Utilization & Attrition by Department and Job Level
SELECT
    department,
    job_level,
    COUNT(*) AS headcount,
    ROUND(AVG(annual_salary_usd), 0) AS avg_salary_usd,
    ROUND(SUM(annual_salary_usd), 0) AS total_payroll_usd,
    ROUND(AVG(utilization_pct), 1) AS avg_utilization_pct,
    ROUND(AVG(performance_rating), 2) AS avg_performance_rating,
    ROUND(AVG(attrition_flag) * 100.0, 2) AS attrition_rate_pct
FROM employees_jobs
GROUP BY department, job_level
ORDER BY department,
    CASE job_level
        WHEN 'Junior' THEN 1
        WHEN 'Mid' THEN 2
        WHEN 'Senior' THEN 3
        WHEN 'Lead' THEN 4
    END;

-- 2. Sales Quota Attainment by Job Level (Job-Level Commercial Productivity)
SELECT
    job_level,
    COUNT(*) AS sales_reps,
    ROUND(AVG(quota_usd), 0) AS avg_quota_usd,
    ROUND(AVG(attained_revenue_usd), 0) AS avg_attained_revenue_usd,
    ROUND(AVG(quota_attainment_pct), 1) AS avg_quota_attainment_pct,
    SUM(CASE WHEN quota_attainment_pct >= 100.0 THEN 1 ELSE 0 END) AS reps_at_or_above_quota
FROM employees_jobs
WHERE department = 'Sales'
GROUP BY job_level
ORDER BY avg_quota_attainment_pct DESC;

-- 3. Support Ticket SLA Breaches & CSAT by Rep Job Level & Utilization Band
SELECT
    e.job_level,
    e.utilization_band,
    COUNT(t.ticket_id) AS total_tickets,
    ROUND(AVG(t.resolution_hours), 2) AS avg_resolution_hours,
    ROUND(AVG(t.sla_breached) * 100.0, 2) AS sla_breach_rate_pct,
    ROUND(AVG(t.csat_score), 2) AS avg_csat_score
FROM support_tickets t
JOIN employees_jobs e ON t.assigned_employee_id = e.employee_id
GROUP BY e.job_level, e.utilization_band
ORDER BY sla_breach_rate_pct DESC;

-- 4. Cross-Perspective Bridge: How Support SLA Breaches Impact Company Churn & LTV
SELECT
    CASE
        WHEN sla_breaches = 0 THEN '0 Breaches'
        WHEN sla_breaches = 1 THEN '1 Breach'
        ELSE '2+ Breaches'
    END AS sla_breach_bucket,
    COUNT(*) AS customer_count,
    ROUND(AVG(is_churned) * 100.0, 2) AS churn_rate_pct,
    ROUND(AVG(avg_csat), 2) AS avg_csat,
    ROUND(AVG(lifetime_revenue_usd), 2) AS avg_lifetime_revenue_usd
FROM customers
GROUP BY sla_breach_bucket
ORDER BY churn_rate_pct ASC;
