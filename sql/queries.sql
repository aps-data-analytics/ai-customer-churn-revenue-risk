-- SQL analysis for the SYNTHETIC subscription dataset (SQLite).
-- Each query is preceded by a "-- name:" marker; src/sql_analysis.py runs
-- every query and saves the result as a CSV in outputs/tables/.

-- name: churn_by_plan
SELECT
    plan,
    COUNT(*) AS customers,
    SUM(churned) AS churned_customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    ROUND(AVG(monthly_fee_inr)) AS avg_monthly_fee_inr,
    SUM(monthly_fee_inr) AS total_mrr_inr
FROM customers
GROUP BY plan
ORDER BY churn_rate_pct DESC;

-- name: churn_by_segment_and_contract
SELECT
    segment,
    contract_type,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    SUM(monthly_fee_inr) AS total_mrr_inr,
    SUM(CASE WHEN churned = 1 THEN monthly_fee_inr ELSE 0 END) AS churned_mrr_inr
FROM customers
GROUP BY segment, contract_type
ORDER BY segment, contract_type;

-- name: churn_by_tenure_band
SELECT
    CASE
        WHEN tenure_months <= 3 THEN '0-3 months'
        WHEN tenure_months <= 6 THEN '4-6 months'
        WHEN tenure_months <= 12 THEN '7-12 months'
        WHEN tenure_months <= 24 THEN '13-24 months'
        ELSE '25+ months'
    END AS tenure_band,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    ROUND(AVG(logins_last_30d), 1) AS avg_logins_30d
FROM customers
GROUP BY tenure_band
ORDER BY MIN(tenure_months);

-- name: ai_adoption_and_onboarding
SELECT
    ai_feature_adopted,
    onboarding_completed,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    ROUND(AVG(features_used), 1) AS avg_features_used,
    ROUND(AVG(csat_score), 2) AS avg_csat
FROM customers
GROUP BY ai_feature_adopted, onboarding_completed
ORDER BY ai_feature_adopted DESC, onboarding_completed DESC;

-- name: support_and_payment_friction
SELECT
    CASE
        WHEN support_tickets_90d = 0 THEN '0 tickets'
        WHEN support_tickets_90d <= 2 THEN '1-2 tickets'
        WHEN support_tickets_90d <= 4 THEN '3-4 tickets'
        ELSE '5+ tickets'
    END AS support_band,
    CASE WHEN payment_failures_6m = 0 THEN 'No payment failure' ELSE '1+ payment failures' END AS payment_status,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct
FROM customers
GROUP BY support_band, payment_status
ORDER BY MIN(support_tickets_90d), payment_status;

-- name: acquisition_channel_quality
SELECT
    acquisition_channel,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    ROUND(AVG(monthly_fee_inr)) AS avg_monthly_fee_inr,
    SUM(monthly_fee_inr) AS total_mrr_inr,
    ROUND(AVG(nps_score), 1) AS avg_nps
FROM customers
GROUP BY acquisition_channel
ORDER BY churn_rate_pct DESC;

-- name: revenue_concentration_by_segment
SELECT
    segment,
    COUNT(*) AS customers,
    SUM(monthly_fee_inr) AS total_mrr_inr,
    ROUND(100.0 * SUM(monthly_fee_inr) / (SELECT SUM(monthly_fee_inr) FROM customers), 1) AS mrr_share_pct,
    ROUND(100.0 * AVG(churned), 1) AS churn_rate_pct,
    SUM(CASE WHEN churned = 0 THEN monthly_fee_inr ELSE 0 END) AS active_mrr_inr
FROM customers
GROUP BY segment
ORDER BY total_mrr_inr DESC;

-- name: high_value_active_accounts
SELECT
    customer_id, segment, plan, contract_type, tenure_months,
    monthly_fee_inr, logins_last_30d, support_tickets_90d,
    payment_failures_6m, days_since_last_login
FROM customers
WHERE churned = 0
ORDER BY monthly_fee_inr DESC
LIMIT 25;
