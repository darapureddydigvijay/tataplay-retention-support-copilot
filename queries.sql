-- Part A SQL Queries

-- Churn distribution

SELECT
    churned,
    COUNT(*) AS customers
FROM subscribers
GROUP BY churned;