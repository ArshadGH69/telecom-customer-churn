-- Grouped cancellation and known billing exposure in the synthetic cohort.
WITH segmented AS (
  SELECT contract, network, churn, monthly_bill,
         CASE WHEN tenure < 12 THEN '01-11 months'
              WHEN tenure <= 36 THEN '12-36 months'
              ELSE '37-72 months' END AS tenure_band
  FROM accounts
)
SELECT contract, network, tenure_band,
       COUNT(*) AS accounts, SUM(churn) AS cancellations,
       ROUND(100.0 * AVG(churn), 2) AS churn_pct,
       COUNT(*) - COUNT(monthly_bill) AS missing_bills,
       ROUND(SUM(CASE WHEN churn = 1 THEN monthly_bill ELSE 0 END), 2) AS known_cancelled_mrr
FROM segmented
GROUP BY contract, network, tenure_band
ORDER BY contract, network, tenure_band;
