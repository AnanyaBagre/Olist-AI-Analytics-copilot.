-- Monthly cohort retention (uses customer_unique_id, NOT customer_id)
WITH first_order AS (
  SELECT c.customer_unique_id,
         MIN(DATE_FORMAT(o.order_purchase_timestamp,'%Y-%m-01')) AS cohort_month
  FROM orders o JOIN customers c USING(customer_id)
  GROUP BY c.customer_unique_id
),
activity AS (
  SELECT DISTINCT c.customer_unique_id,
         DATE_FORMAT(o.order_purchase_timestamp,'%Y-%m-01') AS order_month
  FROM orders o JOIN customers c USING(customer_id)
)
SELECT f.cohort_month,
       TIMESTAMPDIFF(MONTH, f.cohort_month, a.order_month) AS month_index,
       COUNT(DISTINCT a.customer_unique_id) AS active_customers
FROM first_order f JOIN activity a USING(customer_unique_id)
GROUP BY f.cohort_month, month_index
ORDER BY f.cohort_month, month_index;
