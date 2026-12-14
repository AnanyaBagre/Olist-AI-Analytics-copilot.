-- Monthly revenue with month-over-month growth
WITH monthly AS (
  SELECT DATE_FORMAT(o.order_purchase_timestamp,'%Y-%m') AS month,
         SUM(p.payment_value) AS revenue
  FROM orders o JOIN order_payments p USING(order_id)
  WHERE o.order_status = 'delivered'
  GROUP BY month
)
SELECT month, revenue,
       ROUND(100*(revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 1) AS mom_growth_pct
FROM monthly;
