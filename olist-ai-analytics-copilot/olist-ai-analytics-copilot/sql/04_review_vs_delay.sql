-- Does lateness hurt review scores?
SELECT (o.order_delivered_customer_date > o.order_estimated_delivery_date) AS is_late,
       COUNT(*) AS orders,
       ROUND(AVG(r.review_score),2) AS avg_review
FROM orders o JOIN order_reviews r USING(order_id)
WHERE o.order_status='delivered' AND o.order_delivered_customer_date IS NOT NULL
GROUP BY is_late;
