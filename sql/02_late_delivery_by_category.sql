-- Late delivery rate by product category
SELECT t.product_category_name_english AS category,
       COUNT(DISTINCT o.order_id) AS orders,
       ROUND(100*AVG(o.order_delivered_customer_date > o.order_estimated_delivery_date),1) AS late_pct
FROM orders o
JOIN order_items i USING(order_id)
JOIN products pr USING(product_id)
JOIN product_category_name_translation t USING(product_category_name)
WHERE o.order_status='delivered'
GROUP BY category
HAVING orders > 100
ORDER BY late_pct DESC;
