"""RFM features + K-Means customer segmentation."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os
from db import get_engine
os.makedirs("reports", exist_ok=True)

engine = get_engine()
df = pd.read_sql("""
SELECT c.customer_unique_id,
       MAX(o.order_purchase_timestamp) AS last_order,
       COUNT(DISTINCT o.order_id) AS frequency,
       SUM(p.payment_value) AS monetary
FROM orders o
JOIN customers c USING(customer_id)
JOIN order_payments p USING(order_id)
WHERE o.order_status='delivered'
GROUP BY c.customer_unique_id
""", engine)

df["last_order"] = pd.to_datetime(df["last_order"])
df["recency"] = (df.last_order.max() - df.last_order).dt.days
feats = df[["recency", "frequency", "monetary"]].copy()
feats["monetary"] = feats["monetary"].clip(upper=feats["monetary"].quantile(0.99))
feats["frequency"] = feats["frequency"].clip(upper=5)
X = StandardScaler().fit_transform(feats)

# Pick k with silhouette score
best_k, best_s = 2, -1
for k in range(3, 7):
    s = silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X),
                         sample_size=10000, random_state=42)
    print(f"k={k} silhouette={s:.3f}")
    if s > best_s: best_k, best_s = k, s

df["segment"] = KMeans(best_k, n_init=10, random_state=42).fit_predict(X)
summary = df.groupby("segment").agg(customers=("customer_unique_id", "count"),
                                    avg_recency=("recency", "mean"),
                                    avg_frequency=("frequency", "mean"),
                                    avg_monetary=("monetary", "mean"),
                                    revenue=("monetary", "sum")).round(1)
summary["revenue_share_pct"] = (100 * summary.revenue / summary.revenue.sum()).round(1)
print(summary)
summary.to_csv("reports/rfm_segment_summary.csv")
df.to_csv("reports/rfm_customers.csv", index=False)
print("\nNOW: name each segment (e.g. 'Champions', 'At-risk high value') and add a business action in the README.")
