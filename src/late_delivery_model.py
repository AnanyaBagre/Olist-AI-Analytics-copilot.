"""XGBoost late-delivery model + logistic baseline + SHAP explainability."""
import pandas as pd, numpy as np, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, average_precision_score
import os
from db import get_engine
os.makedirs("reports", exist_ok=True)

engine = get_engine()
query = """
SELECT o.order_id, o.order_purchase_timestamp AS purchase_ts,
       DATEDIFF(o.order_estimated_delivery_date, o.order_purchase_timestamp) AS est_days,
       (o.order_delivered_customer_date > o.order_estimated_delivery_date) AS is_late,
       SUM(i.price) AS price, SUM(i.freight_value) AS freight,
       COUNT(*) AS n_items,
       AVG(p.product_weight_g) AS weight_g,
       AVG(p.product_length_cm*p.product_height_cm*p.product_width_cm) AS volume_cm3,
       (c.customer_state = MIN(s.seller_state)) AS same_state,
       c.customer_state, MIN(s.seller_state) AS seller_state
FROM orders o
JOIN order_items i USING(order_id)
JOIN products p USING(product_id)
JOIN customers c USING(customer_id)
JOIN sellers s USING(seller_id)
WHERE o.order_status='delivered' AND o.order_delivered_customer_date IS NOT NULL
GROUP BY o.order_id, c.customer_state, o.order_purchase_timestamp,
         o.order_estimated_delivery_date, o.order_delivered_customer_date
"""
df = pd.read_sql(query, engine)
df["purchase_ts"] = pd.to_datetime(df["purchase_ts"])
df["dow"] = df.purchase_ts.dt.dayofweek
df["month"] = df.purchase_ts.dt.month
df["freight_ratio"] = df.freight / df.price.replace(0, np.nan)
df = pd.get_dummies(df, columns=["customer_state", "seller_state"], drop_first=True)

# Time-based split (no future leakage)
df = df.sort_values("purchase_ts")
cut = int(len(df) * 0.8)
X = df.drop(columns=["order_id", "purchase_ts", "is_late"]).astype(float)
y = df["is_late"].astype(int)
X_tr, X_te, y_tr, y_te = X[:cut], X[cut:], y[:cut], y[cut:]

# Baseline: logistic regression
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
base.fit(X_tr.fillna(0), y_tr)
print("=== Baseline (Logistic Regression) ===")
print(classification_report(y_te, base.predict(X_te.fillna(0))))
print("PR-AUC:", average_precision_score(y_te, base.predict_proba(X_te.fillna(0))[:, 1]))

# XGBoost with imbalance handling
spw = (y_tr == 0).sum() / (y_tr == 1).sum()
model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                      scale_pos_weight=spw, eval_metric="aucpr")
model.fit(X_tr, y_tr)
print("=== XGBoost ===")
print(classification_report(y_te, model.predict(X_te)))
print("PR-AUC:", average_precision_score(y_te, model.predict_proba(X_te)[:, 1]))

# SHAP
sample = X_te.sample(min(2000, len(X_te)), random_state=1)
sv = shap.TreeExplainer(model).shap_values(sample)
shap.summary_plot(sv, sample, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=150)
print("Saved reports/shap_summary.png")
