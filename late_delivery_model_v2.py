"""Late-delivery model v2.
Improvements over v1:
  - seller-to-customer DISTANCE (km) from the geolocation table
  - seller HISTORICAL late rate (computed without peeking at the future)
  - 'month' removed (seasonality does not generalise across years)
  - decision threshold chosen on a validation slice, then evaluated once on the test set
Tables are read with simple SELECTs and joined in pandas (no heavy MySQL temp files)."""
import pandas as pd, numpy as np, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, average_precision_score,
                             precision_score, recall_score, roc_auc_score)
from db import get_engine

engine = get_engine()
def read(table, cols):
    return pd.read_sql(f"SELECT {cols} FROM {table}", engine)

orders = read("orders", "order_id, customer_id, order_status, order_purchase_timestamp, "
                        "order_delivered_customer_date, order_estimated_delivery_date")
items = read("order_items", "order_id, product_id, seller_id, price, freight_value")
products = read("products", "product_id, product_weight_g, product_length_cm, product_height_cm, product_width_cm")
customers = read("customers", "customer_id, customer_state, customer_zip_code_prefix")
sellers = read("sellers", "seller_id, seller_state, seller_zip_code_prefix")
geo = read("geolocation", "geolocation_zip_code_prefix, geolocation_lat, geolocation_lng")
geo = geo.groupby("geolocation_zip_code_prefix", as_index=False).agg(
    lat=("geolocation_lat", "mean"), lng=("geolocation_lng", "mean"))

for c in ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]:
    orders[c] = pd.to_datetime(orders[c], errors="coerce")
orders = orders[(orders.order_status == "delivered") & orders.order_delivered_customer_date.notna()]

items = items.merge(products, on="product_id", how="left")
items["volume_cm3"] = items.product_length_cm * items.product_height_cm * items.product_width_cm
agg = items.groupby("order_id").agg(price=("price", "sum"), freight=("freight_value", "sum"),
                                    n_items=("product_id", "size"),
                                    weight_g=("product_weight_g", "mean"),
                                    volume_cm3=("volume_cm3", "mean"),
                                    seller_id=("seller_id", "first")).reset_index()

df = (orders.merge(agg, on="order_id").merge(customers, on="customer_id", how="left")
            .merge(sellers, on="seller_id", how="left"))

# --- Distance feature (haversine) ---
cg = geo.rename(columns={"geolocation_zip_code_prefix": "customer_zip_code_prefix", "lat": "c_lat", "lng": "c_lng"})
sg = geo.rename(columns={"geolocation_zip_code_prefix": "seller_zip_code_prefix", "lat": "s_lat", "lng": "s_lng"})
df = df.merge(cg, on="customer_zip_code_prefix", how="left").merge(sg, on="seller_zip_code_prefix", how="left")
lat1, lon1, lat2, lon2 = map(np.radians, [df.c_lat, df.c_lng, df.s_lat, df.s_lng])
a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
df["distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))

df["is_late"] = (df.order_delivered_customer_date > df.order_estimated_delivery_date).astype(int)
df["est_days"] = (df.order_estimated_delivery_date - df.order_purchase_timestamp).dt.days
df["same_state"] = (df.customer_state == df.seller_state).astype(int)
df["dow"] = df.order_purchase_timestamp.dt.dayofweek
df["freight_ratio"] = df.freight / df.price.replace(0, np.nan)
df["km_per_est_day"] = df.distance_km / df.est_days.replace(0, np.nan)

# --- Time-based split ---
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
cut = int(len(df) * 0.8)
train_idx, test_idx = df.index[:cut], df.index[cut:]
print("Orders:", len(df), "| Late rate:", round(df.is_late.mean() * 100, 1), "%")

# --- Seller history feature (no future leakage) ---
prior, m = df.loc[train_idx, "is_late"].mean(), 10
tr = df.loc[train_idx, ["seller_id", "is_late"]]
cum_late = tr.groupby("seller_id").is_late.cumsum() - tr.is_late      # excludes the current order
cum_n = tr.groupby("seller_id").cumcount()
df.loc[train_idx, "seller_late_rate"] = (cum_late + prior * m) / (cum_n + m)
df.loc[train_idx, "seller_orders_before"] = cum_n
final = tr.groupby("seller_id").is_late.agg(["sum", "count"])
te_sellers = df.loc[test_idx, "seller_id"]
s_sum = te_sellers.map(final["sum"]).fillna(0)
s_cnt = te_sellers.map(final["count"]).fillna(0)
df.loc[test_idx, "seller_late_rate"] = (s_sum + prior * m) / (s_cnt + m)
df.loc[test_idx, "seller_orders_before"] = s_cnt

feat = ["est_days", "price", "freight", "n_items", "weight_g", "volume_cm3", "same_state", "dow",
        "freight_ratio", "distance_km", "km_per_est_day", "seller_late_rate", "seller_orders_before",
        "customer_state"]
X = pd.get_dummies(df[feat], columns=["customer_state"], drop_first=True).astype(float)
y = df["is_late"]
X_tr, X_te, y_tr, y_te = X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]

# --- Fit on first 80% of train, pick threshold on last 20% of train (validation) ---
vcut = int(len(X_tr) * 0.8)
X_fit, X_val, y_fit, y_val = X_tr.iloc[:vcut], X_tr.iloc[vcut:], y_tr.iloc[:vcut], y_tr.iloc[vcut:]
spw = (y_fit == 0).sum() / (y_fit == 1).sum()
model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr")
model.fit(X_fit, y_fit)

pv = model.predict_proba(X_val)[:, 1]
best_t = 0.5
for t in np.arange(0.9, 0.05, -0.01):          # highest threshold that still gives recall >= 0.5
    if recall_score(y_val, pv >= t, zero_division=0) >= 0.5:
        best_t = round(float(t), 2); break

pt = model.predict_proba(X_te)[:, 1]
print("\n=== XGBoost v2 (default threshold 0.5) ===")
print(classification_report(y_te, pt >= 0.5, zero_division=0))
print(f"=== XGBoost v2 (tuned threshold {best_t}, chosen on validation) ===")
print(classification_report(y_te, pt >= best_t, zero_division=0))
print("PR-AUC:", round(average_precision_score(y_te, pt), 3),
      "| ROC-AUC:", round(roc_auc_score(y_te, pt), 3),
      "| random PR-AUC baseline:", round(y_te.mean(), 3))

sample = X_te.sample(min(2000, len(X_te)), random_state=1)
sv = shap.TreeExplainer(model).shap_values(sample)
shap.summary_plot(sv, sample, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary_v2.png", dpi=150)
print("\nSaved reports/shap_summary_v2.png")