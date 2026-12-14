"""AI Analytics Copilot: plain-English question -> safe SQL -> result -> explanation."""
import os, re, sys
import pandas as pd
import streamlit as st
from anthropic import Anthropic
from sqlalchemy import text
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from db import get_engine

MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
client = Anthropic()
engine = get_engine()

SCHEMA = """MySQL tables (Olist e-commerce):
orders(order_id, customer_id, order_status, order_purchase_timestamp, order_delivered_customer_date, order_estimated_delivery_date)
order_items(order_id, order_item_id, product_id, seller_id, price, freight_value)
order_payments(order_id, payment_type, payment_installments, payment_value)
order_reviews(review_id, order_id, review_score, review_comment_message)
customers(customer_id, customer_unique_id, customer_city, customer_state)
sellers(seller_id, seller_city, seller_state)
products(product_id, product_category_name, product_weight_g)
product_category_name_translation(product_category_name, product_category_name_english)
Notes: use customer_unique_id for unique customers. Late = order_delivered_customer_date > order_estimated_delivery_date."""

BLOCKED = re.compile(r"\b(insert|update|delete|drop|alter|truncate|create|grant|replace)\b", re.I)

def ask_llm(prompt: str, system: str) -> str:
    r = client.messages.create(model=MODEL, max_tokens=1000, system=system,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text.strip()

def to_sql(question: str, error: str = "") -> str:
    system = f"You write one read-only MySQL SELECT query. Output ONLY SQL, no markdown.\n{SCHEMA}"
    prompt = question + (f"\nPrevious attempt failed with: {error}. Fix it." if error else "")
    sql = ask_llm(prompt, system)
    return re.sub(r"```(sql)?", "", sql).strip().rstrip(";")

def is_safe(sql: str) -> bool:
    return sql.lower().lstrip().startswith(("select", "with")) and not BLOCKED.search(sql) and ";" not in sql

def run_sql(sql: str) -> pd.DataFrame:
    if "limit" not in sql.lower():
        sql += " LIMIT 200"
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)

st.title("AI Analytics Copilot")
st.caption("Ask business questions about Olist e-commerce data in plain English.")
q = st.text_input("Your question", "Which product categories have the highest late delivery rate?")

if st.button("Ask") and q:
    sql, df, err = "", None, ""
    for attempt in range(2):  # one retry on error
        sql = to_sql(q, err)
        if not is_safe(sql):
            st.error("Blocked: only read-only SELECT queries are allowed."); st.code(sql, "sql"); st.stop()
        try:
            df = run_sql(sql); break
        except Exception as e:
            err = str(e)[:300]
    if df is None:
        st.error(f"Query failed: {err}"); st.code(sql, "sql"); st.stop()
    st.subheader("Generated SQL"); st.code(sql, "sql")
    st.subheader("Result"); st.dataframe(df)
    summary = ask_llm(f"Question: {q}\nResult (first rows):\n{df.head(20).to_string()}\n"
                      "Explain the answer in 3 short sentences for a business manager and give one recommendation.",
                      "You are a business analyst.")
    st.subheader("Insight"); st.write(summary)
