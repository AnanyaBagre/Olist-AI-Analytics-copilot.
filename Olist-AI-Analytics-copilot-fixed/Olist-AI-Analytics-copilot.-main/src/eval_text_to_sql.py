"""Quick evaluation of the text-to-SQL copilot.
Measures: % of questions that produce a safe, executable query, and avg latency.
NOTE: execution success is not the same as correctness. Manually check the
printed results for a few questions and report both numbers honestly.
Run from project root:  python src/eval_text_to_sql.py
"""
import os, sys, time
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.append(os.path.dirname(__file__))
import pandas as pd
from anthropic import Anthropic
from sqlalchemy import text
import re
from db import get_engine

MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
client = Anthropic()
engine = get_engine()

# Reuse schema + safety logic from the app (copied to avoid importing Streamlit)
src = open(os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")).read()
SCHEMA = re.search(r'SCHEMA = """(.*?)"""', src, re.S).group(1)
BLOCKED = re.compile(r"\b(insert|update|delete|drop|alter|truncate|create|grant|replace)\b", re.I)

def to_sql(q, err=""):
    system = f"You write one read-only MySQL SELECT query. Output ONLY SQL, no markdown.\n{SCHEMA}"
    prompt = q + (f"\nPrevious attempt failed with: {err}. Fix it." if err else "")
    r = client.messages.create(model=MODEL, max_tokens=1000, system=system,
                               messages=[{"role": "user", "content": prompt}])
    return re.sub(r"```(sql)?", "", r.content[0].text.strip()).strip().rstrip(";")

def safe(sql):
    return sql.lower().lstrip().startswith(("select", "with")) and not BLOCKED.search(sql) and ";" not in sql

QUESTIONS = [
    "What is the total revenue per month?",
    "Which 5 product categories have the highest late delivery rate?",
    "What is the average review score for late vs on-time orders?",
    "How many unique customers placed more than one order?",
    "Which states have the most customers?",
    "What are the top 10 sellers by revenue?",
    "What is the average freight value per product category?",
    "Which payment type is used most often?",
    "What is the average order value (AOV)?",
    "How many orders were delivered each year?",
    "Which product categories have the lowest average review score?",
    "What percentage of orders are paid in installments?",
    "Which seller states have the highest late delivery rate?",
    "What is the average delivery time in days by customer state?",
    "How many orders have a review score of 1?",
]

rows = []
for q in QUESTIONS:
    t0, err, ok, sql = time.time(), "", False, ""
    for _ in range(2):
        sql = to_sql(q, err)
        if not safe(sql):
            err = "unsafe sql"; continue
        try:
            with engine.connect() as c:
                pd.read_sql(text(sql + ("" if "limit" in sql.lower() else " LIMIT 200")), c)
            ok = True; break
        except Exception as e:
            err = str(e)[:200]
    rows.append({"question": q, "executed": ok, "seconds": round(time.time() - t0, 1), "sql": sql})
    print(("OK   " if ok else "FAIL ") + q)

df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv("reports/text_to_sql_eval.csv", index=False)
print(f"\nExecuted: {df.executed.sum()}/{len(df)} | avg latency: {df.seconds.mean():.1f}s")
print("Saved reports/text_to_sql_eval.csv -> now MANUALLY check each SQL for correctness.")
