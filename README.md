# Olist-AI-Analytics-copilot.
# AI Analytics Copilot: Olist E-commerce

End-to-end analytics project on 100K+ Brazilian e-commerce orders (Olist): SQL analytics, ML (late-delivery prediction with SHAP, RFM customer segmentation), and a GenAI text-to-SQL assistant.

**Status:** In progress. SQL, ML and AI app code are complete; results and screenshots are being added.

## 1. Business problem
The company faces late deliveries and low repeat-purchase rates. Goals: find what drives delays, predict risky orders, segment customers for retention, and let non-technical managers query data in plain English.

**Stakeholders:** Operations head, Marketing/CRM lead, Category managers
**KPIs:** Late delivery %, avg review score, repeat-customer rate, AOV, monthly revenue growth

## 2. Tech stack
Python (pandas, scikit-learn, XGBoost, SHAP), MySQL, Streamlit, Claude API (LLM), Power BI

## 3. Project structure
```
data/      Olist CSVs (not committed)
sql/       Revenue, late delivery, cohort retention, review-vs-delay queries
src/       load_data.py, late_delivery_model.py, rfm_segmentation.py
app/       streamlit_app.py (text-to-SQL copilot)
reports/   SHAP plot, RFM summary, screenshots
```

## 4. How to run
```bash
pip install -r requirements.txt
cp .env.example .env            # add DB_URL and API key
# download Olist CSVs from Kaggle into data/
python src/load_data.py
python src/late_delivery_model.py
python src/rfm_segmentation.py
streamlit run app/streamlit_app.py
```

## 5. Key findings and recommendations
_Results will be added after running the analysis on the full dataset._

| Finding | Evidence | Recommendation | Expected impact |
|---|---|---|---|
| Late deliveries lower review scores | Avg review X (on time) vs Y (late) | Prioritise delay-prone routes/sellers | Fewer 1-2 star reviews |
| Top SHAP drivers of delay: ___ | `reports/shap_summary.png` | ___ | ___ |
| Segment ___ drives Z% of revenue | `reports/rfm_segment_summary.csv` | Win-back offer for at-risk high-value | ___ |

## 6. Model results
_To be added after training._

| Model | Recall (late) | Precision (late) | PR-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | | | |
| XGBoost | | | |

Only ~8% of orders are late, so accuracy is misleading; I use recall/precision/PR-AUC, `scale_pos_weight`, and a **time-based split** to avoid leakage.

## 7. GenAI layer
Text-to-SQL: question + schema -> LLM -> SQL validated as read-only (blocks DROP/DELETE etc.) -> run on MySQL -> auto-retry on error -> LLM explains result.

## 8. Roadmap
- [ ] Distance feature from geolocation table
- [ ] Text-to-SQL evaluation on 30 questions (accuracy, latency)
- [ ] RAG over customer reviews (ChromaDB)
- [ ] FastAPI + Docker deployment

_Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle)._
