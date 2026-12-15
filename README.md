# AI Analytics Copilot: Olist E-commerce

End-to-end analytics project on 100K+ Brazilian e-commerce orders (Olist): SQL analytics, ML (late-delivery prediction with SHAP, RFM customer segmentation), and a GenAI text-to-SQL assistant.

**Live demo:** _add Streamlit link_ | **Dashboard:** _add Power BI link/screenshot_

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

### Customer segmentation (RFM + K-Means, k=4)
| Segment | Customers | Avg recency (days) | Avg orders | Avg spend (R$) | Revenue share |
|---|---|---|---|---|---|
| Recent one-time buyers | 49,467 | 127 | 1.0 | 123 | 39.6% |
| Lapsed one-time buyers | 36,541 | 387 | 1.0 | 124 | 29.4% |
| High-value one-timers (at risk) | 4,548 | 231 | 1.0 | 862 | 25.4% |
| Repeat customers | 2,801 | 219 | 2.1 | 309 | 5.6% |

- **Finding:** about 97% of customers bought only once. A small group of 4,548 high-spend customers (about 5% of customers) brings 25.4% of revenue and has not returned for about 8 months.
- **Recommendation:** run a personalised win-back offer and priority delivery for the high-value segment, a 30-60 day second-purchase nudge for recent buyers, and a low-cost reactivation email for lapsed buyers.

### Late-delivery drivers (SHAP)
![SHAP summary](shap_summary.png)

- Orders with short estimated delivery windows are the most at risk of being late.
- Higher freight cost and cross-state shipments increase late risk. Customers in Bahia and Pernambuco show higher risk.
- **Recommendation:** flag short-promise and high-freight orders for faster handling, pad delivery estimates for risky routes, and onboard sellers closer to the Northeast.

_SHAP shows what the model relies on, not proven cause and effect._

## 6. Model results
Time-based split: trained on the first 80% of orders, tested on the last 20% (19,294 orders, 5.3% late; random PR-AUC baseline = 0.05).

| Model | Recall (late) | Precision (late) | PR-AUC |
|---|---|---|---|
| v1 Logistic Regression (balanced) | 0.82 | 0.09 | 0.114 |
| v1 XGBoost (scale_pos_weight) | 0.27 | 0.11 | 0.112 |
| v2 XGBoost + distance + seller history (tuned threshold) | 0.32 | 0.07 | 0.075 |

**Takeaway:** order-level features carry weak signal (PR-AUC about 2x random in v1). Adding seller-customer distance and seller history did not improve results on a time-based test set. The late rate in the test period (5.3%) is lower than in the full data (8.1%), so patterns from earlier months may not hold later. Reliable prediction would need carrier and seller handling-time data, which this dataset does not have.

**How the model is used:** SHAP explains the drivers of delay (see section 5). The model is not meant as a production predictor.

## 7. GenAI layer
Text-to-SQL: question + schema -> LLM -> SQL validated as read-only (blocks DROP/DELETE etc.) -> run on MySQL -> auto-retry on error -> LLM explains result.

## 8. Roadmap
- [ ] Distance feature from geolocation table
- [ ] Text-to-SQL evaluation on 30 questions (accuracy, latency)
- [ ] RAG over customer reviews (ChromaDB)
- [ ] FastAPI + Docker deployment

_Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle)._
