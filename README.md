# AI Customer Churn & Revenue-at-Risk Analysis

**Python · SQL (SQLite) · Machine Learning · Business Analysis**

> ⚠️ **Synthetic data disclosure:** This project uses a generated dataset of
> 5,000 fictional subscription customers (`data/synthetic_subscriptions.csv`,
> seed 42). No real company or customer data is used. The point of the
> project is to demonstrate the full analyst workflow — business question →
> SQL → EDA → ML model → revenue impact → recommended actions — on data with
> realistic structure.

## Business problem

A subscription (SaaS-style) business loses revenue when customers churn.
Leadership asks three questions:

1. **Who is likely to churn, and why?**
2. **How much annual revenue is at risk, and where is it concentrated?**
3. **Which customers should the retention team contact first, and what
   should they do?**

## What I built

| Stage | Tool | Output |
|---|---|---|
| Synthetic data generation | Python (NumPy/Pandas) | `data/synthetic_subscriptions.csv` |
| SQL analysis | SQLite, 8 queries in `sql/queries.sql` | `outputs/tables/sql_*.csv` |
| Exploratory analysis | Pandas + Matplotlib | 6 charts, summary/correlation tables |
| Churn modelling | scikit-learn: Logistic Regression vs Random Forest | ROC-AUC, precision/recall/F1, confusion matrix |
| Revenue-at-risk scoring | P(churn) × monthly fee × 12 per active account | Risk bands + top-50 priority queue |
| Business recommendations | Findings → action → success metric | `outputs/business_recommendations.md` |

## Verified results (from actually running the pipeline)

- **5,000** synthetic customers, overall churn **24.4%**.
- Hold-out test set (1,000 customers, stratified 80/20 split):
  - **Logistic Regression — ROC-AUC 0.801**, accuracy 79.5%, precision 64.9%,
    recall 34.8% at a 0.50 threshold.
  - Random Forest — ROC-AUC 0.771, accuracy 76.3%, precision 51.5%,
    recall 50.0%.
  - Logistic Regression was selected: better ranking (ROC-AUC), interpretable
    coefficients, and calibrated probabilities — which matter because the
    probabilities are multiplied by revenue. (No `class_weight="balanced"`,
    deliberately, to keep probabilities calibrated.)
- **Revenue at risk:** of ₹13.25 crore active annual revenue,
  **₹2.51 crore (18.9%)** is expected revenue at risk.
  **99 customers** are High/Critical risk (P(churn) ≥ 0.60); the largest
  expected risk sits in the **Enterprise** segment (₹83.9 lakh), even though
  it has the fewest accounts — a classic revenue-concentration finding.
- Key patterns found by SQL + EDA:
  - Monthly contracts churn at **28.6%** vs **17.3%** for annual contracts.
  - AI-feature adopters churn at **15.8%** vs **31.1%** for non-adopters;
    onboarding completers **17.2%** vs **35.3%**. Customers with both churn
    at just **11.7%**; with neither, **41.4%**. (Association, not proven
    causation — see recommendations for the A/B test design.)
  - Customers with 1+ payment failures churn at **30.1%** vs **21.4%**.
  - Early tenure is fragile: **35.0%** churn in months 0–3 vs **18.4%** at
    25+ months.
  - Paid Ads has the highest channel churn (**27.0%**); Referral the lowest
    (**21.4%**) — judge channels on retained revenue, not sign-ups.
  - Strongest churn correlates: days since last login (+0.31), logins in
    last 30 days (−0.31), features used (−0.30).

Full numbers: `outputs/metrics.json`. Recommended actions with success
metrics: `outputs/business_recommendations.md`. Interview preparation:
`interview_talking_points.md`.

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_project.py
```

This regenerates the data, SQLite database, all tables, charts, model
metrics and recommendations in about 10 seconds. Individual stages can be
run separately, e.g. `python src/model.py`.

## Project structure

```
01-ai-customer-churn-revenue-risk/
├── run_project.py            # one-command end-to-end pipeline
├── requirements.txt
├── src/
│   ├── generate_data.py      # synthetic data (seed 42)
│   ├── sql_analysis.py       # loads SQLite, runs sql/queries.sql
│   ├── eda.py                # summary tables + 6 charts
│   ├── model.py              # model comparison, scoring, revenue at risk
│   └── recommendations.py    # writes business recommendations from outputs
├── sql/queries.sql           # 8 business SQL queries
├── data/                     # generated CSV + SQLite DB
├── outputs/
│   ├── metrics.json
│   ├── business_recommendations.md
│   ├── charts/               # 10 PNG charts
│   └── tables/               # SQL, EDA, risk-band and top-50 CSVs
└── interview_talking_points.md
```

## Data dictionary (key fields)

`segment` (Consumer/SMB/Mid-Market/Enterprise), `plan` (Basic/Pro/Business),
`contract_type` (Monthly/Annual), `tenure_months`, `seats`,
`monthly_fee_inr`, `discount_pct`, `onboarding_completed`,
`ai_feature_adopted`, `logins_last_30d`, `active_days_last_30d`,
`features_used`, `integrations_count`, `usage_trend_pct`,
`days_since_last_login`, `support_tickets_90d`, `csat_score`,
`payment_failures_6m`, `nps_score`, `churned` (target).

## Limitations & next steps

- Synthetic data: relationships were designed in, so effect sizes are
  illustrative, not market evidence.
- Random train/test split; with real data I would use a time-based split to
  avoid leakage and mimic production scoring.
- Next: SHAP explanations per flagged account, uplift modelling (who can be
  *saved*, not just who will churn), probability calibration checks, and a
  Power BI/Tableau dashboard of the risk bands refreshed weekly.

---

## For Naukri profile (copy-paste)

**Project title:**
AI Customer Churn & Revenue-at-Risk Analysis (Python, SQL, Machine Learning)

**Project description:**
Built an end-to-end churn analytics project on a synthetic dataset of 5,000
subscription customers. Wrote 8 SQL queries (SQLite) to analyse churn by
plan, segment, contract type, tenure, acquisition channel and AI-feature
adoption. Performed EDA in Python (Pandas, Matplotlib) and compared Logistic
Regression vs Random Forest churn models in scikit-learn (best ROC-AUC
0.801 on a hold-out test set). Scored active customers by churn probability,
converted risk into expected annual revenue at risk (₹2.51 crore of
₹13.25 crore active revenue), segmented accounts into Low/Medium/High/
Critical risk bands, and produced a top-50 retention priority list with
business recommendations and success metrics. Note: synthetic data used for
portfolio demonstration.

**Skills used:** Python, SQL, SQLite, Pandas, NumPy, Matplotlib,
scikit-learn, Machine Learning, Logistic Regression, Random Forest,
Exploratory Data Analysis, Business Analysis, Customer Churn Analysis,
Revenue Analysis, Data Visualisation
