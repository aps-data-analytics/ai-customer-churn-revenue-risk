# Interview Talking Points — AI Churn & Revenue-at-Risk Project

Be upfront: the data is synthetic (5,000 generated customers, seed 42).
Interviewers respect honesty; the skill shown is the workflow and thinking.

## 60-second summary

"I built an end-to-end churn and revenue-risk project. I generated a
realistic synthetic subscription dataset, analysed it with 8 SQL queries in
SQLite, did EDA in Python, then compared Logistic Regression and Random
Forest churn models. Logistic Regression won with ROC-AUC 0.80. Instead of
stopping at predictions, I multiplied each active customer's churn
probability by their annual revenue to get expected revenue at risk —
₹2.51 crore of ₹13.25 crore — segmented customers into risk bands, and
produced a top-50 retention queue with recommended actions."

## Questions you should be ready for

**Why Logistic Regression over Random Forest?**
Higher ROC-AUC (0.801 vs 0.771), interpretable coefficients for business
stakeholders, and better-calibrated probabilities. Calibration mattered
because probabilities feed the revenue calculation — that's also why I did
not use `class_weight="balanced"`, which inflates probabilities.

**Precision 65% but recall only 35% — is that good?**
At a 0.50 threshold the model is conservative: when it flags someone it's
usually right, but it misses many churners. For a retention campaign I'd
lower the threshold or rank by expected revenue at risk and work down the
list as far as team capacity allows — the right threshold depends on the
cost of outreach vs the value of a saved customer.

**What is revenue at risk, exactly?**
For each active customer: P(churn) × monthly fee × 12. Summed, it's the
expected annual revenue loss if nothing changes. It prioritises a
₹18,000/month account at 40% risk above a ₹500/month account at 80% risk.

**Does AI-feature adoption cause lower churn?**
Not proven. Adopters churn at 15.8% vs 31.1%, but engaged customers
self-select into adoption. I'd run a randomised encouragement test — nudge
half the non-adopters, compare churn — before claiming causation.

**What SQL did you write?**
Joins aren't needed on one table, but I used GROUP BY aggregation, CASE
bands (tenure/support), conditional SUM for churned MRR, a subquery for
revenue share, and ORDER BY/LIMIT for high-value accounts. Queries are in
`sql/queries.sql` and each result is saved as a CSV.

**How did you avoid data leakage?**
Features are behavioural signals available before churn (logins, tickets,
payment failures); the target is excluded from features. With real data I'd
also switch to a time-based split — train on earlier months, test on the
latest — because random splits can leak future information.

**What would you do with real company data?**
Time-based validation, SHAP explanations per account, uplift modelling to
find saveable customers, calibration checks, drift monitoring, and a
Power BI/Tableau dashboard for the customer-success team.

**Biggest business insight?**
Contract type and onboarding. Monthly contracts churn 28.6% vs 17.3%
annual; customers who completed onboarding and adopted the AI feature churn
at 11.7% vs 41.4% for neither. And revenue risk concentrates in Enterprise
despite few accounts — retention effort should follow revenue, not headcount.
