# Business Recommendations - AI Customer Churn & Revenue Risk

> **Synthetic data:** every figure below comes from generated demonstration
> data, not a real company. The value of this document is the decision
> logic: finding -> business action -> how success would be measured.

## Executive summary

- 5,000 synthetic customers, overall churn **24.4%**.
- The selected Logistic Regression model scored ROC-AUC
  **0.801** on a hold-out test set
  (precision 64.9%,
  recall 34.8%).
- Of INR 13.25 crore active annual revenue,
  **INR 2.51 crore (18.9%)**
  is expected revenue at risk.
- 99 active customers are High/Critical risk and
  account for INR 0.20 crore of that expected risk -
  the first retention queue.

## Findings -> actions

### 1. Monthly contracts churn far more than annual contracts
Monthly churn is 28.6% vs 17.3% for annual.
**Action:** offer a targeted annual-plan incentive (e.g. 2 months free) to
engaged monthly customers in months 3-6, before the high-churn early-tenure
window closes. **Measure:** annual conversion rate and 6-month retention of
the offered cohort vs a hold-out group (A/B test, not just before/after).

### 2. AI-feature adoption and onboarding are associated with lower churn
Churn is 15.8% for AI-feature adopters vs 31.1% for non-adopters;
onboarding completers churn at 17.2% vs 35.3%.
**Action:** make AI-feature activation a step in onboarding, with a 14-day
nudge sequence for accounts that have not tried it. **Caution:** engaged
customers may self-select into adoption, so run a randomised encouragement
test before claiming the AI feature *causes* retention.
**Measure:** activation rate, churn of nudged vs control group.

### 3. Payment failure is an early-warning trigger
Customers with 1+ payment failures churn at 30.1% vs
21.4% with none.
**Action:** same-day dunning workflow - retry logic, alternate payment
method prompt, and a human call for High/Critical accounts.
**Measure:** payment recovery rate and churn within 60 days of first failure.

### 4. Acquisition quality differs by channel
Paid Ads has the highest churn (27.0%)
while Referral is lowest (21.4%).
**Action:** judge channels on 12-month retained revenue, not sign-ups or CAC
alone; shift budget only after checking segment/plan mix per channel.
**Measure:** retained MRR per rupee of acquisition spend by channel.

### 5. Work the revenue-risk queue, not just the probability queue
The largest expected revenue at risk sits in the **Enterprise** segment.
**Action:** customer-success outreach ordered by expected revenue at risk
(see `outputs/tables/top_50_priority_accounts.csv`), with save plays matched
to the driver: re-engagement for low logins, support escalation for ticket
spikes, billing help for payment failures.
**Measure:** save rate and retained revenue in the top-50 queue vs similar
untouched accounts.

## What I would do next with real data

1. Replace synthetic data with CRM/billing/product-usage extracts and add a
   time-based train/test split (train on past months, test on the latest).
2. Add SHAP explanations so each flagged account shows *why* it is at risk.
3. Estimate uplift (who can actually be saved) instead of only churn risk.
4. Publish the risk bands to a Power BI / Tableau dashboard refreshed weekly.
5. Track model drift and recalibrate probabilities quarterly.
