"""Write business recommendations using the actual computed outputs.

All figures come from the synthetic dataset, so the recommendations show
*how* a business analyst would act on this evidence - they are not claims
about a real company. Associations are not proof of causation.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"


def pct(df: pd.DataFrame, column: str, value) -> float:
    return float(df.loc[df[column] == value, "churn_rate_pct"].iloc[0])


def main() -> None:
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    contract = pd.read_csv(TABLE_DIR / "sql_churn_by_segment_and_contract.csv")
    ai = pd.read_csv(TABLE_DIR / "sql_ai_adoption_and_onboarding.csv")
    channel = pd.read_csv(TABLE_DIR / "sql_acquisition_channel_quality.csv")
    risk = pd.read_csv(TABLE_DIR / "revenue_at_risk_by_band.csv", index_col=0)
    segment_risk = pd.read_csv(TABLE_DIR / "revenue_at_risk_by_segment.csv", index_col=0)

    monthly = contract[contract.contract_type == "Monthly"]
    annual = contract[contract.contract_type == "Annual"]
    monthly_churn = (monthly.churned_mrr_inr.sum() / monthly.total_mrr_inr.sum() * 100)
    # Customer-weighted churn by contract, recomputed from band table inputs:
    df = pd.read_csv(ROOT / "data" / "synthetic_subscriptions.csv")
    churn_by_contract = df.groupby("contract_type")["churned"].mean() * 100
    churn_by_ai = df.groupby("ai_feature_adopted")["churned"].mean() * 100
    churn_by_onboarding = df.groupby("onboarding_completed")["churned"].mean() * 100
    churn_by_payment = df.groupby(df["payment_failures_6m"] > 0)["churned"].mean() * 100
    worst_channel = channel.sort_values("churn_rate_pct", ascending=False).iloc[0]
    best_channel = channel.sort_values("churn_rate_pct").iloc[0]
    top_segment = segment_risk.index[0]
    high_critical_risk = risk.loc[["High", "Critical"], "expected_revenue_at_risk_inr"].sum()
    total_risk = metrics["expected_annual_revenue_at_risk_inr"]

    text = f"""# Business Recommendations - AI Customer Churn & Revenue Risk

> **Synthetic data:** every figure below comes from generated demonstration
> data, not a real company. The value of this document is the decision
> logic: finding -> business action -> how success would be measured.

## Executive summary

- {metrics['customers']:,} synthetic customers, overall churn **{metrics['churn_rate']:.1%}**.
- The selected {metrics['selected_model']} model scored ROC-AUC
  **{metrics['selected_model_test_metrics']['roc_auc']:.3f}** on a hold-out test set
  (precision {metrics['selected_model_test_metrics']['precision']:.1%},
  recall {metrics['selected_model_test_metrics']['recall']:.1%}).
- Of INR {metrics['active_annual_revenue_inr'] / 1e7:.2f} crore active annual revenue,
  **INR {total_risk / 1e7:.2f} crore ({total_risk / metrics['active_annual_revenue_inr']:.1%})**
  is expected revenue at risk.
- {metrics['high_or_critical_customers']:,} active customers are High/Critical risk and
  account for INR {high_critical_risk / 1e7:.2f} crore of that expected risk -
  the first retention queue.

## Findings -> actions

### 1. Monthly contracts churn far more than annual contracts
Monthly churn is {churn_by_contract['Monthly']:.1f}% vs {churn_by_contract['Annual']:.1f}% for annual.
**Action:** offer a targeted annual-plan incentive (e.g. 2 months free) to
engaged monthly customers in months 3-6, before the high-churn early-tenure
window closes. **Measure:** annual conversion rate and 6-month retention of
the offered cohort vs a hold-out group (A/B test, not just before/after).

### 2. AI-feature adoption and onboarding are associated with lower churn
Churn is {churn_by_ai[1]:.1f}% for AI-feature adopters vs {churn_by_ai[0]:.1f}% for non-adopters;
onboarding completers churn at {churn_by_onboarding[1]:.1f}% vs {churn_by_onboarding[0]:.1f}%.
**Action:** make AI-feature activation a step in onboarding, with a 14-day
nudge sequence for accounts that have not tried it. **Caution:** engaged
customers may self-select into adoption, so run a randomised encouragement
test before claiming the AI feature *causes* retention.
**Measure:** activation rate, churn of nudged vs control group.

### 3. Payment failure is an early-warning trigger
Customers with 1+ payment failures churn at {churn_by_payment[True]:.1f}% vs
{churn_by_payment[False]:.1f}% with none.
**Action:** same-day dunning workflow - retry logic, alternate payment
method prompt, and a human call for High/Critical accounts.
**Measure:** payment recovery rate and churn within 60 days of first failure.

### 4. Acquisition quality differs by channel
{worst_channel['acquisition_channel']} has the highest churn ({worst_channel['churn_rate_pct']:.1f}%)
while {best_channel['acquisition_channel']} is lowest ({best_channel['churn_rate_pct']:.1f}%).
**Action:** judge channels on 12-month retained revenue, not sign-ups or CAC
alone; shift budget only after checking segment/plan mix per channel.
**Measure:** retained MRR per rupee of acquisition spend by channel.

### 5. Work the revenue-risk queue, not just the probability queue
The largest expected revenue at risk sits in the **{top_segment}** segment.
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
"""
    out = ROOT / "outputs" / "business_recommendations.md"
    out.write_text(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
