"""Generate a clearly-labelled SYNTHETIC subscription-business dataset.

No real customers are represented. The data-generating process encodes
plausible business relationships (low engagement, payment failures and
support friction raise churn risk; annual contracts, onboarding, integrations
and AI-feature adoption lower it) so the analysis and modelling pipeline can
be demonstrated end to end.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RNG_SEED = 42
N_CUSTOMERS = 5_000


def generate(n: int = N_CUSTOMERS, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    segment = rng.choice(
        ["Consumer", "SMB", "Mid-Market", "Enterprise"],
        size=n, p=[0.34, 0.38, 0.20, 0.08],
    )
    plan = np.where(
        segment == "Enterprise",
        rng.choice(["Pro", "Business"], size=n, p=[0.25, 0.75]),
        np.where(
            segment == "Consumer",
            rng.choice(["Basic", "Pro"], size=n, p=[0.78, 0.22]),
            rng.choice(["Basic", "Pro", "Business"], size=n, p=[0.38, 0.45, 0.17]),
        ),
    )
    region = rng.choice(
        ["North", "South", "East", "West", "Central"],
        size=n, p=[0.27, 0.31, 0.14, 0.20, 0.08],
    )
    channel = rng.choice(
        ["Organic Search", "Paid Ads", "Referral", "Partner", "Social Media"],
        size=n, p=[0.30, 0.27, 0.16, 0.12, 0.15],
    )
    contract_type = rng.choice(["Monthly", "Annual"], size=n, p=[0.62, 0.38])

    tenure_months = np.clip(rng.gamma(shape=2.2, scale=9.0, size=n), 1, 60).round().astype(int)
    signup_date = pd.Timestamp("2026-12-01") - pd.to_timedelta(tenure_months * 30, unit="D")

    base_fee = np.select(
        [plan == "Basic", plan == "Pro", plan == "Business"], [499, 1499, 3999]
    )
    segment_multiplier = np.select(
        [segment == "Consumer", segment == "SMB", segment == "Mid-Market", segment == "Enterprise"],
        [1.0, 1.6, 3.2, 7.5],
    )
    seats = np.clip(
        np.round(segment_multiplier * rng.lognormal(mean=0.6, sigma=0.55, size=n)), 1, 250
    ).astype(int)
    discount_pct = np.clip(rng.normal(8, 7, size=n), 0, 40).round(1)
    monthly_fee_inr = np.round(
        base_fee * (1 + np.log1p(seats) / 3) * segment_multiplier ** 0.35
        * (1 - discount_pct / 100) * rng.lognormal(0, 0.08, size=n)
    ).astype(int)

    # Latent engagement drives several observed behaviours together.
    engagement = rng.normal(0, 1, size=n)
    onboarding_completed = rng.random(n) < 1 / (1 + np.exp(-(0.4 + 0.7 * engagement)))
    ai_feature_adopted = rng.random(n) < 1 / (
        1 + np.exp(-(-0.5 + 0.8 * engagement + 0.5 * (plan != "Basic")))
    )
    logins_last_30d = np.clip(np.round(14 + 8 * engagement + rng.normal(0, 5, n)), 0, 60).astype(int)
    active_days_last_30d = np.clip(np.round(12 + 6 * engagement + rng.normal(0, 4, n)), 0, 30).astype(int)
    features_used = np.clip(np.round(6 + 2.5 * engagement + 2 * ai_feature_adopted + rng.normal(0, 2, n)), 1, 18).astype(int)
    integrations_count = np.clip(np.round(1.5 + segment_multiplier / 2 + rng.normal(0, 1.5, n)), 0, 15).astype(int)
    usage_trend_pct = np.clip(8 * engagement + rng.normal(0, 18, n), -85, 120).round(1)
    days_since_last_login = np.clip(np.round(9 - 5 * engagement + rng.gamma(1.5, 4, n)), 0, 90).astype(int)

    support_tickets_90d = np.clip(rng.poisson(1.1, n) + (rng.random(n) < 0.12) * rng.poisson(3, n), 0, 14).astype(int)
    csat_score = np.clip(4.1 + 0.25 * engagement - 0.12 * support_tickets_90d + rng.normal(0, 0.55, n), 1, 5).round(1)
    payment_failures_6m = np.clip(rng.poisson(0.35, n) + (rng.random(n) < 0.06) * rng.poisson(2, n), 0, 8).astype(int)
    nps_score = np.clip(np.round(28 + 18 * engagement - 4 * support_tickets_90d + rng.normal(0, 22, n)), -100, 100).astype(int)

    # True (synthetic) churn mechanism: logistic in interpretable drivers.
    logit = (
        -1.45
        - 0.55 * engagement
        - 0.035 * tenure_months
        + 0.85 * (contract_type == "Monthly")
        - 0.55 * onboarding_completed
        - 0.45 * ai_feature_adopted
        + 0.16 * support_tickets_90d
        + 0.38 * payment_failures_6m
        - 0.35 * (csat_score - 3.5)
        + 0.022 * days_since_last_login
        - 0.012 * usage_trend_pct
        - 0.06 * integrations_count
        + 0.25 * (channel == "Paid Ads")
        - 0.20 * (channel == "Referral")
        + rng.normal(0, 0.55, n)
    )
    churn_probability_true = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < churn_probability_true).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(1, n + 1)],
        "signup_date": signup_date.strftime("%Y-%m-%d"),
        "segment": segment,
        "plan": plan,
        "region": region,
        "acquisition_channel": channel,
        "contract_type": contract_type,
        "tenure_months": tenure_months,
        "seats": seats,
        "monthly_fee_inr": monthly_fee_inr,
        "discount_pct": discount_pct,
        "onboarding_completed": onboarding_completed.astype(int),
        "ai_feature_adopted": ai_feature_adopted.astype(int),
        "logins_last_30d": logins_last_30d,
        "active_days_last_30d": active_days_last_30d,
        "features_used": features_used,
        "integrations_count": integrations_count,
        "usage_trend_pct": usage_trend_pct,
        "days_since_last_login": days_since_last_login,
        "support_tickets_90d": support_tickets_90d,
        "csat_score": csat_score,
        "payment_failures_6m": payment_failures_6m,
        "nps_score": nps_score,
        "churned": churned,
        "data_source": "SYNTHETIC - generated for portfolio demonstration",
    })
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate()
    out = DATA_DIR / "synthetic_subscriptions.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic customers to {out}")
    print(f"Observed churn rate: {df['churned'].mean():.1%}")
    print(f"Monthly recurring revenue (all accounts): INR {df['monthly_fee_inr'].sum():,}")


if __name__ == "__main__":
    main()
