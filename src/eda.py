"""Exploratory data analysis: summary tables + charts (synthetic data)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "synthetic_subscriptions.csv"
CHART_DIR = ROOT / "outputs" / "charts"
TABLE_DIR = ROOT / "outputs" / "tables"

plt.rcParams.update({"figure.dpi": 130, "axes.titlesize": 12, "axes.labelsize": 10})
TEAL, CORAL, GREY = "#0E7C7B", "#E4572E", "#8A8D93"


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(CHART_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart: outputs/charts/{name}")


def main() -> pd.DataFrame:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)

    # --- Summary tables -------------------------------------------------
    numeric = df.select_dtypes(include="number").drop(columns=["churned"])
    summary = numeric.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
    summary.to_csv(TABLE_DIR / "eda_numeric_summary.csv")

    profile = (
        df.groupby("churned")[numeric.columns]
        .mean()
        .T.rename(columns={0: "retained_mean", 1: "churned_mean"})
        .round(2)
    )
    profile["difference_pct"] = (
        (profile["churned_mean"] - profile["retained_mean"]) / profile["retained_mean"] * 100
    ).round(1)
    profile.to_csv(TABLE_DIR / "eda_churned_vs_retained.csv")

    correlations = (
        df[numeric.columns.tolist() + ["churned"]]
        .corr(numeric_only=True)["churned"]
        .drop("churned")
        .sort_values(key=abs, ascending=False)
        .round(3)
        .rename("correlation_with_churn")
    )
    correlations.to_csv(TABLE_DIR / "eda_correlations_with_churn.csv")
    print("Top correlations with churn:")
    print(correlations.head(8).to_string())

    # --- Charts ----------------------------------------------------------
    def churn_bar(column: str, title: str, filename: str, order=None) -> None:
        rates = df.groupby(column)["churned"].mean().mul(100)
        if order:
            rates = rates.reindex(order)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.bar(rates.index.astype(str), rates.values, color=TEAL)
        for x, y in enumerate(rates.values):
            ax.text(x, y + 0.6, f"{y:.1f}%", ha="center", fontsize=9)
        ax.set_ylabel("Churn rate (%)")
        ax.set_title(title)
        ax.set_ylim(0, rates.max() * 1.18)
        save(fig, filename)

    churn_bar("plan", "Churn rate by plan (synthetic data)", "churn_by_plan.png",
              order=["Basic", "Pro", "Business"])
    churn_bar("contract_type", "Churn rate by contract type (synthetic data)",
              "churn_by_contract.png", order=["Monthly", "Annual"])

    df["tenure_band"] = pd.cut(
        df["tenure_months"], [0, 3, 6, 12, 24, 100],
        labels=["0-3m", "4-6m", "7-12m", "13-24m", "25m+"],
    )
    churn_bar("tenure_band", "Churn rate by tenure band (synthetic data)",
              "churn_by_tenure.png", order=["0-3m", "4-6m", "7-12m", "13-24m", "25m+"])

    df["ai_label"] = df["ai_feature_adopted"].map({0: "AI feature not adopted", 1: "AI feature adopted"})
    churn_bar("ai_label", "Churn rate by AI-feature adoption (synthetic data)",
              "churn_by_ai_adoption.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, subset, colour in [
        ("Retained", df[df.churned == 0], TEAL),
        ("Churned", df[df.churned == 1], CORAL),
    ]:
        ax.hist(subset["logins_last_30d"], bins=25, alpha=0.65, label=label, color=colour)
    ax.set_xlabel("Logins in last 30 days")
    ax.set_ylabel("Customers")
    ax.set_title("Engagement: retained vs churned customers (synthetic data)")
    ax.legend()
    save(fig, "engagement_distribution.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    support = df.groupby("support_tickets_90d")["churned"].agg(["mean", "count"])
    support = support[support["count"] >= 30]
    ax.plot(support.index, support["mean"] * 100, marker="o", color=CORAL)
    ax.set_xlabel("Support tickets in last 90 days")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("More support friction, higher churn (synthetic data)")
    ax.grid(alpha=0.3)
    save(fig, "churn_by_support_tickets.png")

    print(f"\nOverall churn rate: {df['churned'].mean():.1%}  |  customers: {len(df):,}")
    return df


if __name__ == "__main__":
    main()
