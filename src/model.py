"""Churn prediction + revenue-at-risk segmentation (synthetic data).

Two models are compared on a stratified hold-out test set:
  1. Logistic Regression  (interpretable baseline)
  2. Random Forest        (non-linear challenger)
The better model by ROC-AUC scores every currently-active customer.
Expected annual revenue at risk = P(churn) x monthly fee x 12.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "synthetic_subscriptions.csv"
CHART_DIR = ROOT / "outputs" / "charts"
TABLE_DIR = ROOT / "outputs" / "tables"

NUMERIC = [
    "tenure_months", "seats", "monthly_fee_inr", "discount_pct",
    "onboarding_completed", "ai_feature_adopted", "logins_last_30d",
    "active_days_last_30d", "features_used", "integrations_count",
    "usage_trend_pct", "days_since_last_login", "support_tickets_90d",
    "csat_score", "payment_failures_6m", "nps_score",
]
CATEGORICAL = ["segment", "plan", "region", "acquisition_channel", "contract_type"]


def build_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def evaluate(name: str, pipe: Pipeline, X_test, y_test) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    print(metrics)
    return metrics


def main() -> dict:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    X, y = df[NUMERIC + CATEGORICAL], df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": build_pipeline(
            # No class_weight: predicted probabilities feed the revenue-at-risk
            # calculation, so they must stay calibrated to the real churn rate.
            LogisticRegression(max_iter=1000)
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            )
        ),
    }
    results, fitted = [], {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    best = max(results, key=lambda r: r["roc_auc"])
    best_pipe = fitted[best["model"]]
    print(f"\nSelected model: {best['model']} (ROC-AUC {best['roc_auc']})")

    # --- Evaluation charts ----------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC curves on hold-out test set (synthetic data)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "roc_curves.png", dpi=130); plt.close(fig)

    test_pred = (best_pipe.predict_proba(X_test)[:, 1] >= 0.5).astype(int)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, test_pred), display_labels=["Retained", "Churned"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {best['model']} (test set)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "confusion_matrix.png", dpi=130); plt.close(fig)

    # --- Feature importance / coefficients -------------------------------
    feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
    model = best_pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=feature_names)
        label = "Importance"
    else:
        importance = pd.Series(np.abs(model.coef_[0]), index=feature_names)
        label = "|Coefficient|"
    top = importance.sort_values(ascending=False).head(15)
    top.rename(label).to_csv(TABLE_DIR / "model_top_features.csv")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.index[::-1], top.values[::-1], color="#0E7C7B")
    ax.set_xlabel(label)
    ax.set_title(f"Top churn drivers - {best['model']} (synthetic data)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "feature_importance.png", dpi=130); plt.close(fig)

    # --- Score active customers: revenue at risk --------------------------
    active = df[df["churned"] == 0].copy()
    active["churn_probability"] = best_pipe.predict_proba(active[NUMERIC + CATEGORICAL])[:, 1].round(4)
    active["risk_band"] = pd.cut(
        active["churn_probability"], [0, 0.30, 0.60, 0.80, 1.0],
        labels=["Low", "Medium", "High", "Critical"], include_lowest=True,
    )
    active["annual_revenue_inr"] = active["monthly_fee_inr"] * 12
    active["expected_revenue_at_risk_inr"] = (
        active["churn_probability"] * active["annual_revenue_inr"]
    ).round(0)

    risk_summary = (
        active.groupby("risk_band", observed=True)
        .agg(
            customers=("customer_id", "count"),
            annual_revenue_inr=("annual_revenue_inr", "sum"),
            expected_revenue_at_risk_inr=("expected_revenue_at_risk_inr", "sum"),
            avg_churn_probability=("churn_probability", "mean"),
        )
        .round(2)
    )
    risk_summary.to_csv(TABLE_DIR / "revenue_at_risk_by_band.csv")
    print("\nRevenue at risk by band:")
    print(risk_summary.to_string())

    segment_risk = (
        active.groupby("segment")
        .agg(
            active_customers=("customer_id", "count"),
            annual_revenue_inr=("annual_revenue_inr", "sum"),
            expected_revenue_at_risk_inr=("expected_revenue_at_risk_inr", "sum"),
        )
        .assign(risk_share_pct=lambda d: (100 * d["expected_revenue_at_risk_inr"] / d["annual_revenue_inr"]).round(1))
        .sort_values("expected_revenue_at_risk_inr", ascending=False)
    )
    segment_risk.to_csv(TABLE_DIR / "revenue_at_risk_by_segment.csv")

    priority = active.sort_values("expected_revenue_at_risk_inr", ascending=False).head(50)
    priority[[
        "customer_id", "segment", "plan", "contract_type", "tenure_months",
        "monthly_fee_inr", "churn_probability", "risk_band",
        "expected_revenue_at_risk_inr", "logins_last_30d",
        "support_tickets_90d", "payment_failures_6m", "days_since_last_login",
    ]].to_csv(TABLE_DIR / "top_50_priority_accounts.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colours = ["#2E933C", "#F2C14E", "#E4572E", "#9B1B30"]
    ax.bar(risk_summary.index.astype(str),
           risk_summary["expected_revenue_at_risk_inr"] / 1e7, color=colours)
    ax.set_ylabel("Expected annual revenue at risk (INR crore)")
    ax.set_title("Revenue at risk by churn-risk band (synthetic data)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "revenue_at_risk_by_band.png", dpi=130); plt.close(fig)

    metrics = {
        "data": "SYNTHETIC - generated for portfolio demonstration",
        "customers": int(len(df)),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models_compared": results,
        "selected_model": best["model"],
        "selected_model_test_metrics": best,
        "active_customers_scored": int(len(active)),
        "active_annual_revenue_inr": int(active["annual_revenue_inr"].sum()),
        "expected_annual_revenue_at_risk_inr": int(active["expected_revenue_at_risk_inr"].sum()),
        "high_or_critical_customers": int(active["risk_band"].isin(["High", "Critical"]).sum()),
    }
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n" + json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
