"""Pure-Python reporting helpers computed strictly from models/metrics.json.

Why a separate module?
So Page 2 of the Streamlit app, tests, and README checks read the exact same
computed numbers — zero hand-typed metrics that could drift out of sync!
"""

import pandas as pd

BASELINE_BY_TASK = {
    "rv_5d": "last_value",
    "rv_21d": "last_value",
    "vol_1d": "avg_20d",      # Use the stronger volume baseline (never inflate % gain).
    "risk_5d": "base_rate",
}

METRIC_GUIDE = [
    ("MAE", "Average size of each miss (ignoring + or −). Lower is better."),
    ("RMSE", "Miss size that penalises big misses extra hard. Lower is better."),
    ("R²", "Compares errors to always guessing the test-period average (0 = tie, negative = worse). NOT an accuracy percentage."),
    ("Brier score", "Average squared gap between predicted probability and the real 0/1 event. Lower is better."),
    ("ROC-AUC", "How often a spike day ranks above a calm day (0.50 = coin flip, 1.00 = perfect ranking). NOT an accuracy percentage."),
    ("% Improvement", "How much lower the winner's primary error (RMSE or Brier) is than the baseline (+ better, 0% baseline kept, − worse)."),
]


def pct_improvement_lower_is_better(baseline_score: float, model_score: float) -> float:
    """Return % error reduction relative to baseline (positive = better)."""
    if baseline_score <= 0:
        return 0.0
    return ((baseline_score - model_score) / baseline_score) * 100.0


def build_all_test_tables(metrics: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (regression_df, risk_df) for ALL Core 5 assets from metrics.json."""
    reg_rows = []
    risk_rows = []

    for ticker, info in metrics["assets"].items():
        label = info["label"]
        for task_name, task_info in info["tasks"].items():
            winner = task_info["winner"]
            base_name = BASELINE_BY_TASK[task_name]
            test_map = {row["model"]: row for row in task_info["test"]}
            w_row = test_map[winner]
            b_row = test_map[base_name]

            if task_name == "risk_5d":
                gain = pct_improvement_lower_is_better(b_row["brier"], w_row["brier"])
                risk_rows.append(
                    {
                        "Asset": f"{label} ({ticker})",
                        "Winner (Val)": winner,
                        "Test Brier": w_row["brier"],
                        "Baseline (base_rate)": b_row["brier"],
                        "% Improvement (Brier)": round(gain, 1),
                        "Test ROC-AUC": w_row["roc_auc"],
                        "Test Pos Rate": f"{task_info['test_positive_rate']*100:.1f}%",
                    }
                )
            else:
                gain = pct_improvement_lower_is_better(b_row["rmse"], w_row["rmse"])
                reg_rows.append(
                    {
                        "Asset": f"{label} ({ticker})",
                        "Task": task_name,
                        "Winner (Val)": winner,
                        "Test MAE": w_row["mae"],
                        "Test RMSE": w_row["rmse"],
                        "Test R²": w_row["r2"],
                        "Baseline": base_name,
                        "Baseline RMSE": b_row["rmse"],
                        "% Improvement (RMSE)": round(gain, 1),
                    }
                )

    return pd.DataFrame(reg_rows), pd.DataFrame(risk_rows)


def build_findings_summary(metrics: dict) -> dict:
    """Compute strong, weak, and failed findings dynamically from metrics.json."""
    reg_df, risk_df = build_all_test_tables(metrics)

    # Strong: beat baseline RMSE AND positive Test R² >= 0.10
    strong_df = reg_df[(reg_df["% Improvement (RMSE)"] > 0) & (reg_df["Test R²"] >= 0.10)]
    # Weak: beat baseline RMSE, yet low/negative Test R² (< 0.10)
    weak_df = reg_df[(reg_df["% Improvement (RMSE)"] > 0) & (reg_df["Test R²"] < 0.10)]
    neg_r2_df = reg_df[reg_df["Test R²"] < 0]
    # Failed / no-edge regression (if any future model ever loses to baseline)
    failed_reg_df = reg_df[reg_df["% Improvement (RMSE)"] <= 0]
    # Failed daily risk signal: base_rate kept on Validation Brier score
    base_rate_risk_count = int((risk_df["Winner (Val)"] == "base_rate").sum())

    # High-drift features (KS statistic D >= 0.30)
    high_drift = []
    for ticker, info in metrics["assets"].items():
        for d in info["drift_train_vs_test"]:
            if d["ks_stat"] >= 0.30:
                high_drift.append(f"{ticker} `{d['feature']}` (D={d['ks_stat']})")

    best_vol_gain = reg_df[reg_df["Task"].isin(["rv_5d", "rv_21d"])]["% Improvement (RMSE)"]
    best_volume_r2 = reg_df[reg_df["Task"] == "vol_1d"]["Test R²"]

    strong_items = [
        f"**{len(reg_df[reg_df['% Improvement (RMSE)'] > 0])} of {len(reg_df)}** volatility/volume tasks beat their baseline RMSE on the untouched test set.",
        f"**{len(strong_df)} of {len(reg_df)}** tasks combined lower error with **Test R² ≥ 0.10** (for example: volume forecasts achieved Test R² from **{best_volume_r2.min():.2f}** to **{best_volume_r2.max():.2f}**, and volatility forecasts cut RMSE by **{best_vol_gain.min():.1f}% to {best_vol_gain.max():.1f}%** vs. `last_value`).",
    ]
    if not strong_df.empty:
        top_row = strong_df.sort_values("Test R²", ascending=False).iloc[0]
        strong_items.append(
            f"Highest Test R² was **{top_row['Asset']} `{top_row['Task']}`** (`{top_row['Winner (Val)']}`, Test R² = **{top_row['Test R²']:.4f}**)."
        )

    weak_items = []
    if not weak_df.empty:
        weak_items.append(
            f"**{len(weak_df)} of {len(reg_df)}** tasks beat the baseline yet still had low Test R² (< 0.10), including **{len(neg_r2_df)}** with **negative Test R²**."
        )
        neg_labels = [
            f"{r['Asset'].split('(')[-1].rstrip(')')} `{r['Task']}` (R²={r['Test R²']:.3f})"
            for _, r in neg_r2_df.iterrows()
        ]
        if neg_labels:
            weak_items.append("Negative Test R² occurred on: " + ", ".join(neg_labels) + " — showing regime shifts hurt even when beating `last_value`.")
    if high_drift:
        weak_items.append("High Train-vs-Test drift (KS D ≥ 0.30) appeared in: " + ", ".join(high_drift) + ".")

    failed_items = []
    if base_rate_risk_count > 0:
        failed_items.append(
            f"**5-day high-volatility risk signal failed to beat the baseline on {base_rate_risk_count} of {len(risk_df)} assets** — `base_rate` won on Validation Brier score, so Page 1 shows *No reliable daily risk signal*."
        )
    if not failed_reg_df.empty:
        failed_items.append(
            f"**{len(failed_reg_df)}** regression task(s) did not beat their baseline RMSE on the test set."
        )

    return {
        "strong": strong_items,
        "weak": weak_items,
        "failed": failed_items,
    }
