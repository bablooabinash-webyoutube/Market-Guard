"""Full training, validation selection, single test evaluation, and drift checks.

Honest ML workflow:
1. Split oldest -> newest with purge gap = forecast horizon.
2. Fit all candidates on Train, pick the SIMPLEST winner on Validation.
3. Open the sealed Test set ONCE to record honest out-of-sample metrics.
4. Measure Train-vs-Test covariate drift (KS statistic D + standardized mean shift).
5. Refit ONLY the already-chosen winning model families on all labeled rows
   and save them under `models/` for fast dashboard inference.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import ks_2samp
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import CORE_ASSETS, PROJECT_ROOT, VIX_FILE, load_csv
from src.features import build_dataset

warnings.filterwarnings("ignore", category=UserWarning)

MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
ARTIFACTS_PATH = MODELS_DIR / "artifacts.joblib"

HAR_FEATURES = ["rv_1d", "rv_5d", "rv_21d"]
VOL_FEATURES = ["log_vol", "log_vol_5d_avg", "log_vol_20d_avg", "rv_1d", "rv_5d", "rsi_14"]


def _extra_context_features(ticker: str, is_index: bool) -> list[str]:
    """Past-only features shared by LightGBM and Logistic Regression."""
    cols = ["rv_1d", "rv_5d", "rv_21d", "rsi_14"]
    if not is_index:
        cols.append("vol_ratio")
    if ticker == "^NSEI":
        cols.append("vix_annual")
    return cols


def time_split_with_gap(
    df: pd.DataFrame,
    horizon: int,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> dict:
    """Split a date-sorted DataFrame into Train / Val / Test with purge gaps."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be sorted oldest -> newest")

    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    val_start = n_train + horizon
    val_end = val_start + n_val
    test_start = val_end + horizon
    if test_start >= n:
        raise ValueError(f"Not enough rows ({n}) for horizon={horizon} purge gaps")

    gap_tv = val_start - n_train
    gap_vt = test_start - val_end
    assert gap_tv == horizon and gap_vt == horizon

    return {
        "train": df.iloc[:n_train].copy(),
        "val": df.iloc[val_start:val_end].copy(),
        "test": df.iloc[test_start:].copy(),
        "horizon": horizon,
        "gap_train_val": gap_tv,
        "gap_val_test": gap_vt,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R² for continuous forecasts."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute Brier score, log loss, and ROC-AUC for imbalanced risk events."""
    p_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, p_clipped)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "brier": float(brier_score_loss(y_true, p_clipped)),
        "log_loss": float(log_loss(y_true, p_clipped, labels=[0.0, 1.0])),
        "roc_auc": auc,
    }


def make_lgbm_regressor() -> LGBMRegressor:
    """Shallow, regularized LightGBM defaults (no tuning on val or test)."""
    return LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )


def make_ridge() -> Pipeline:
    """Standardize INSIDE Pipeline so scaler never sees val/test statistics."""
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])


def make_logistic() -> Pipeline:
    """Regularized Logistic Regression (alpha=2.0 matches old C=0.5 in sklearn 1.10)."""
    return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(alpha=2.0, max_iter=1000))])


def pick_simplest_winner(candidates: list[dict], score_key: str) -> str:
    """Pick lowest score_key; ties or tiny noise (< 1e-6) keep simpler model."""
    best = candidates[0]
    for cand in candidates[1:]:
        if cand[score_key] < best[score_key] - 1e-6:
            best = cand
    return best["model"]


def compute_drift_stats(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Compare Train vs Test feature distributions using KS statistic D and mean shift.

    Why focus on KS statistic D (0 to 1) instead of p-value alone?
    With large sample sizes, tiny harmless differences yield p < 0.05.
    D directly measures the maximum gap between the two empirical CDFs.
    """
    stats = []
    for col in cols:
        tr = train_df[col].dropna().to_numpy()
        te = test_df[col].dropna().to_numpy()
        if len(tr) < 10 or len(te) < 10:
            continue
        ks = ks_2samp(tr, te)
        std_tr = float(np.std(tr))
        mean_shift = float((np.mean(te) - np.mean(tr)) / std_tr) if std_tr > 0 else 0.0
        d = float(ks.statistic)
        level = "Low" if d < 0.15 else ("Moderate" if d < 0.30 else "High")
        stats.append(
            {
                "feature": col,
                "train_mean": round(float(np.mean(tr)), 4),
                "test_mean": round(float(np.mean(te)), 4),
                "mean_shift_sd": round(mean_shift, 3),
                "ks_stat": round(d, 3),
                "ks_pvalue": float(f"{ks.pvalue:.2e}"),
                "drift_level": level,
            }
        )
    return stats


def _round_metrics(m: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 4) if np.isfinite(v) else None for k, v in m.items()}


def _split_meta(split: dict) -> dict:
    return {
        "train_range": f"{split['train'].index[0]:%Y-%m-%d} to {split['train'].index[-1]:%Y-%m-%d}",
        "train_n": len(split["train"]),
        "gap_train_val": split["gap_train_val"],
        "val_range": f"{split['val'].index[0]:%Y-%m-%d} to {split['val'].index[-1]:%Y-%m-%d}",
        "val_n": len(split["val"]),
        "gap_val_test": split["gap_val_test"],
        "test_range": f"{split['test'].index[0]:%Y-%m-%d} to {split['test'].index[-1]:%Y-%m-%d}",
        "test_n": len(split["test"]),
    }


def _train_eval_vol_task(
    ds: pd.DataFrame,
    target_col: str,
    baseline_col: str,
    context_cols: list[str],
    horizon: int,
) -> tuple[dict, dict]:
    """Select winner on Validation, evaluate ONCE on Test, then refit winner on full data."""
    needed = list(dict.fromkeys(HAR_FEATURES + context_cols + [target_col]))
    clean = ds.dropna(subset=needed)
    split = time_split_with_gap(clean, horizon=horizon)

    y_tr = split["train"][target_col].to_numpy()
    y_val = split["val"][target_col].to_numpy()
    y_te = split["test"][target_col].to_numpy()

    har = LinearRegression().fit(split["train"][HAR_FEATURES], y_tr)
    lgb = make_lgbm_regressor().fit(split["train"][context_cols], y_tr)

    val_cands = [
        {"model": "last_value", **regression_metrics(y_val, split["val"][baseline_col].to_numpy())},
        {"model": "har", **regression_metrics(y_val, np.clip(har.predict(split["val"][HAR_FEATURES]), 1e-4, None))},
        {"model": "lightgbm", **regression_metrics(y_val, np.clip(lgb.predict(split["val"][context_cols]), 1e-4, None))},
    ]
    winner = pick_simplest_winner(val_cands, "rmse")

    # Single untouched Test evaluation (models trained on Train only — zero leakage).
    test_preds = {
        "last_value": split["test"][baseline_col].to_numpy(),
        "har": np.clip(har.predict(split["test"][HAR_FEATURES]), 1e-4, None),
        "lightgbm": np.clip(lgb.predict(split["test"][context_cols]), 1e-4, None),
    }
    test_rows = [
        {"model": name, **_round_metrics(regression_metrics(y_te, preds))}
        for name, preds in test_preds.items()
    ]

    # Refit winning model family on all labeled rows for live dashboard forecasting.
    y_full = clean[target_col].to_numpy()
    if winner == "last_value":
        artifact = {"model_name": winner, "features": [baseline_col], "estimator": None}
    elif winner == "har":
        full_har = LinearRegression().fit(clean[HAR_FEATURES], y_full)
        artifact = {"model_name": winner, "features": HAR_FEATURES, "estimator": full_har}
    else:
        full_lgb = make_lgbm_regressor().fit(clean[context_cols], y_full)
        artifact = {"model_name": winner, "features": context_cols, "estimator": full_lgb}

    # Always store interpretable HAR weights for the Factors & Impact panel.
    har_full = LinearRegression().fit(clean[HAR_FEATURES], y_full)
    report = {
        "winner": winner,
        "split": _split_meta(split),
        "val": [{"model": c["model"], **_round_metrics({k: c[k] for k in ["rmse", "mae", "r2"]})} for c in val_cands],
        "test": test_rows,
        "har_factors": {
            "intercept": round(float(har_full.intercept_), 4),
            "coefs": {f: round(float(w), 4) for f, w in zip(HAR_FEATURES, har_full.coef_)},
        },
    }
    return report, artifact


def _train_eval_volume_task(ds: pd.DataFrame) -> tuple[dict, dict]:
    """Select winner on Validation, evaluate ONCE on Test, then refit on full data."""
    needed = list(dict.fromkeys(VOL_FEATURES + ["target_log_vol_1d"]))
    clean = ds.dropna(subset=needed)
    split = time_split_with_gap(clean, horizon=1)

    y_tr = split["train"]["target_log_vol_1d"].to_numpy()
    y_val = split["val"]["target_log_vol_1d"].to_numpy()
    y_te = split["test"]["target_log_vol_1d"].to_numpy()

    ridge = make_ridge().fit(split["train"][VOL_FEATURES], y_tr)
    lgb = make_lgbm_regressor().fit(split["train"][VOL_FEATURES], y_tr)

    val_cands = [
        {"model": "naive_last_day", **regression_metrics(y_val, split["val"]["log_vol"].to_numpy())},
        {"model": "avg_20d", **regression_metrics(y_val, split["val"]["log_vol_20d_avg"].to_numpy())},
        {"model": "ridge", **regression_metrics(y_val, ridge.predict(split["val"][VOL_FEATURES]))},
        {"model": "lightgbm", **regression_metrics(y_val, lgb.predict(split["val"][VOL_FEATURES]))},
    ]
    winner = pick_simplest_winner(val_cands, "rmse")

    test_preds = {
        "naive_last_day": split["test"]["log_vol"].to_numpy(),
        "avg_20d": split["test"]["log_vol_20d_avg"].to_numpy(),
        "ridge": ridge.predict(split["test"][VOL_FEATURES]),
        "lightgbm": lgb.predict(split["test"][VOL_FEATURES]),
    }
    test_rows = [
        {"model": name, **_round_metrics(regression_metrics(y_te, preds))}
        for name, preds in test_preds.items()
    ]

    y_full = clean["target_log_vol_1d"].to_numpy()
    if winner == "naive_last_day":
        artifact = {"model_name": winner, "features": ["log_vol"], "estimator": None}
    elif winner == "avg_20d":
        artifact = {"model_name": winner, "features": ["log_vol_20d_avg"], "estimator": None}
    elif winner == "ridge":
        artifact = {"model_name": winner, "features": VOL_FEATURES, "estimator": make_ridge().fit(clean[VOL_FEATURES], y_full)}
    else:
        artifact = {"model_name": winner, "features": VOL_FEATURES, "estimator": make_lgbm_regressor().fit(clean[VOL_FEATURES], y_full)}

    report = {
        "winner": winner,
        "split": _split_meta(split),
        "val": [{"model": c["model"], **_round_metrics({k: c[k] for k in ["rmse", "mae", "r2"]})} for c in val_cands],
        "test": test_rows,
    }
    return report, artifact


def _train_eval_risk_task(ds: pd.DataFrame, context_cols: list[str]) -> tuple[dict, dict]:
    """Compare base rate vs Logistic on Validation, evaluate ONCE on Test, refit."""
    risk_cols = context_cols + ["rv_5d_p80_252d"]
    needed = list(dict.fromkeys(risk_cols + ["target_high_vol_5d"]))
    clean = ds.dropna(subset=needed)
    split = time_split_with_gap(clean, horizon=5)

    y_tr = split["train"]["target_high_vol_5d"].to_numpy()
    y_val = split["val"]["target_high_vol_5d"].to_numpy()
    y_te = split["test"]["target_high_vol_5d"].to_numpy()

    base_rate_tr = float(y_tr.mean())
    clf = make_logistic().fit(split["train"][risk_cols], y_tr)

    val_cands = [
        {"model": "base_rate", **classification_metrics(y_val, np.full(len(y_val), base_rate_tr))},
        {"model": "logistic", **classification_metrics(y_val, clf.predict_proba(split["val"][risk_cols])[:, 1])},
    ]
    winner = pick_simplest_winner(val_cands, "brier")

    test_rows = [
        {"model": "base_rate", **_round_metrics(classification_metrics(y_te, np.full(len(y_te), base_rate_tr)))},
        {"model": "logistic", **_round_metrics(classification_metrics(y_te, clf.predict_proba(split["test"][risk_cols])[:, 1]))},
    ]

    full_base_rate = float(clean["target_high_vol_5d"].mean())
    full_clf = make_logistic().fit(clean[risk_cols], clean["target_high_vol_5d"].to_numpy())
    # Standardized Logistic coefficients show statistical association (NOT cause!)
    log_coefs = {
        col: round(float(w), 4)
        for col, w in zip(risk_cols, full_clf.named_steps["model"].coef_[0])
    }
    artifact = {
        "model_name": winner,
        "features": risk_cols,
        "base_rate": full_base_rate,
        "estimator": full_clf if winner == "logistic" else None,
        "secondary_logistic": full_clf,
    }
    report = {
        "winner": winner,
        "split": _split_meta(split),
        "train_base_rate": round(base_rate_tr, 4),
        "full_base_rate": round(full_base_rate, 4),
        "test_positive_rate": round(float(y_te.mean()), 4),
        "val": [{"model": c["model"], **_round_metrics({k: c[k] for k in ["brier", "log_loss", "roc_auc"]})} for c in val_cands],
        "test": test_rows,
        "logistic_std_coefs": log_coefs,
    }
    return report, artifact


def train_and_save_all() -> dict:
    """Run the full honest pipeline for all Core 5 assets and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vix_df = load_csv(VIX_FILE)

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "assets": {},
    }
    artifacts = {}

    for ticker, meta in CORE_ASSETS.items():
        raw = load_csv(meta["file"])
        ds = build_dataset(
            raw,
            is_index=meta["is_index"],
            vix_df=vix_df if ticker == "^NSEI" else None,
        )
        ctx = _extra_context_features(ticker, meta["is_index"])

        # Drift computed on the h=5 cleaned dataset (Train vs Test).
        d5 = ds.dropna(subset=list(dict.fromkeys(HAR_FEATURES + ctx + ["target_rv_5d"])))
        s5 = time_split_with_gap(d5, horizon=5)
        drift = compute_drift_stats(s5["train"], s5["test"], ctx)

        rep_5, art_5 = _train_eval_vol_task(ds, "target_rv_5d", "rv_5d", ctx, horizon=5)
        rep_21, art_21 = _train_eval_vol_task(ds, "target_rv_21d", "rv_21d", ctx, horizon=21)
        rep_risk, art_risk = _train_eval_risk_task(ds, ctx)

        asset_tasks = {"rv_5d": rep_5, "rv_21d": rep_21, "risk_5d": rep_risk}
        asset_arts = {"rv_5d": art_5, "rv_21d": art_21, "risk_5d": art_risk}

        if not meta["is_index"]:
            rep_vol, art_vol = _train_eval_volume_task(ds)
            asset_tasks["vol_1d"] = rep_vol
            asset_arts["vol_1d"] = art_vol

        metrics["assets"][ticker] = {
            "label": meta["label"],
            "is_index": meta["is_index"],
            "file": meta["file"],
            "data_last_date": raw.index[-1].strftime("%Y-%m-%d"),
            "data_rows": len(raw),
            "tasks": asset_tasks,
            "drift_train_vs_test": drift,
        }
        artifacts[ticker] = asset_arts

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(artifacts, ARTIFACTS_PATH)
    return metrics


if __name__ == "__main__":
    results = train_and_save_all()
    print(f"Saved {METRICS_PATH.name} and {ARTIFACTS_PATH.name} ({ARTIFACTS_PATH.stat().st_size / 1024:.1f} KB)")

    print("\n=== FINAL TEST-SET REPORT CARD (OPENED ONCE) ===")
    for ticker, info in results["assets"].items():
        print(f"\n[{ticker} — {info['label']}]")
        for task_name, t in info["tasks"].items():
            w = t["winner"]
            if task_name == "risk_5d":
                base = next(r for r in t["test"] if r["model"] == "base_rate")
                logi = next(r for r in t["test"] if r["model"] == "logistic")
                print(
                    f"  {task_name:7s} winner={w:10s} | "
                    f"base_rate Brier={base['brier']} AUC={base['roc_auc']} | "
                    f"logistic Brier={logi['brier']} AUC={logi['roc_auc']} "
                    f"(test pos rate={t['test_positive_rate']:.2%})"
                )
            else:
                win_row = next(r for r in t["test"] if r["model"] == w)
                base_name = "avg_20d" if task_name == "vol_1d" else "last_value"
                base_row = next(r for r in t["test"] if r["model"] == base_name)
                print(
                    f"  {task_name:7s} winner={w:10s} | "
                    f"winner RMSE={win_row['rmse']} MAE={win_row['mae']} R2={win_row['r2']} | "
                    f"{base_name} RMSE={base_row['rmse']} R2={base_row['r2']}"
                )

    print("\n=== DATA DRIFT SUMMARY (TRAIN vs TEST, KS STATISTIC D) ===")
    for ticker, info in results["assets"].items():
        flags = [f"{d['feature']}:{d['ks_stat']}({d['drift_level']})" for d in info["drift_train_vs_test"]]
        print(f"  {ticker:11s}: " + " | ".join(flags))
