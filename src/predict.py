"""Forecasting, 1-SD range math, empirical coverage, risk signals, and factors.

Supports Lane 1 (Core 5 verified assets) using saved artifacts and Lane 2
(`predict_live_ticker`) for on-demand Yahoo Finance symbols.
"""

import json
import math
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from src.data import CORE_ASSETS, VIX_FILE, fetch_ticker_history, load_csv
from src.features import TRADING_DAYS_PER_YEAR, build_dataset, build_features

from src.train import ARTIFACTS_PATH, HAR_FEATURES, METRICS_PATH

# Green/Amber/Red thresholds apply ONLY when a model beats base_rate on validation.
RISK_AMBER_THRESHOLD = 0.25
RISK_RED_THRESHOLD = 0.45
NO_RELIABLE_RISK_SIGNAL = "No reliable daily risk signal"

# Minimum rows needed for reliable live estimates.
MIN_LIVE_DAYS = 60
MIN_LIVE_1Y_DAYS = 275  # ~252 trading days + initial 21-day vol warm-up

# Under a Normal distribution, P(|Z| <= 1) ~= 68.27%.
NORMAL_1SD_BENCHMARK = 0.6827


def expected_1sd_range(price: float, annual_vol: float, days: int) -> dict[str, float]:
    """Compute symmetric 1-standard-deviation expected move range.

    Formula: move = price * annual_vol * sqrt(days / 252)
    Why sqrt(days / 252)?
    Under independent daily returns, variance grows linearly with time h,
    so standard deviation (volatility) grows with sqrt(h).
    Never predicts UP vs DOWN — only the symmetric swing size!
    """
    if price <= 0:
        raise ValueError(f"price must be positive, got {price}")
    if annual_vol < 0:
        raise ValueError(f"annual_vol cannot be negative, got {annual_vol}")
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")

    move_pct = annual_vol * math.sqrt(days / TRADING_DAYS_PER_YEAR)
    move_abs = price * move_pct
    return {
        "days": days,
        "move_pct": float(move_pct),
        "move_abs": float(move_abs),
        "low": float(price - move_abs),
        "high": float(price + move_abs),
    }


def empirical_1sd_coverage(
    df: pd.DataFrame,
    vol_col: str,
    days: int,
) -> dict[str, float | int | str]:
    """Past coverage of a RECENT-VOLATILITY 1-SD range (NOT forecast-range accuracy).

    Uses past-known trailing `vol_col` (e.g. rv_5d or rv_21d) at day t to build
    a band around Close_t, then checks whether Close_{t+days} stayed inside.
    """
    price = df["close"]
    annual_vol = df[vol_col]
    future_price = price.shift(-days)
    move_abs = price * annual_vol * math.sqrt(days / TRADING_DAYS_PER_YEAR)

    valid = price.notna() & annual_vol.notna() & future_price.notna()
    inside = (future_price[valid] >= (price[valid] - move_abs[valid])) & (
        future_price[valid] <= (price[valid] + move_abs[valid])
    )
    n_obs = int(valid.sum())
    cov = float(inside.mean()) if n_obs > 0 else float("nan")
    return {
        "days": days,
        "basis": f"recent_volatility ({vol_col})",
        "n_obs": n_obs,
        "coverage": cov,
        "outside_rate": float(1.0 - cov) if n_obs > 0 else float("nan"),
        "normal_benchmark": NORMAL_1SD_BENCHMARK,
    }


def risk_traffic_light(prob: float) -> str:
    """Map a 5-day high-volatility probability to Green / Amber / Red."""
    if prob >= RISK_RED_THRESHOLD:
        return "Red"
    if prob >= RISK_AMBER_THRESHOLD:
        return "Amber"
    return "Green"


def _predict_single(task_art: dict, latest_row: pd.DataFrame) -> float:
    """Run one saved artifact (baseline, linear, or LightGBM) on the latest row."""
    feats = task_art["features"]
    est = task_art["estimator"]
    if est is None:
        return float(latest_row[feats[0]].iloc[0])
    return float(est.predict(latest_row[feats])[0])


def _get_latest_valid_row(feat_df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    """Return the newest row where all required input features are non-NaN."""
    valid = feat_df.dropna(subset=required_cols)
    if valid.empty:
        raise ValueError(f"No valid row with non-NaN values for {required_cols}")
    return valid.iloc[[-1]]


def load_saved_bundle() -> tuple[dict, dict]:
    """Load metrics.json and trained artifacts.joblib produced by src.train."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    artifacts = joblib.load(ARTIFACTS_PATH)
    return metrics, artifacts


def _build_factor_rows(
    ticker: str,
    latest: pd.Series,
    task_metrics: dict,
    is_index: bool,
) -> list[dict]:
    """Summarize measured factors & statistical weights (NEVER claimed as cause)."""
    rows = [
        {"factor": "1-day realised vol (RV 1d)", "value": f"{latest['rv_1d']*100:.2f}%", "role": "Short-term shock"},
        {"factor": "5-day realised vol (RV 5d)", "value": f"{latest['rv_5d']*100:.2f}%", "role": "Weekly swing level"},
        {"factor": "21-day realised vol (RV 21d)", "value": f"{latest['rv_21d']*100:.2f}%", "role": "Monthly anchor"},
        {"factor": "RSI-14 (neutral stretch)", "value": f"{latest['rsi_14']:.1f}", "role": "Recent momentum context (not buy/sell)"},
    ]
    if not is_index and pd.notna(latest.get("vol_ratio")):
        rows.append(
            {
                "factor": "Relative volume (vs 20d avg)",
                "value": f"{latest['vol_ratio']:.2f}x",
                "role": "Trading activity vs recent average",
            }
        )
    if ticker == "^NSEI" and pd.notna(latest.get("vix_annual")):
        gap_pp = (latest["vix_annual"] - latest["rv_21d"]) * 100
        rows.append(
            {
                "factor": "India VIX (implied vol)",
                "value": f"{latest['vix_annual']*100:.2f}% ({gap_pp:+.2f} pp vs RV21)",
                "role": "Options-market expected 30d swing",
            }
        )
    if pd.notna(latest.get("rv_5d_p80_252d")):
        rows.append(
            {
                "factor": "High-vol threshold (80th pct, 252d)",
                "value": f"{latest['rv_5d_p80_252d']*100:.2f}%",
                "role": "Cutoff for 'unusually wild' 5 days",
            }
        )
    # Include learned linear HAR weights (statistical association only).
    har_coefs = task_metrics["rv_5d"]["har_factors"]["coefs"]
    rows.append(
        {
            "factor": "HAR-5d statistical weights",
            "value": f"1d={har_coefs['rv_1d']:.2f}, 5d={har_coefs['rv_5d']:.2f}, 21d={har_coefs['rv_21d']:.2f}",
            "role": "Statistical association (not cause)",
        }
    )
    return rows


def predict_core_asset(ticker: str) -> dict:
    """Compute the full MarketGuard snapshot for one verified Core 5 asset."""
    if ticker not in CORE_ASSETS:
        raise KeyError(f"Unknown Core 5 ticker: {ticker}")

    meta = CORE_ASSETS[ticker]
    metrics, artifacts = load_saved_bundle()
    raw = load_csv(meta["file"])
    vix_df = load_csv(VIX_FILE) if ticker == "^NSEI" else None
    feat = build_features(raw, is_index=meta["is_index"], vix_df=vix_df)

    asset_arts = artifacts[ticker]
    asset_metrics = metrics["assets"][ticker]
    latest_row_df = feat.iloc[[-1]]
    latest = latest_row_df.iloc[0]

    # Volatility forecasts (guard positive floor so sqrt ranges never break).
    r5_df = _get_latest_valid_row(feat, asset_arts["rv_5d"]["features"])
    r21_df = _get_latest_valid_row(feat, asset_arts["rv_21d"]["features"])
    rv5_pred = max(_predict_single(asset_arts["rv_5d"], r5_df), 1e-4)
    rv21_pred = max(_predict_single(asset_arts["rv_21d"], r21_df), 1e-4)

    # Next-day volume forecast (stocks only; exp() converts log-vol back to shares).
    vol_pred_shares = None
    vol_model_name = None
    if not meta["is_index"]:
        rv_df = _get_latest_valid_row(feat, asset_arts["vol_1d"]["features"])
        vol_pred_shares = float(math.exp(_predict_single(asset_arts["vol_1d"], rv_df)))
        vol_model_name = asset_arts["vol_1d"]["model_name"]

    # High-volatility risk (5d): use traffic lights ONLY if a model beat base_rate on validation.
    # Otherwise show "No reliable daily risk signal" + the historical rate (never change winner using Test!).
    risk_art = asset_arts["risk_5d"]
    risk_row_df = _get_latest_valid_row(feat, risk_art["features"])
    has_risk_signal = risk_art["model_name"] != "base_rate" and risk_art["estimator"] is not None
    if has_risk_signal:
        official_prob = float(risk_art["estimator"].predict_proba(risk_row_df[risk_art["features"]])[0, 1])
        risk_light = risk_traffic_light(official_prob)
    else:
        official_prob = float(risk_art["base_rate"])
        risk_light = NO_RELIABLE_RISK_SIGNAL

    price = float(latest["close"])
    range_5d = expected_1sd_range(price, rv5_pred, days=5)
    range_21d = expected_1sd_range(price, rv21_pred, days=21)

    # Historical empirical coverage using past rolling vol (strictly out-of-band check).
    cov_5d = empirical_1sd_coverage(feat, vol_col="rv_5d", days=5)
    cov_21d = empirical_1sd_coverage(feat, vol_col="rv_21d", days=21)

    # NIFTY-only India VIX comparison.
    vix_info = None
    if ticker == "^NSEI" and pd.notna(latest.get("vix_annual")):
        vix_val = float(latest["vix_annual"])
        vix_info = {
            "india_vix_pct": vix_val * 100,
            "forecast_rv21_pct": rv21_pred * 100,
            "spread_pp": (vix_val - rv21_pred) * 100,
        }

    return {
        "lane": "Verified Core 5",
        "ticker": ticker,
        "label": meta["label"],
        "is_index": meta["is_index"],
        "data_date": feat.index[-1].strftime("%Y-%m-%d"),
        "price": price,
        "volume": float(latest["volume"]),
        "vol_pred_next_day": vol_pred_shares,
        "vol_model": vol_model_name,
        "rsi_14": float(latest["rsi_14"]),
        "rv_1d_pct": float(latest["rv_1d"] * 100),
        "rv_5d_pct": float(latest["rv_5d"] * 100),
        "rv_21d_pct": float(latest["rv_21d"] * 100),
        "rv_5d_p80_pct": float(latest["rv_5d_p80_252d"] * 100),
        "forecast_rv_5d_pct": rv5_pred * 100,
        "forecast_rv_5d_model": asset_arts["rv_5d"]["model_name"],
        "forecast_rv_21d_pct": rv21_pred * 100,
        "forecast_rv_21d_model": asset_arts["rv_21d"]["model_name"],
        "range_5d": range_5d,
        "range_21d": range_21d,
        "coverage_5d": cov_5d,
        "coverage_21d": cov_21d,
        "risk_model": risk_art["model_name"],
        "risk_has_signal": has_risk_signal,
        "risk_prob": official_prob,
        "risk_light": risk_light,
        "vix_comparison": vix_info,
        "factors": _build_factor_rows(ticker, latest, asset_metrics["tasks"], meta["is_index"]),
    }


def _fit_fast_har_or_baseline(
    ds: pd.DataFrame,
    target_col: str,
    baseline_col: str,
) -> tuple[float, str, dict | None]:
    """Fast transparent HAR regression if >= 252 labeled rows; else last-value."""
    clean = ds.dropna(subset=HAR_FEATURES + [target_col])
    latest_har = ds.dropna(subset=HAR_FEATURES).iloc[[-1]]

    if len(clean) >= 252:
        har = LinearRegression().fit(clean[HAR_FEATURES], clean[target_col].to_numpy())
        pred = max(float(har.predict(latest_har[HAR_FEATURES])[0]), 1e-4)
        coefs = {f: round(float(w), 4) for f, w in zip(HAR_FEATURES, har.coef_)}
        return pred, "har (live, unverified)", {"intercept": round(float(har.intercept_), 4), "coefs": coefs}

    return max(float(latest_har[baseline_col].iloc[0]), 1e-4), "last_value (short history)", None


def predict_live_ticker(ticker: str, start: str = "2018-01-01") -> dict:
    """Lane 2: On-demand estimate for any valid Yahoo Finance ticker.

    Clearly badged 'Live / Unverified' — uses only fast transparent math
    (HAR or last-value baseline + 20d avg volume), never heavy live LightGBM.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Please enter a Yahoo Finance ticker symbol (e.g., SBIN.NS, TCS.NS, AAPL).")

    # If the user searches one of our Core 5 symbols, reuse its verified lane!
    if symbol in CORE_ASSETS:
        return predict_core_asset(symbol)

    raw = fetch_ticker_history(symbol, start=start)
    if raw.empty:
        raise ValueError(
            f"No data found for '{symbol}'. Check the Yahoo Finance symbol "
            "(examples: SBIN.NS, ITC.NS, AAPL)."
        )
    if len(raw) < MIN_LIVE_DAYS:
        raise ValueError(
            f"'{symbol}' only has {len(raw)} trading days of history; "
            f"at least {MIN_LIVE_DAYS} days are needed for 21-day volatility and RSI."
        )

    is_index = symbol.startswith("^")
    ds = build_dataset(raw, is_index=is_index)
    latest = ds.iloc[-1]

    rv5_pred, rv5_model, har5 = _fit_fast_har_or_baseline(ds, "target_rv_5d", "rv_5d")
    rv21_pred, rv21_model, _ = _fit_fast_har_or_baseline(ds, "target_rv_21d", "rv_21d")

    price = float(latest["close"])
    range_5d = expected_1sd_range(price, rv5_pred, days=5)
    range_21d = expected_1sd_range(price, rv21_pred, days=21)
    cov_5d = empirical_1sd_coverage(ds, vol_col="rv_5d", days=5)
    cov_21d = empirical_1sd_coverage(ds, vol_col="rv_21d", days=21)

    # Guard the 1-year percentile strictly on >= 275 rows (never fake it on new IPOs!).
    # Live search only computes a historical base rate, so there is no validated daily risk light.
    has_1y = len(raw) >= MIN_LIVE_1Y_DAYS and pd.notna(latest.get("rv_5d_p80_252d"))
    if has_1y:
        p80_pct = float(latest["rv_5d_p80_252d"] * 100)
        base_rate = float(ds["target_high_vol_5d"].dropna().mean())
        risk_light = NO_RELIABLE_RISK_SIGNAL
        risk_model = "base_rate (live, unverified)"
    else:
        p80_pct = None
        base_rate = None
        risk_light = "Unavailable (< 1 yr history)"
        risk_model = "none"

    vol_pred_shares = None
    vol_model = None
    if not is_index and pd.notna(latest.get("log_vol_20d_avg")):
        vol_pred_shares = float(math.exp(float(latest["log_vol_20d_avg"])))
        vol_model = "avg_20d (live, unverified)"

    factors = [
        {"factor": "1-day realised vol (RV 1d)", "value": f"{latest['rv_1d']*100:.2f}%", "role": "Short-term shock"},
        {"factor": "5-day realised vol (RV 5d)", "value": f"{latest['rv_5d']*100:.2f}%", "role": "Weekly swing level"},
        {"factor": "21-day realised vol (RV 21d)", "value": f"{latest['rv_21d']*100:.2f}%", "role": "Monthly anchor"},
        {"factor": "RSI-14 (neutral stretch)", "value": f"{latest['rsi_14']:.1f}", "role": "Recent momentum context (not buy/sell)"},
    ]
    if not is_index and pd.notna(latest.get("vol_ratio")):
        factors.append({"factor": "Relative volume (vs 20d avg)", "value": f"{latest['vol_ratio']:.2f}x", "role": "Trading activity vs recent average"})
    if has_1y:
        factors.append({"factor": "High-vol threshold (80th pct, 252d)", "value": f"{p80_pct:.2f}%", "role": "Cutoff for 'unusually wild' 5 days"})
    if har5 is not None:
        c = har5["coefs"]
        factors.append({"factor": "HAR-5d statistical weights", "value": f"1d={c['rv_1d']:.2f}, 5d={c['rv_5d']:.2f}, 21d={c['rv_21d']:.2f}", "role": "Statistical association (not cause)"})

    return {
        "lane": "Live / Unverified",
        "warning": (
            "On-demand estimate fetched live from Yahoo Finance. Not part of the "
            "verified Core 5 benchmark — no saved test report card or drift tracking."
        ),
        "ticker": symbol,
        "label": symbol,
        "is_index": is_index,
        "data_date": ds.index[-1].strftime("%Y-%m-%d"),
        "history_days": len(raw),
        "price": price,
        "volume": float(latest["volume"]),
        "vol_pred_next_day": vol_pred_shares,
        "vol_model": vol_model,
        "rsi_14": float(latest["rsi_14"]),
        "rv_1d_pct": float(latest["rv_1d"] * 100),
        "rv_5d_pct": float(latest["rv_5d"] * 100),
        "rv_21d_pct": float(latest["rv_21d"] * 100),
        "rv_5d_p80_pct": p80_pct,
        "forecast_rv_5d_pct": rv5_pred * 100,
        "forecast_rv_5d_model": rv5_model,
        "forecast_rv_21d_pct": rv21_pred * 100,
        "forecast_rv_21d_model": rv21_model,
        "range_5d": range_5d,
        "range_21d": range_21d,
        "coverage_5d": cov_5d,
        "coverage_21d": cov_21d,
        "risk_model": risk_model,
        "risk_has_signal": False,
        "risk_prob": base_rate,
        "risk_light": risk_light,
        "vix_comparison": None,
        "factors": factors,
    }


if __name__ == "__main__":
    print("=== MARKETGUARD CORE 5 LIVE SNAPSHOTS ===")
    for t in CORE_ASSETS:
        s = predict_core_asset(t)
        r5, r21 = s["range_5d"], s["range_21d"]
        print(f"\n[{s['ticker']} — {s['label']}]  date={s['data_date']}  price={s['price']:.2f}  RSI={s['rsi_14']:.1f}")
        print(
            f"  Vol forecast: 5d={s['forecast_rv_5d_pct']:.2f}% ({s['forecast_rv_5d_model']}) | "
            f"21d={s['forecast_rv_21d_pct']:.2f}% ({s['forecast_rv_21d_model']})"
        )
        print(
            f"  1-SD fcast  : 5d +/-{r5['move_pct']*100:.2f}% ({r5['low']:.2f} to {r5['high']:.2f}) | "
            f"21d +/-{r21['move_pct']*100:.2f}% ({r21['low']:.2f} to {r21['high']:.2f})"
        )
        print(
            f"  Past cov    : 5d recent-vol range={s['coverage_5d']['coverage']*100:.1f}% | "
            f"21d recent-vol range={s['coverage_21d']['coverage']*100:.1f}% (NOT forecast accuracy)"
        )
        if s["risk_prob"] is not None:
            print(f"  5d risk     : {s['risk_light']} | historical rate={s['risk_prob']*100:.1f}% (model={s['risk_model']})")
        else:
            print(f"  5d risk     : {s['risk_light']}")
        if s["vol_pred_next_day"] is not None:
            print(f"  Next-day vol: {s['vol_pred_next_day']:,.0f} shares ({s['vol_model']})")
        if s["vix_comparison"] is not None:
            v = s["vix_comparison"]
            print(
                f"  India VIX   : {v['india_vix_pct']:.2f}% vs 21d forecast {v['forecast_rv21_pct']:.2f}% "
                f"(spread={v['spread_pp']:+.2f} pp)"
            )
