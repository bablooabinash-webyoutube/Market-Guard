"""Leak-free past features (and later, future targets) for MarketGuard.

Rule of thumb for every function in `build_features`:
Row `t` may ONLY look at prices/volumes from day `t` and earlier (<= t).
No centering, no backward fill, no full-sample statistics!
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_log_returns(close: pd.Series) -> pd.Series:
    """Compute daily log returns: r_t = ln(P_t / P_{t-1}).

    Why log returns instead of simple % returns?
    They are time-additive (sum of daily log returns = multi-day log return)
    and treat +10% / -10% moves symmetrically in variance math.
    """
    return np.log(close / close.shift(1))


def compute_realised_vol(log_ret: pd.Series, window: int) -> pd.Series:
    """Compute annualised zero-mean RMS realised volatility over `window` days.

    Formula: sqrt(252 * mean(r_{t-w+1}^2 ... r_t^2))

    Why zero-mean RMS instead of sample std(ddof=1)?
    1. Sample std is undefined (NaN) when window=1, whereas RMS works cleanly
       for 1-day, 5-day, AND 21-day horizons (needed for the HAR model).
    2. For daily returns, the mean is tiny relative to the std, so RMS and std
       are nearly identical over 5-21 days.
    """
    squared = log_ret ** 2
    mean_sq = squared.rolling(window=window, min_periods=window).mean()
    return np.sqrt(TRADING_DAYS_PER_YEAR * mean_sq)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's 14-day Relative Strength Index (0 to 100).

    Shown strictly as neutral momentum/stretch context — NEVER as buy/sell.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Wilder smoothing uses alpha = 1/period (strictly causal: uses past only).
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # Guard avg_loss == 0 (all-up window) so RSI cleanly equals 100, not inf.
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, 100.0).where(avg_gain.notna())


def build_features(
    df: pd.DataFrame,
    is_index: bool = False,
    vix_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly past-only features from a cleaned daily OHLCV DataFrame.

    Returns a new DataFrame aligned to `df.index` containing Close, Volume,
    log returns, HAR volatility features (1d/5d/21d), RSI-14, optional stock
    volume features, and optional India VIX (NIFTY 50 only).
    """
    out = pd.DataFrame(index=df.index)
    out["close"] = df["Close"].astype(float)
    out["volume"] = df["Volume"].astype(float)

    # Daily log return and HAR volatility components (in decimal, e.g. 0.18 = 18%).
    out["log_ret"] = compute_log_returns(out["close"])
    out["rv_1d"] = compute_realised_vol(out["log_ret"], window=1)
    out["rv_5d"] = compute_realised_vol(out["log_ret"], window=5)
    out["rv_21d"] = compute_realised_vol(out["log_ret"], window=21)

    # Neutral recent-stretch context (also helps Risk & LightGBM models).
    out["rsi_14"] = compute_rsi(out["close"], period=14)

    # Stock-only volume features.
    # Why replace 0 with NaN? Historical NSE CSVs include 2 zero-vol glitch rows per stock;
    # np.log(0) = -inf would silently corrupt averages and Ridge/LightGBM.
    if not is_index:
        vol_clean = out["volume"].where(out["volume"] > 0.0, np.nan)
        vol_20d_avg = vol_clean.rolling(window=20, min_periods=10).mean()
        out["vol_20d_avg"] = vol_20d_avg
        out["vol_ratio"] = vol_clean / vol_20d_avg
        out["log_vol"] = np.log(vol_clean)
        out["log_vol_5d_avg"] = out["log_vol"].rolling(window=5, min_periods=3).mean()
        out["log_vol_20d_avg"] = out["log_vol"].rolling(window=20, min_periods=10).mean()

    # Past-252-day 80th percentile of 5-day realised volatility (strictly <= t).
    # Used as the threshold for our Green/Amber/Red high-volatility risk target.
    out["rv_5d_p80_252d"] = out["rv_5d"].rolling(window=252, min_periods=252).quantile(0.80)

    # Optional India VIX alignment (NIFTY 50 only).
    # Divide by 100 so VIX=13.45% becomes 0.1345 (same unit as rv_21d).
    # ffill() ONLY — never bfill(), which would steal tomorrow's VIX!
    if vix_df is not None and not vix_df.empty:
        vix_aligned = vix_df["Close"].astype(float).reindex(out.index).ffill()
        out["vix_annual"] = vix_aligned / 100.0
        out["vix_minus_rv21"] = out["vix_annual"] - out["rv_21d"]

    return out


def add_targets(features: pd.DataFrame, is_index: bool = False) -> pd.DataFrame:
    """Attach strictly future prediction targets to a past-only feature table.

    Row `t` asks: "Using info known at close of day t, what happens NEXT?"
    - target_rv_5d:       realised vol over days t+1 .. t+5
    - target_rv_21d:      realised vol over days t+1 .. t+21
    - target_high_vol_5d: 1 if target_rv_5d > past-252d 80th percentile, else 0
    - target_log_vol_1d:  log(volume) on day t+1 (stocks only)

    NOTE: These target columns MUST NEVER be passed as model inputs (X)!
    """
    out = features.copy()

    # rv_5d at row t+5 covers log returns r_{t+1} .. r_{t+5}; shift(-5) aligns it to row t.
    out["target_rv_5d"] = out["rv_5d"].shift(-5)
    out["target_rv_21d"] = out["rv_21d"].shift(-21)

    # Guard NaN explicitly! In Python/pandas, (NaN > x) is False, NOT NaN —
    # without this mask, the newest 5 rows would get fake label 0.0.
    valid_risk = out["target_rv_5d"].notna() & out["rv_5d_p80_252d"].notna()
    out["target_high_vol_5d"] = np.where(
        valid_risk,
        (out["target_rv_5d"] > out["rv_5d_p80_252d"]).astype(float),
        np.nan,
    )

    if not is_index and "log_vol" in out.columns:
        out["target_log_vol_1d"] = out["log_vol"].shift(-1)

    return out


def build_dataset(
    df: pd.DataFrame,
    is_index: bool = False,
    vix_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convenience helper: build past features and attach future targets."""
    return add_targets(build_features(df, is_index=is_index, vix_df=vix_df), is_index=is_index)
