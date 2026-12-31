"""Automated safety & math invariant tests for MarketGuard (runs offline)."""

import math
import numpy as np
import pandas as pd
import pytest

import src.predict as predict_mod
from src.data import CORE_ASSETS
from src.explain import build_fact_sheet, fallback_explanation, verify_explanation
from src.features import build_dataset, build_features
from src.predict import (
    NO_RELIABLE_RISK_SIGNAL,
    empirical_1sd_coverage,
    expected_1sd_range,
    load_saved_bundle,
    predict_core_asset,
    risk_traffic_light,
)
from src.report import build_all_test_tables, build_findings_summary, pct_improvement_lower_is_better
from src.train import pick_simplest_winner, time_split_with_gap


def _make_synthetic_ohlcv(n: int = 350, seed: int = 7) -> pd.DataFrame:
    """Create reproducible fake daily OHLCV rows for fast offline tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(0.0, 0.015, size=n)
    close = 1000.0 * np.exp(np.cumsum(rets))
    vol = rng.integers(500_000, 2_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": vol},
        index=dates,
    )


def _make_dummy_snapshot() -> dict:
    return {
        "lane": "Verified Core 5",
        "ticker": "^NSEI",
        "label": "NIFTY 50",
        "data_date": "2026-12-30",
        "price": 25000.0,
        "rsi_14": 45.2,
        "rv_21d_pct": 10.5,
        "forecast_rv_5d_pct": 11.63,
        "forecast_rv_5d_model": "lightgbm",
        "forecast_rv_21d_pct": 12.10,
        "forecast_rv_21d_model": "lightgbm",
        "range_5d": expected_1sd_range(25000.0, 0.1163, 5),
        "range_21d": expected_1sd_range(25000.0, 0.1210, 21),
        "coverage_5d": {"coverage": 0.601, "n_obs": 2900},
        "coverage_21d": {"coverage": 0.638, "n_obs": 2880},
        "risk_model": "base_rate",
        "risk_has_signal": False,
        "risk_prob": 0.205,
        "risk_light": NO_RELIABLE_RISK_SIGNAL,
        "vol_pred_next_day": None,
        "vol_model": None,
        "vix_comparison": {"india_vix_pct": 13.45, "forecast_rv21_pct": 12.10, "spread_pp": 1.35},
    }


def test_no_future_leakage_in_features():
    """Poisoning rows after `cut` must NOT alter any feature at or before `cut`."""
    raw = _make_synthetic_ohlcv(350)
    vix = pd.DataFrame({"Close": np.linspace(12.0, 18.0, 350)}, index=raw.index)
    cut = 280

    poisoned = raw.copy()
    poisoned.iloc[cut + 1 :, poisoned.columns.get_loc("Close")] = 999_999.0
    poisoned.iloc[cut + 1 :, poisoned.columns.get_loc("Volume")] = 1.0
    vix_poisoned = vix.copy()
    vix_poisoned.iloc[cut + 1 :, 0] = 99.0

    orig = build_features(raw, is_index=False, vix_df=vix).iloc[: cut + 1]
    pois = build_features(poisoned, is_index=False, vix_df=vix_poisoned).iloc[: cut + 1]
    pd.testing.assert_frame_equal(orig, pois)


def test_target_high_vol_tail_is_nan_not_false_zero():
    """Newest 5 rows have unknown future vol, so target_high_vol_5d must stay NaN."""
    ds = build_dataset(_make_synthetic_ohlcv(350), is_index=False)
    assert ds["target_rv_5d"].tail(5).isna().all()
    assert ds["target_high_vol_5d"].tail(5).isna().all()


def test_zero_volume_produces_no_infinities():
    """Zero-volume glitch rows must become NaN, never -inf."""
    raw = _make_synthetic_ohlcv(100)
    raw.iloc[40, raw.columns.get_loc("Volume")] = 0.0
    feat = build_features(raw, is_index=False)
    assert int(np.isinf(feat.select_dtypes("number")).sum().sum()) == 0
    assert math.isnan(feat["log_vol"].iloc[40])


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_purge_gap_matches_horizon(horizon: int):
    """Consecutive splits must have strictly `horizon` skipped rows between them."""
    raw = _make_synthetic_ohlcv(300)
    split = time_split_with_gap(raw, horizon=horizon)

    pos_train_last = raw.index.get_loc(split["train"].index[-1])
    pos_val_first = raw.index.get_loc(split["val"].index[0])
    pos_val_last = raw.index.get_loc(split["val"].index[-1])
    pos_test_first = raw.index.get_loc(split["test"].index[0])

    assert pos_val_first - pos_train_last - 1 == horizon
    assert pos_test_first - pos_val_last - 1 == horizon
    assert split["train"].index[-1] < split["val"].index[0] < split["test"].index[0]


def test_pick_simplest_winner_prefers_simpler_on_tie():
    cands = [
        {"model": "baseline", "rmse": 0.1000000},
        {"model": "har", "rmse": 0.0999995},  # within 1e-6 noise
        {"model": "lightgbm", "rmse": 0.105},
    ]
    assert pick_simplest_winner(cands, "rmse") == "baseline"


def test_expected_1sd_range_exact_math():
    """252 trading days -> full annual vol; 63 days (1/4 yr) -> half annual vol."""
    r_yr = expected_1sd_range(price=1000.0, annual_vol=0.20, days=252)
    assert r_yr["move_abs"] == pytest.approx(200.0)
    assert r_yr["low"] == pytest.approx(800.0)
    assert r_yr["high"] == pytest.approx(1200.0)

    r_q = expected_1sd_range(price=1000.0, annual_vol=0.20, days=63)
    assert r_q["move_abs"] == pytest.approx(100.0)


def test_risk_traffic_light_thresholds():
    assert risk_traffic_light(0.24) == "Green"
    assert risk_traffic_light(0.25) == "Amber"
    assert risk_traffic_light(0.44) == "Amber"
    assert risk_traffic_light(0.45) == "Red"


def test_explain_verifier_guards():
    snap = _make_dummy_snapshot()
    sheet = build_fact_sheet(snap)

    # Our own fallback must always pass verification.
    ok_fb, reason_fb = verify_explanation(fallback_explanation(snap), sheet)
    assert ok_fb, reason_fb

    # Rounded + comma-formatted grounded sentence passes.
    good = "On 2026-12-30, NIFTY 50 closed at 25,000.00 with a 5-day forecast of 11.6% and India VIX at 13.45%."
    assert verify_explanation(good, sheet)[0] is True

    # Invented number is blocked.
    bad_num = "NIFTY 50 has a 5-day forecast of 19.8% today."
    ok_n, msg_n = verify_explanation(bad_num, sheet)
    assert not ok_n and "19.8" in msg_n

    # Advisory / options strategy words are blocked.
    for word in ["buy", "bullish", "straddle"]:
        ok_w, msg_w = verify_explanation(f"Consider a {word} view on NIFTY 50.", sheet)
        assert not ok_w and word in msg_w.lower()


def test_live_ticker_guards(monkeypatch):
    with pytest.raises(ValueError):
        predict_mod.predict_live_ticker("   ")

    # Mock a brand-new stock with only 30 trading days (offline, no network).
    monkeypatch.setattr(predict_mod, "fetch_ticker_history", lambda *a, **k: _make_synthetic_ohlcv(30))
    with pytest.raises(ValueError, match="only has 30 trading days"):
        predict_mod.predict_live_ticker("NEWIPO.NS")


def test_core5_base_rate_has_no_traffic_light_or_secondary_logistic():
    """Where base_rate wins, Page 1 data must omit Green/Amber/Red and secondary Logistic."""
    for ticker in CORE_ASSETS:
        snap = predict_core_asset(ticker)
        if snap["risk_model"] == "base_rate":
            assert snap["risk_has_signal"] is False
            assert snap["risk_light"] == NO_RELIABLE_RISK_SIGNAL
            assert "risk_secondary_logistic_prob" not in snap
            assert "risk_secondary_logistic_light" not in snap


def test_live_ticker_shows_no_reliable_risk_signal(monkeypatch):
    """Live search has only a historical base rate, never a validated traffic light."""
    monkeypatch.setattr(predict_mod, "fetch_ticker_history", lambda *a, **k: _make_synthetic_ohlcv(350))
    snap = predict_mod.predict_live_ticker("MOCKCO.NS")
    assert snap["lane"] == "Live / Unverified"
    assert snap["risk_has_signal"] is False
    assert snap["risk_light"] == NO_RELIABLE_RISK_SIGNAL
    assert snap["risk_prob"] is not None


def test_coverage_labeled_as_recent_volatility_range():
    feat = build_features(_make_synthetic_ohlcv(120), is_index=False)
    cov = empirical_1sd_coverage(feat, vol_col="rv_5d", days=5)
    assert cov["basis"] == "recent_volatility (rv_5d)"

    snap = _make_dummy_snapshot()
    sheet = build_fact_sheet(snap).lower()
    fb = fallback_explanation(snap).lower()
    assert "recent-volatility" in sheet and "not forecast-range accuracy" in sheet
    assert "recent-volatility" in fb and "not the accuracy of the forecast range" in fb


def test_explain_verifier_blocks_traffic_lights_when_no_signal():
    snap = _make_dummy_snapshot()
    sheet = build_fact_sheet(snap)

    for color in ["Green", "Amber", "Red"]:
        ok, msg = verify_explanation(
            f"NIFTY 50 has {color} risk at 20.5% for the next 5 days.",
            sheet,
            forbid_traffic_lights=True,
        )
        assert not ok and color.lower() in msg.lower()

    safe = "NIFTY 50 has no reliable daily risk signal (historical rate 20.5%) and a 5-day forecast of 11.63%."
    assert verify_explanation(safe, sheet, forbid_traffic_lights=True)[0] is True


def test_report_metrics_and_dynamic_findings():
    assert pct_improvement_lower_is_better(0.10, 0.08) == pytest.approx(20.0)
    assert pct_improvement_lower_is_better(0.10, 0.12) == pytest.approx(-20.0)

    metrics, _ = load_saved_bundle()
    reg_df, risk_df = build_all_test_tables(metrics)
    assert len(reg_df) == 14
    assert len(risk_df) == 5
    assert (risk_df["% Improvement (Brier)"] == 0.0).all()

    findings = build_findings_summary(metrics)
    assert findings["strong"] and findings["weak"] and findings["failed"]
    assert any("base_rate" in line for line in findings["failed"])
