"""MarketGuard — Educational Volatility & Risk Explorer (Streamlit app).

Strictly non-advisory: estimates expected MOVEMENT SIZE and RISK only —
never price direction, never buy/sell/hold advice, never options strategies.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data import CORE_ASSETS, fetch_ticker_history, load_csv
from src.explain import explain_snapshot
from src.predict import (
    expected_1sd_range,
    load_saved_bundle,
    predict_core_asset,
    predict_live_ticker,
)
from src.report import METRIC_GUIDE, build_all_test_tables, build_findings_summary

st.set_page_config(page_title="MarketGuard", layout="wide")


def _get_gemini_key() -> str:
    """Read GEMINI_API_KEY from env or Streamlit secrets without failing if absent."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


@st.cache_data(ttl=1800)
def _cached_metrics() -> dict:
    metrics, _ = load_saved_bundle()
    return metrics


@st.cache_data(ttl=1800)
def _cached_core_snapshot(ticker: str) -> dict:
    return predict_core_asset(ticker)


@st.cache_data(ttl=1800)
def _cached_live_snapshot(ticker: str) -> dict:
    return predict_live_ticker(ticker)


@st.cache_data(ttl=1800)
def _cached_recent_close(ticker: str, is_core: bool) -> pd.Series:
    """Return recent 60 trading days of Close prices for the 1-SD cone chart."""
    if is_core:
        return load_csv(CORE_ASSETS[ticker]["file"])["Close"].tail(60)
    return fetch_ticker_history(ticker, start="2025-01-01")["Close"].tail(60)


def _plot_1sd_cone(close_series: pd.Series, snapshot: dict) -> plt.Figure:
    """Draw recent price history plus symmetric 5d and 21d 1-SD movement cones."""
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    hist_x = np.arange(len(close_series))
    ax.plot(hist_x, close_series.to_numpy(), color="#1f4e79", linewidth=1.8, label="Recent Close")

    last_x = hist_x[-1]
    last_p = float(snapshot["price"])
    r5 = snapshot["range_5d"]
    r21 = snapshot["range_21d"]

    # Draw 21-day cone (wider, softer) and 5-day cone (narrower, darker).
    x21 = np.array([last_x, last_x + 21])
    ax.fill_between(
        x21,
        [last_p, r21["low"]],
        [last_p, r21["high"]],
        color="#d9eaf7",
        alpha=0.85,
        label=f"21d 1-SD zone (+/-{r21['move_pct']*100:.2f}%)",
    )
    x5 = np.array([last_x, last_x + 5])
    ax.fill_between(
        x5,
        [last_p, r5["low"]],
        [last_p, r5["high"]],
        color="#5b9bd5",
        alpha=0.50,
        label=f"5d 1-SD zone (+/-{r5['move_pct']*100:.2f}%)",
    )
    ax.axhline(last_p, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(last_x, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(f"{snapshot['label']} — Symmetric 1-SD Swing Zone (Size Only, NOT Direction)")
    ax.set_xlabel("Trading Days (past 60 days -> next 21 trading days)")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _render_risk_badge(light: str, prob: float | None, model_name: str, has_signal: bool) -> None:
    """Show Green/Amber/Red ONLY when a model beat base_rate on validation."""
    if prob is None:
        st.metric("5-day High-Vol Risk", "Unavailable")
        st.caption("Requires >= 275 trading days for a 1-year percentile.")
    elif not has_signal:
        st.metric("5-day High-Vol Risk", f"{prob*100:.1f}% rate")
        st.caption(f"**No reliable daily risk signal** — historical rate only (`{model_name}`).")
    else:
        palette = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}
        icon = palette.get(light, "⚪")
        st.metric("5-day High-Vol Risk", f"{icon} {light}")
        st.caption(f"Probability: **{prob*100:.1f}%** | Model: `{model_name}` (vs 252d 80th pct)")


def _render_disclaimer_box() -> None:
    """Always-visible educational disclaimer and non-advisory safety notes."""
    with st.container(border=True):
        st.markdown("### Educational Disclaimer & Learner Safety Notes")
        st.warning(
            "**Disclaimer:** MarketGuard is an **educational tool only** — NOT SEBI-registered "
            "investment advice. It never predicts price direction and never recommends buying, "
            "selling, holding, or any options strategy. Past statistical patterns can fail."
        )
        st.markdown(
            """
- **Size, not direction:** Volatility shows how *wide* swings could be — never whether price will go up or down.
- **Fat tails happen:** In our data, future prices stayed inside a **recent-volatility 5-day 1-SD range** roughly **60–63%** of the time (outside **37–40%**, more than the textbook 31.7%). That is not a test of the forecast range's accuracy.
- **Check data freshness & lane:** Always check the **Data Date** and whether a ticker is **Verified Core 5** or **Live / Unverified**.
- **Blind spots exist:** Daily price/volume/VIX data cannot see earnings, RBI policy, budgets, news, or global shocks.
- **AI summary limit:** The summary box only rephrases computed numbers and is checked by code — never treat it as advice.
            """
        )


def _render_dashboard_tab(snapshot: dict, is_core: bool) -> None:
    """Main tab: all core MarketGuard metrics, range cone, factors, AI summary, disclaimer."""
    if is_core:
        st.success(f"**Verified Core 5** (Data date: `{snapshot['data_date']}`) — Backed by saved CSVs since 2015, purged train/val/test evaluation, and drift checks.")
    else:
        st.warning(f"**Live / Unverified** (Data date: `{snapshot['data_date']}`) — {snapshot['warning']}")

    # Row 1: Roomy 4-column KPI bar (avoids ellipsis truncation on laptop screens)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Price", f"{snapshot['price']:,.2f}")
    c2.metric("RSI-14 (neutral)", f"{snapshot['rsi_14']:.1f}")
    c3.metric("Recent 21d Vol", f"{snapshot['rv_21d_pct']:.2f}%")
    if snapshot["vol_pred_next_day"] is not None:
        c4.metric("Next-Day Volume", f"{snapshot['vol_pred_next_day']:,.0f}")
        c4.caption(f"Model: `{snapshot['vol_model']}`")
    else:
        c4.metric("Next-Day Volume", "N/A")
        c4.caption("Index — stocks only")

    st.divider()

    # Row 2: Volatility forecasts & Green/Amber/Red risk
    f1, f2, f3 = st.columns(3)
    f1.metric("5-Day Vol Forecast", f"{snapshot['forecast_rv_5d_pct']:.2f}%")
    f1.caption(f"Model: `{snapshot['forecast_rv_5d_model']}`")
    f2.metric("21-Day Vol Forecast", f"{snapshot['forecast_rv_21d_pct']:.2f}%")
    f2.caption(f"Model: `{snapshot['forecast_rv_21d_model']}`")
    with f3:
        _render_risk_badge(
            snapshot["risk_light"],
            snapshot["risk_prob"],
            snapshot["risk_model"],
            snapshot.get("risk_has_signal", False),
        )

    # 1-SD Range summary + cone chart
    st.subheader("Expected 1-SD Movement Range (Symmetric, Non-Directional)")
    r5, r21 = snapshot["range_5d"], snapshot["range_21d"]
    cov5, cov21 = snapshot["coverage_5d"], snapshot["coverage_21d"]
    range_df = pd.DataFrame(
        [
            {
                "Horizon": "5 trading days",
                "Annualised Vol": f"{snapshot['forecast_rv_5d_pct']:.2f}%",
                "1-SD Move (+/-%)": f"+/-{r5['move_pct']*100:.2f}%",
                "Forecast 1-SD Range": f"{r5['low']:,.2f} to {r5['high']:,.2f}",
                "Past Coverage of Recent-Vol Range": f"{cov5['coverage']*100:.1f}% ({cov5['n_obs']} days)",
                "Normal Benchmark": "68.3%",
            },
            {
                "Horizon": "21 trading days",
                "Annualised Vol": f"{snapshot['forecast_rv_21d_pct']:.2f}%",
                "1-SD Move (+/-%)": f"+/-{r21['move_pct']*100:.2f}%",
                "Forecast 1-SD Range": f"{r21['low']:,.2f} to {r21['high']:,.2f}",
                "Past Coverage of Recent-Vol Range": f"{cov21['coverage']*100:.1f}% ({cov21['n_obs']} days)",
                "Normal Benchmark": "68.3%",
            },
        ]
    )
    st.dataframe(range_df, hide_index=True, width="stretch")
    st.caption(
        "Coverage note: **Past Coverage of Recent-Vol Range** checks how often past prices stayed inside "
        "a band built from *recent trailing volatility* (`rv_5d` / `rv_21d`) — it is **NOT** the accuracy of the forecast range."
    )

    try:
        recent_close = _cached_recent_close(snapshot["ticker"], is_core=is_core)
        fig = _plot_1sd_cone(recent_close, snapshot)
        st.pyplot(fig)
        plt.close(fig)
    except Exception as exc:
        st.caption(f"Could not render cone chart: {exc}")

    # NIFTY-only India VIX comparison
    if snapshot.get("vix_comparison") is not None:
        st.subheader("NIFTY 50: 21-Day Forecast vs. India VIX (Implied Volatility)")
        v = snapshot["vix_comparison"]
        vc1, vc2, vc3 = st.columns(3)
        vc1.metric("21d Realised Vol Forecast", f"{v['forecast_rv21_pct']:.2f}%")
        vc2.metric("India VIX (Implied Vol)", f"{v['india_vix_pct']:.2f}%")
        vc3.metric("VIX minus Forecast", f"{v['spread_pp']:+.2f} pp")
        vix_fig, vax = plt.subplots(figsize=(5.5, 2.2))
        vax.barh(["21d Forecast", "India VIX"], [v["forecast_rv21_pct"], v["india_vix_pct"]], color=["#5b9bd5", "#ed7d31"])
        vax.set_xlabel("Annualised Volatility (%)")
        vax.grid(axis="x", alpha=0.25)
        vix_fig.tight_layout()
        st.pyplot(vix_fig)
        plt.close(vix_fig)

    # Safe Gemini Explanation (with code verification + fixed fallback)
    st.subheader("Plain-English Summary (Number-Checked)")
    explanation = explain_snapshot(snapshot, api_key=_get_gemini_key())
    st.info(explanation["text"])
    st.caption(f"Source: `{explanation['source']}` — {explanation['reason']}")
    with st.expander("View exact fact sheet sent to the explainer"):
        st.code(explanation["fact_sheet"], language="text")

    # Factors & Volatility Impact Panel (stacked full-width to prevent laptop overflow)
    st.subheader("Factors & Volatility Impact (Statistical Context Only)")
    st.markdown("**Measured Factors**")
    st.dataframe(pd.DataFrame(snapshot["factors"]), hide_index=True, width="stretch")
    st.caption("Weights show statistical association on historical data — NOT guaranteed cause.")

    st.markdown("**If 5-Day Volatility Were Different (Impact on 1-SD Range)**")
    base_vol = snapshot["forecast_rv_5d_pct"] / 100.0
    impact_rows = []
    for label, mult in [("Half (0.5x)", 0.5), ("Current forecast (1.0x)", 1.0), ("Double (2.0x)", 2.0)]:
        r = expected_1sd_range(snapshot["price"], base_vol * mult, days=5)
        impact_rows.append(
            {
                "Scenario": label,
                "Annual Vol": f"{base_vol * mult * 100:.2f}%",
                "5d 1-SD Move": f"+/-{r['move_abs']:,.2f} (+/-{r['move_pct']*100:.2f}%)",
            }
        )
    st.dataframe(pd.DataFrame(impact_rows), hide_index=True, width="stretch")
    st.caption("Because range = price * vol * sqrt(5/252), doubling volatility doubles the swing zone.")

    st.divider()
    _render_disclaimer_box()


def _render_evidence_tab(metrics: dict, default_ticker: str) -> None:
    """Page 2: Accuracy and What We Learned — all numbers read from metrics.json."""
    st.header("Accuracy and What We Learned")
    st.caption(
        f"Every number below is read directly from `models/metrics.json` "
        f"(generated `{metrics['generated_at_utc']}`). Test sets were opened ONCE after locking validation winners."
    )

    st.subheader("All Core 5 Assets — Test-Set Summary")
    reg_df, risk_df = build_all_test_tables(metrics)

    st.markdown("**Volatility & Volume Forecasts (Test Set — lower MAE / RMSE is better)**")
    st.dataframe(reg_df, hide_index=True, width="stretch")

    st.markdown("**5-Day High-Volatility Risk (Test Set — lower Brier is better)**")
    st.dataframe(risk_df, hide_index=True, width="stretch")
    st.caption(
        "Where `base_rate` won on Validation Brier score, Page 1 shows **No reliable daily risk signal** "
        "and the historical rate instead of a Green/Amber/Red light. "
        "Neither **R²** nor **ROC-AUC** is an 'accuracy percentage'."
    )

    with st.expander("What do these metrics mean? (one easy line each)", expanded=True):
        guide_df = pd.DataFrame(METRIC_GUIDE, columns=["Metric", "Plain-English Meaning"])
        st.dataframe(guide_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Plain-English Lesson")
    st.info(
        "**Everyday analogy:** Think of MarketGuard like a **wind-speed report**, not a compass. "
        "It tries to estimate how **strong the gusts** might be (price swing size) and how **busy the street** "
        "might get (trading volume) — never which way the wind will blow."
    )

    findings = build_findings_summary(metrics)
    st.markdown("#### What did we forecast?")
    st.markdown(
        "- **Price swing size (volatility)** over the next **5** and **21** trading days (Core 5 verified + live search).\n"
        "- **Next-day trading volume** for individual stocks only (not indices).\n"
        "- **Whether the next 5 days could be unusually wild** (above the past 252-day 80th percentile)."
    )

    st.markdown("#### What did we find?")
    st.markdown("**Strong results:**\n" + "\n".join(f"- {item}" for item in findings["strong"]))
    if findings["weak"]:
        st.markdown("**Weak results:**\n" + "\n".join(f"- {item}" for item in findings["weak"]))
    if findings["failed"]:
        st.markdown("**Failed / no-edge results:**\n" + "\n".join(f"- {item}" for item in findings["failed"]))

    st.markdown("#### How can it help?")
    st.markdown(
        "- **For market risk analysis:** Designed for analysts, students, and researchers exploring how a typical swing range changes across volatility regimes — without guessing direction.\n"
        "- **For an operations team:** Volume and volatility estimates could help teams think about preparing for busier trading days *(this is an educational prototype — not tested in real operations or with real users)*."
    )

    st.markdown("#### What can it not do?")
    st.markdown(
        "- **No price direction:** It never predicts whether prices will go up or down.\n"
        "- **No buy/sell or strategy advice:** It is educational only, not SEBI-registered advice.\n"
        "- **No news awareness:** Daily price/volume/VIX data cannot see earnings, RBI policy, budgets, or global shocks.\n"
        "- **Live-search results are unverified:** Any searched ticker outside Core 5 runs a quick estimate with no saved test-set report card or drift check."
    )

    st.divider()
    st.subheader("Inspect One Verified Asset in Detail (Splits, Validation & Drift)")

    core_keys = list(CORE_ASSETS.keys())
    idx = core_keys.index(default_ticker) if default_ticker in core_keys else 0
    selected = st.selectbox(
        "Inspect verified Core 5 asset:",
        options=core_keys,
        index=idx,
        format_func=lambda t: f"{CORE_ASSETS[t]['label']} ({t})",
        key="evidence_asset",
    )
    info = metrics["assets"][selected]
    st.markdown(f"**Data file:** `{info['file']}` | **Rows:** `{info['data_rows']}` | **Last date:** `{info['data_last_date']}`")

    for task_name, task_info in info["tasks"].items():
        with st.expander(f"Task: {task_name}  —  Selected Winner: `{task_info['winner']}`", expanded=False):
            sp = task_info["split"]
            st.caption(
                f"Train: `{sp['train_range']}` ({sp['train_n']}) | gap=`{sp['gap_train_val']}` | "
                f"Val: `{sp['val_range']}` ({sp['val_n']}) | gap=`{sp['gap_val_test']}` | "
                f"Test: `{sp['test_range']}` ({sp['test_n']})"
            )
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Test Set (Opened Once)**")
                st.dataframe(pd.DataFrame(task_info["test"]), hide_index=True, width="stretch")
            with t2:
                st.markdown("**Validation Set (Used to Select Winner)**")
                st.dataframe(pd.DataFrame(task_info["val"]), hide_index=True, width="stretch")
            if task_name == "risk_5d":
                st.caption(
                    f"`base_rate` won on Validation Brier score, so we did NOT retroactively "
                    f"switch winners after seeing Test. Test positive rate = {task_info['test_positive_rate']*100:.1f}%."
                )

    st.subheader("Data Drift Check — Train vs. Test (Two-Sample KS Statistic `D`)")
    drift_df = pd.DataFrame(info["drift_train_vs_test"]).copy()
    if "ks_pvalue" in drift_df.columns:
        drift_df["ks_pvalue"] = drift_df["ks_pvalue"].apply(lambda x: f"{x:.2e}")
    st.dataframe(drift_df, hide_index=True, width="stretch")
    st.caption("Drift guide: `D < 0.15` Low | `0.15–0.30` Moderate | `>= 0.30` High. `D` measures max CDF distance (effect size).")

    st.subheader("Known Limitations")
    st.markdown(
        """
- **No external news/events:** Daily price, volume, and VIX cannot see earnings dates, RBI policy, budgets, or geopolitical shocks.
- **Regime shifts & negative R²:** On some stocks (e.g., Reliance, Infosys), volatility Test R² is slightly negative due to calm-vs-volatile regime shifts — HAR still strongly beats the last-value baseline.
- **Corporate events:** Structural shifts (like HDFC Bank's 2023 merger lifting trading volume) affect historical averages; linear Ridge extrapolated smoothly where tree models capped.
- **Fat tails:** Empirical 5-day 1-SD coverage (~60–63%) falls below Normal theory (68.3%).
- **Partial intraday bar:** Running data download before 3:30 PM IST captures an incomplete current-day candle.
        """
    )


def main() -> None:
    metrics = _cached_metrics()

    st.title("MarketGuard")
    st.caption("Educational volatility, expected movement range, and risk explorer — never price direction or trading advice.")

    with st.sidebar:
        st.header("Choose an Asset")
        lane = st.radio(
            "Data Lane",
            options=["Core 5 (Verified)", "Search Any Company (Live)"],
        )

        selected_core = "^NSEI"
        live_symbol = ""
        if lane == "Core 5 (Verified)":
            selected_core = st.selectbox(
                "Select Verified Asset",
                options=list(CORE_ASSETS.keys()),
                format_func=lambda t: f"{CORE_ASSETS[t]['label']} ({t})",
            )
        else:
            live_symbol = st.text_input(
                "Yahoo Finance Symbol",
                value="SBIN.NS",
                help="Examples: SBIN.NS, ITC.NS, TATAMOTORS.NS, AAPL",
            )
            st.caption("Fetched live on demand — labeled **Live / Unverified**.")

        st.divider()
        st.caption(f"Core 5 trained: `{metrics['generated_at_utc']}`")
        st.caption("API keys are kept out of GitHub (env / Streamlit secrets only).")

    tab_dash, tab_ev = st.tabs(["Dashboard", "Accuracy and What We Learned"])

    with tab_dash:
        if lane == "Core 5 (Verified)":
            snap = _cached_core_snapshot(selected_core)
            _render_dashboard_tab(snap, is_core=True)
        else:
            try:
                snap = _cached_live_snapshot(live_symbol)
                _render_dashboard_tab(snap, is_core=(snap["lane"] == "Verified Core 5"))
            except Exception as exc:
                st.error(str(exc))
                _render_disclaimer_box()

    with tab_ev:
        _render_evidence_tab(metrics, default_ticker=selected_core)


if __name__ == "__main__":
    main()
