# MarketGuard

Built for anyone interested in **market risk analysis**, volatility modeling, and quantitative finance, MarketGuard works like a **wind-speed report**, not a compass: it estimates expected **movement size (volatility)** and **trading activity (volume)** — never price direction, buy/sell advice, or options strategy recommendations.

> **Educational prototype only.** Not SEBI-registered investment advice. This project has not been tested with real users or in live operations.

## Dashboard Tour (View-Only Preview)

Anyone can explore every screen of MarketGuard right here on GitHub (read-only — no login or setup required):

### 1. Dashboard Overview (KPIs, Vol Forecasts & Honest Risk Signal)
![MarketGuard Streamlit Dashboard overview showing No reliable daily risk signal](docs/images/dashboard_preview.png)

### 2. Expected 1-SD Movement Range & Swing Cone
![Expected 1-SD range table and symmetric swing zone cone chart](docs/images/dashboard_1sd_cone.png)

### 3. NIFTY 50 vs. India VIX & Number-Checked Summary
![NIFTY 50 21-day forecast vs India VIX bar chart and number-checked summary](docs/images/dashboard_vix_summary.png)

### 4. Page 2 — Accuracy and What We Learned (All Core 5 Test Results)
![Accuracy and What We Learned test-set summary tables](docs/images/page2_accuracy.png)

### 5. Page 2 — Plain-English Lesson & Limitations
![Plain-English Lesson with wind-speed analogy and 4 headings](docs/images/page2_lesson.png)

## Quantitative Result Charts

### Test-Set RMSE Improvement vs. Baseline
![Test-set RMSE improvement vs baseline across 14 tasks](docs/images/test_rmse_improvement.png)

### Honest Test R² (Strong, Weak & Negative Scores Shown Plainly)
![Honest Test R2 diverging chart across all 14 tasks](docs/images/test_r2_honest.png)

### Past Coverage of a Recent-Volatility 1-SD Range
![Past coverage of a recent-volatility 1-SD range vs 68.3 percent Normal benchmark](docs/images/recent_vol_coverage.png)

## Two-Lane Architecture
- **Lane 1 — Core 5 (Verified):** `^NSEI` (NIFTY 50), `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, and `HDFCBANK.NS` (plus `^INDIAVIX` for NIFTY-only implied-volatility comparison). Backed by saved daily CSVs since `2015-01-01`, purged chronological train/validation/test splits, and KS data drift checks.
- **Lane 2 — Search Any Company (Live / Unverified):** On-demand Yahoo Finance lookup (e.g. `SBIN.NS`, `ITC.NS`, `AAPL`) using fast transparent HAR/baseline estimates, clearly badged **Live / Unverified**, with history-length guards (`>= 60` days minimum, `>= 275` days for 1-year percentile).

## Core Features
1. Latest price, neutral RSI-14, recent 21-day volatility, and data date
2. Next-day trading volume forecast (stocks only, log-scale Ridge or baseline)
3. 5-day and 21-day annualised realised volatility forecasts
4. Symmetric 1-SD expected range: `price * annual_vol * sqrt(days / 252)`, shown alongside **past coverage of a recent-volatility range** (explicitly **not** the accuracy of the forecast range)
5. 5-day high-volatility risk (above past-252-day 80th percentile): shows **No reliable daily risk signal** and the historical rate whenever `base_rate` won on validation (no Green/Amber/Red light unless a model beat `base_rate`)
6. NIFTY 50 only: 21-day forecast next to India VIX (implied volatility)
7. Short Gemini summary (`google-genai==3.12.0`, model `gemini-helium`, `store=False`) strictly verified against a computed fact sheet (blocks invented numbers, advice words, and traffic-light words when no signal exists), with a fixed fallback sentence
8. **Accuracy and What We Learned** tab: test metrics, baseline scores, `% improvement` (all read directly from `models/metrics.json`), concise metric definitions, structured risk-analysis findings summary, purged splits, validation tables, and KS data-drift diagnostics
9. **Factors & Volatility Impact** panel + always-visible **Educational Disclaimer & Safety Notes** box

## Honest Test-Set Results (Opened Once)
Splits are strictly time-ordered with a **purge gap equal to the forecast horizon** (`h = 1, 5, 21`). Winners were chosen on **Validation only** (simplest model that beats simpler models by `> 1e-6`). Neither **R²** nor **ROC-AUC** is an "accuracy percentage."

### Volatility & Volume Tasks (lower MAE / RMSE is better)
| Asset | Task | Winner (Val) | Test MAE | Test RMSE | Test R² | Baseline | Baseline RMSE | % Improvement (RMSE) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| NIFTY 50 (`^NSEI`) | `rv_5d` | `lightgbm` | 0.0417 | 0.0556 | 0.1422 | `last_value` | 0.0674 | +17.5% |
| NIFTY 50 (`^NSEI`) | `rv_21d` | `lightgbm` | 0.0347 | 0.0461 | 0.0059 | `last_value` | 0.0477 | +3.4% |
| Reliance Industries (`RELIANCE.NS`) | `rv_5d` | `har` | 0.0768 | 0.1040 | -0.1637 | `last_value` | 0.1326 | +21.6% |
| Reliance Industries (`RELIANCE.NS`) | `rv_21d` | `har` | 0.0591 | 0.0743 | -0.3720 | `last_value` | 0.0834 | +10.9% |
| Reliance Industries (`RELIANCE.NS`) | `vol_1d` | `ridge` | 0.3105 | 0.4057 | 0.2227 | `avg_20d` | 0.4289 | +5.4% |
| TCS (`TCS.NS`) | `rv_5d` | `har` | 0.0923 | 0.1217 | 0.0026 | `last_value` | 0.1615 | +24.6% |
| TCS (`TCS.NS`) | `rv_21d` | `har` | 0.0592 | 0.0763 | 0.0906 | `last_value` | 0.0835 | +8.6% |
| TCS (`TCS.NS`) | `vol_1d` | `ridge` | 0.3305 | 0.4467 | 0.2803 | `avg_20d` | 0.4778 | +6.5% |
| Infosys (`INFY.NS`) | `rv_5d` | `har` | 0.0972 | 0.1254 | -0.0565 | `last_value` | 0.1698 | +26.1% |
| Infosys (`INFY.NS`) | `rv_21d` | `har` | 0.0604 | 0.0742 | -0.1056 | `last_value` | 0.0816 | +9.1% |
| Infosys (`INFY.NS`) | `vol_1d` | `ridge` | 0.3359 | 0.4508 | 0.3474 | `avg_20d` | 0.4789 | +5.9% |
| HDFC Bank (`HDFCBANK.NS`) | `rv_5d` | `har` | 0.0665 | 0.0863 | 0.1661 | `last_value` | 0.1033 | +16.5% |
| HDFC Bank (`HDFCBANK.NS`) | `rv_21d` | `har` | 0.0471 | 0.0646 | 0.1897 | `last_value` | 0.0761 | +15.1% |
| HDFC Bank (`HDFCBANK.NS`) | `vol_1d` | `ridge` | 0.3089 | 0.4311 | 0.3226 | `avg_20d` | 0.4559 | +5.4% |

### 5-Day High-Volatility Risk Task (lower Brier is better)
| Asset | Winner (Val) | Test Brier | Baseline (`base_rate`) | % Improvement (Brier) | Test ROC-AUC | Test Pos Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| NIFTY 50 (`^NSEI`) | `base_rate` | 0.1941 | 0.1941 | 0.0% | 0.5000 | 25.7% |
| Reliance Industries (`RELIANCE.NS`) | `base_rate` | 0.1687 | 0.1687 | 0.0% | 0.5000 | 21.5% |
| TCS (`TCS.NS`) | `base_rate` | 0.2151 | 0.2151 | 0.0% | 0.5000 | 29.9% |
| Infosys (`INFY.NS`) | `base_rate` | 0.2014 | 0.2014 | 0.0% | 0.5000 | 27.1% |
| HDFC Bank (`HDFCBANK.NS`) | `base_rate` | 0.1772 | 0.1772 | 0.0% | 0.5000 | 23.0% |

## What Did We Learn?
- **Strong results:** **14 of 14** volatility/volume tasks beat their baseline RMSE on the test set; **7 of 14** also had **Test R² ≥ 0.10** (all 4 stock volume tasks achieved R² `0.22`–`0.35`, and volatility RMSE fell `3.4%`–`26.1%` vs. `last_value`).
- **Weak results:** **7 of 14** tasks had low Test R² (`< 0.10`), including **4 negative R²** scores (`RELIANCE.NS rv_5d` `-0.1637`, `rv_21d` `-0.3720`; `INFY.NS rv_5d` `-0.0565`, `rv_21d` `-0.1056`) caused by regime shifts. High Train-vs-Test drift (KS `D ≥ 0.30`) appeared in `^NSEI vix_annual` (`0.345`) and `RELIANCE.NS rv_21d` (`0.332`).
- **Failed / no-edge results:** **5 of 5** assets kept `base_rate` on Validation Brier score for 5-day high-volatility risk (`0.0%` improvement, `ROC-AUC = 0.50`), so Page 1 shows **No reliable daily risk signal** instead of a Green/Amber/Red light. *(We did not switch winners after peeking at Test.)*
- **Coverage note:** In our data, **past coverage of a recent-volatility 5-day 1-SD range** was `60.1%`–`63.2%` across Core 5 (vs. `68.3%` Normal theory) — note this measures trailing volatility, **not** the accuracy of the forecast range.

## How Can It Help? (and What Can It Not Do?)
- **Who it helps (educational & analytical):** Analysts, students, and researchers interested in **market risk analysis** exploring how movement size shifts across volatility regimes — or operations teams planning for busier trading days *(untested prototype — not deployed with real users)*.
- **Cannot do:** No price direction, no buy/sell/hold or options strategy advice, no news/earnings/policy awareness, and live-search tickers have no verified test-set report card or drift tracking.

## Quickstart (Exact Pinned Versions)
Dependencies in `requirements.txt` are pinned with `==` (including `scikit-learn==1.10.0`) so reviewers reproduce the exact environment:
```powershell
pip install -r requirements.txt
python -m src.data        # download Core 5 + India VIX CSVs into data/
python -m src.train       # train, select on val, evaluate test once, save models/
python -m pytest -v       # run offline math, leakage & safety tests
streamlit run app.py      # launch dashboard
```

Optional Gemini explanation: set `GEMINI_API_KEY` as an environment variable (or in `.streamlit/secrets.toml` — both are gitignored). Without a key, the app uses a fixed computed fallback sentence.

## Project Layout
```text
app.py                  Streamlit dashboard (Dashboard + Accuracy and What We Learned)
src/data.py             yfinance download, split adjustment, CSV save/load
src/features.py         Leak-free past features + future targets
src/train.py            Purged splits, model selection, single test run, KS drift
src/predict.py          1-SD range, recent-vol coverage, risk signal, Core 5 & live ticker
src/explain.py          Gemini summary + number/advice/risk-light verifier + fallback
src/report.py           Dynamic Page 2 tables, % improvement & findings from metrics.json
tests/test_marketguard.py Offline invariant & safety tests
data/                   Saved daily OHLCV CSVs
models/                 metrics.json & artifacts.joblib
```

## Educational Disclaimer
MarketGuard is for **educational use only** and is NOT SEBI-registered investment advice. Daily OHLCV data cannot see earnings, RBI policy, budgets, news, or global shocks. Past statistical patterns can fail.
