"""Data download, save, and load helpers for MarketGuard.

Why keep this in its own module?
So the GitHub Actions refresh job, training script, and Streamlit app all
share one single source of truth for clean daily OHLCV CSV files.
"""

from pathlib import Path
import pandas as pd
import yfinance as yf

# Always resolve paths relative to the project root, not the caller's cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
START_DATE = "2015-01-01"

# Core 5 verified benchmark assets (Lane 1).
# Safe lowercase filenames avoid Windows quirks with '^' or '.NS'.
CORE_ASSETS = {
    "^NSEI": {"label": "NIFTY 50", "file": "nsei.csv", "is_index": True},
    "RELIANCE.NS": {"label": "Reliance Industries", "file": "reliance.csv", "is_index": False},
    "TCS.NS": {"label": "TCS", "file": "tcs.csv", "is_index": False},
    "INFY.NS": {"label": "Infosys", "file": "infy.csv", "is_index": False},
    "HDFCBANK.NS": {"label": "HDFC Bank", "file": "hdfcbank.csv", "is_index": False},
}

# India VIX is downloaded separately and used only for NIFTY 50 comparison.
VIX_TICKER = "^INDIAVIX"
VIX_FILE = "indiavix.csv"

EXPECTED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _clean_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize a yfinance DataFrame into clean daily OHLCV rows."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    df = raw.copy()

    # Recent yfinance versions return MultiIndex columns like ('Close', '^NSEI').
    # Flatten to the top level so every caller gets plain column names.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Remove any unexpected columns (e.g. Dividends/Splits if present) and keep order.
    available = [col for col in EXPECTED_COLUMNS if col in df.columns]
    df = df[available].copy()

    # Normalize the index to timezone-naive calendar dates sorted oldest -> newest.
    # Sorting matters because time-series math assumes row t+1 is after row t.
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Drop rows with missing Close because returns cannot be computed without it.
    if "Close" in df.columns:
        df = df.dropna(subset=["Close"])

    return df


def fetch_ticker_history(
    ticker: str,
    start: str = START_DATE,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch split- and dividend-adjusted daily OHLCV data from Yahoo Finance.

    Why auto_adjust=True?
    Without it, stock splits (e.g. 1:1 bonus) create fake -50% crashes in returns
    and blow up volatility estimates. Adjusting history keeps today's Close real
    while making past returns mathematically continuous.
    """
    raw = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    return _clean_ohlcv(raw)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a cleaned OHLCV DataFrame with ISO YYYY-MM-DD dates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, date_format="%Y-%m-%d")


def load_csv(filename: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load a saved CSV back with a sorted Date index."""
    path = data_dir / filename
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df.sort_index()


def download_core_data(
    start: str = START_DATE,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Download all Core 5 assets plus India VIX and save them under data/."""
    targets = {
        ticker: meta["file"] for ticker, meta in CORE_ASSETS.items()
    }
    targets[VIX_TICKER] = VIX_FILE

    summary_rows = []
    for ticker, filename in targets.items():
        df = fetch_ticker_history(ticker, start=start)
        if df.empty:
            raise RuntimeError(f"No data returned by yfinance for {ticker}")

        save_csv(df, data_dir / filename)
        summary_rows.append(
            {
                "ticker": ticker,
                "file": filename,
                "rows": len(df),
                "first_date": df.index.min().strftime("%Y-%m-%d"),
                "last_date": df.index.max().strftime("%Y-%m-%d"),
                "missing_cells": int(df.isna().sum().sum()),
            }
        )

    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    summary = download_core_data()
    print(summary.to_string(index=False))
