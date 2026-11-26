"""Download the S&P 500 (^GSPC) from Yahoo daily close and write `asset_data/market_index_sp500.csv`.

That file is the market benchmark subtracted from the ERRI index to form the risk premium
of Figure 3, read by `ERRI index construction and analysis.R`. It ships with the package,

The layout is one row per *weekday* over the whole span, with an empty value on market
holidays; `na.locf()` in the R script forward-fills those before differencing. Columns are
`observation_date` and `market_index`.

Values are rounded to 2dp.

Usage (from the replication package root):
`python data_construction/download_market_index_sp500.py`
"""

import json
import urllib.request

import pandas as pd

# Span of the shipped file. ERRI begins in 1974, so the 1971 start leaves ample margin.
START = pd.Timestamp("1971-02-05")
END = pd.Timestamp("2025-12-15")

OUT_PATH = "asset_data/market_index_sp500.csv"

CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC"
    "?period1={p1}&period2={p2}&interval=1d"
)


def fetch_gspc(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Daily ^GSPC close indexed by trading date, over [start, end]."""
    url = CHART_URL.format(
        # Pad the window by a day on each side; Yahoo's bounds are timestamp-exact.
        p1=int(start.timestamp()) - 86400,
        p2=int(end.timestamp()) + 86400,
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)

    result = payload["chart"]["result"][0]
    close = pd.Series(
        result["indicators"]["quote"][0]["close"],
        # Yahoo stamps each bar at the exchange open; convert to the NY calendar date.
        index=pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None),
        name="market_index",
    )
    close = close[~close.index.duplicated(keep="first")].sort_index()
    return close.loc[start:end]


def to_fred_layout(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp):
    """Reindex onto FRED's weekday calendar: holidays present but blank."""
    weekdays = pd.date_range(start, end, freq="B")
    out = close.reindex(weekdays).round(2)
    out.index.name = "observation_date"
    return out


def main():
    close = fetch_gspc(START, END)
    out = to_fred_layout(close, START, END)

    out.to_csv(OUT_PATH, float_format="%.2f", na_rep="")

    print(f"wrote {OUT_PATH}")
    print(f"  rows (weekdays)   : {len(out)}")
    print(f"  trading days      : {int(out.notna().sum())}")
    print(f"  blank (holidays)  : {int(out.isna().sum())}")
    print(f"  span              : {out.index.min().date()} -> {out.index.max().date()}")
    print(f"  first / last close: {close.iloc[0]:.2f} / {close.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()
