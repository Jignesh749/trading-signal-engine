"""Daily OHLCV prices for S&P 500 stocks, Feb 2013 - Feb 2018."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "all_stocks_5yr.csv"


def load_prices(tickers=None, path: Path = DATA_PATH) -> pd.DataFrame:
    """Return a long dataframe: date, ticker, open, high, low, close, volume."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading price data (~30 MB)...")
        urlretrieve(DATA_URL, path)
    df = pd.read_csv(path, parse_dates=["date"]).rename(columns={"Name": "ticker"})
    if tickers:
        df = df[df.ticker.isin(tickers)]
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return adjust_for_splits(df)


def adjust_for_splits(df: pd.DataFrame, max_move: float = 0.35) -> pd.DataFrame:
    """The source prices are not split-adjusted (e.g. a 2:1 split shows as a -50% day).

    Treat any overnight gap beyond +/-35% as a corporate action and back-adjust
    earlier prices so returns stay continuous. Volume is scaled the opposite way.
    """
    parts = []
    for _, g in df.groupby("ticker", sort=False):
        g = g.copy()
        ratio = g["open"] / g["close"].shift(1)
        is_split = (ratio < 1 - max_move) | (ratio > 1 + max_move)
        step = ratio.where(is_split, 1.0).fillna(1.0)
        # factor for each row = product of split ratios that happen AFTER it
        factor = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        for col in ("open", "high", "low", "close"):
            g[col] = g[col] * factor
        g["volume"] = g["volume"] / factor
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
