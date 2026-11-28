"""Technical features and rule-based signals. All values use data up to day t only."""
import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker features. Expects one ticker sorted by date."""
    g = g.copy()
    c = g["close"]
    g["ret_1d"] = c.pct_change()
    for n in (5, 10, 20, 60):
        g[f"mom_{n}"] = c.pct_change(n)
    g["sma_ratio_20_50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    g["price_vs_sma200"] = c / c.rolling(200).mean() - 1
    g["vol_20"] = g["ret_1d"].rolling(20).std()
    g["rsi_14"] = rsi(c)
    g["volume_z"] = (g["volume"] - g["volume"].rolling(20).mean()) / g["volume"].rolling(20).std()
    g["range_pct"] = (g["high"] - g["low"]) / c
    # Target: next 5-day return (used only for training, never as a feature)
    g["fwd_ret_5d"] = c.shift(-5) / c - 1
    return g


FEATURES = [
    "ret_1d", "mom_5", "mom_10", "mom_20", "mom_60", "sma_ratio_20_50",
    "price_vs_sma200", "vol_20", "rsi_14", "volume_z", "range_pct",
]


def sma_crossover_signal(g: pd.DataFrame) -> pd.Series:
    """Long when the 20-day average is above the 50-day average."""
    return (g["sma_ratio_20_50"] > 0).astype(float)


def rsi_reversion_signal(g: pd.DataFrame, low: float = 30, high: float = 55) -> pd.Series:
    """Enter long when RSI < low, exit when RSI > high."""
    pos, out = 0.0, []
    for v in g["rsi_14"]:
        if pos == 0 and v < low:
            pos = 1.0
        elif pos == 1 and v > high:
            pos = 0.0
        out.append(pos)
    return pd.Series(out, index=g.index)
