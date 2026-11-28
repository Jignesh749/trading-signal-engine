"""Vectorised long-only backtest with transaction costs."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def run_backtest(returns: pd.Series, position: pd.Series, cost_bps: float = 5.0) -> pd.Series:
    """Daily strategy returns. Position decided at close of day t is held on day t+1."""
    pos = position.shift(1).fillna(0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * returns - turnover * cost_bps / 10_000


def performance(daily: pd.Series) -> dict:
    daily = daily.dropna()
    equity = (1 + daily).cumprod()
    years = len(daily) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else 0.0
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    sharpe = daily.mean() / daily.std() * np.sqrt(TRADING_DAYS) if daily.std() > 0 else 0.0
    drawdown = (equity / equity.cummax() - 1).min()
    return {
        "total_return_pct": round(100 * (equity.iloc[-1] - 1), 1),
        "cagr_pct": round(100 * cagr, 1),
        "volatility_pct": round(100 * vol, 1),
        "sharpe": round(float(sharpe), 2),
        "max_drawdown_pct": round(100 * drawdown, 1),
    }
