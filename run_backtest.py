"""Walk-forward backtest of rule-based and ML trading signals on S&P 500 stocks.

Usage:  python run_backtest.py
Outputs: reports/metrics.json, reports/equity_curves.png, reports/feature_importance.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.backtest import performance, run_backtest
from src.data import load_prices
from src.signals import FEATURES, add_features, rsi_reversion_signal, sma_crossover_signal

REPORTS = Path(__file__).resolve().parent / "reports"
TEST_START = pd.Timestamp("2015-01-01")
TOP_N = 25          # stocks held by the ML strategy
REBALANCE_EVERY = 5  # trading days
COST_BPS = 5.0


def build_panel() -> pd.DataFrame:
    prices = load_prices()
    counts = prices.groupby("ticker").size()
    keep = counts[counts >= 1200].index  # stocks with (almost) full history
    prices = prices[prices.ticker.isin(keep)]
    parts = []
    for _, g in prices.groupby("ticker"):
        g = add_features(g)
        g["sma_pos"] = sma_crossover_signal(g)
        g["rsi_pos"] = rsi_reversion_signal(g)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def rule_portfolio(panel: pd.DataFrame, pos_col: str) -> pd.Series:
    """Equal-weight across stocks; each stock is in or out per its own signal."""
    daily = []
    for _, g in panel.groupby("ticker"):
        daily.append(run_backtest(g.set_index("date")["ret_1d"], g.set_index("date")[pos_col], COST_BPS))
    return pd.concat(daily, axis=1).mean(axis=1)


def ml_portfolio(panel: pd.DataFrame, cost_bps: float = COST_BPS):
    """Each quarter, train XGBoost on all past data, then hold the top-N predicted stocks weekly."""
    data = panel.dropna(subset=FEATURES + ["fwd_ret_5d"]).copy()
    # Rank target cross-sectionally so the model learns relative, not market, moves
    data["target"] = data.groupby("date")["fwd_ret_5d"].rank(pct=True)
    dates = np.sort(data.date.unique())
    test_dates = dates[dates >= TEST_START]
    quarters = pd.Series(test_dates).dt.to_period("Q").unique()

    preds = []
    model = None
    for q in quarters:
        q_start = q.start_time
        train = data[data.date < q_start - pd.Timedelta(days=8)]  # gap so 5-day labels don't overlap
        model = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.7,
            colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=-1,
        ).fit(train[FEATURES], train["target"])
        test = data[(data.date >= q_start) & (data.date <= q.end_time)]
        preds.append(test.assign(score=model.predict(test[FEATURES])))
    scored = pd.concat(preds)

    # Rebalance every 5 days into the top-N scores
    rebal_dates = test_dates[::REBALANCE_EVERY]
    weights = {}
    for d in rebal_dates:
        day = scored[scored.date == d].nlargest(TOP_N, "score")
        weights[d] = pd.Series(1 / TOP_N, index=day.ticker)
    # Zero-fill on rebalance days first, so stocks we sold are not carried forward
    w = pd.DataFrame(weights).T.fillna(0).reindex(test_dates).ffill().fillna(0)

    rets = panel.pivot(index="date", columns="ticker", values="ret_1d").reindex(test_dates)[w.columns].fillna(0)
    held = w.shift(1).fillna(0)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    daily = (held * rets).sum(axis=1) - turnover * cost_bps / 10_000

    ic = np.nanmean([
        g["score"].corr(g["fwd_ret_5d"], method="spearman") for _, g in scored.groupby("date")
    ])
    return daily, model, float(ic)


def main():
    REPORTS.mkdir(exist_ok=True)
    panel = build_panel()
    print(f"Universe: {panel.ticker.nunique()} stocks, {panel.date.min().date()} to {panel.date.max().date()}")

    test_mask = lambda s: s[s.index >= TEST_START]
    benchmark = test_mask(panel.pivot(index="date", columns="ticker", values="ret_1d").mean(axis=1))
    sma = test_mask(rule_portfolio(panel, "sma_pos"))
    rsi = test_mask(rule_portfolio(panel, "rsi_pos"))
    ml, model, ic = ml_portfolio(panel)
    ml_gross, _, _ = ml_portfolio(panel, cost_bps=0.0)

    strategies = {
        "Equal-weight buy & hold": benchmark,
        "SMA 20/50 crossover": sma,
        "RSI mean reversion": rsi,
        f"XGBoost top-{TOP_N} (weekly)": ml,
    }
    metrics = {name: performance(s) for name, s in strategies.items()}
    metrics["_xgboost_before_costs"] = performance(ml_gross)
    metrics["_xgboost_mean_rank_ic"] = round(ic, 4)
    print(json.dumps(metrics, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, s in strategies.items():
        ax.plot((1 + s.fillna(0)).cumprod(), label=name)
    ax.set_title(f"Out-of-sample growth of $1 (Jan 2015 - Feb 2018, {COST_BPS:.0f} bps costs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "equity_curves.png", dpi=120)

    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    imp.plot.barh(ax=ax, color="#3b6fb6")
    ax.set_title("XGBoost feature importance (last model)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=120)


if __name__ == "__main__":
    main()
