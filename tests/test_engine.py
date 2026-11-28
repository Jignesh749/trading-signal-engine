import numpy as np
import pandas as pd

from src.backtest import performance, run_backtest
from src.data import adjust_for_splits
from src.signals import add_features, rsi


def _prices(n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=n), "ticker": "TEST",
        "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
        "volume": rng.integers(1e5, 1e6, n),
    })


def test_split_adjustment_removes_fake_crash():
    df = _prices()
    df.loc[150:, ["open", "high", "low", "close"]] /= 2  # simulate a 2:1 split
    adj = adjust_for_splits(df)
    assert adj["close"].pct_change().abs().max() < 0.1


def test_rsi_bounds():
    r = rsi(_prices()["close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_features_do_not_use_future_data():
    df = _prices()
    full = add_features(df)
    cut = add_features(df.iloc[:200])
    cols = ["mom_20", "rsi_14", "sma_ratio_20_50"]
    pd.testing.assert_frame_equal(full.loc[:199, cols], cut[cols])


def test_backtest_charges_costs_and_lags_positions():
    rets = pd.Series([0.01] * 10)
    pos = pd.Series([1.0] * 10)
    daily = run_backtest(rets, pos, cost_bps=10)
    assert daily.iloc[0] == 0          # position only active from day 2
    assert daily.iloc[1] < 0.01        # entry cost charged
    assert performance(daily)["total_return_pct"] > 0
