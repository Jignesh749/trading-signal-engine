# Trading Signal Engine: Rule-Based vs. Machine-Learning Signals

A walk-forward backtesting engine that tests whether technical signals, and an XGBoost model trained on them, can beat a simple buy-and-hold portfolio of S&P 500 stocks after transaction costs.

**Short answer: on this data, they can't.** This README explains why. Knowing where a strategy fails is a big part of quantitative research.

![Equity curves](reports/equity_curves.png)

## Data

Daily open, high, low, close and volume for **476 S&P 500 stocks** from Feb 2013 to Feb 2018 (~600k rows). `run_backtest.py` downloads it automatically.

The raw prices are **not split-adjusted**, so a 2-for-1 split looks like a 50% crash. `src/data.py` detects these gaps and back-adjusts history. Without this, the backtest reported a fake −98% drawdown; a unit test now guards it.

## Strategies

| Strategy | Logic |
|---|---|
| Equal-weight buy & hold | Benchmark: own every stock equally |
| SMA 20/50 crossover | Per stock: long when the 20-day average is above the 50-day average |
| RSI mean reversion | Per stock: buy when 14-day RSI < 30, sell when it recovers above 55 |
| **XGBoost top-25** | Each week, buy the 25 stocks the model ranks highest for the next 5 days |

**ML setup**
- 11 features per stock: momentum (5/10/20/60 days), moving-average ratios, distance from the 200-day average, volatility, RSI, volume z-score, daily range.
- The target is the stock's *cross-sectional rank* of its next-5-day return, so the model learns which stocks beat their peers rather than the market's direction.
- **Walk-forward training:** retrained every quarter on all past data only, with an 8-day gap so overlapping 5-day labels cannot leak.
- All strategies trade at the next day's price and pay **5 bps per trade**.

## Results (out-of-sample, Jan 2015 – Feb 2018)

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| **Equal-weight buy & hold** | **31.6%** | **9.3%** | 13.0% | **0.74** | −16.1% |
| SMA 20/50 crossover | 13.7% | 4.2% | 7.0% | 0.63 | −6.9% |
| RSI mean reversion | 9.0% | 2.8% | 4.8% | 0.61 | **−4.6%** |
| XGBoost top-25 (after costs) | 8.1% | 2.5% | 18.5% | 0.23 | −39.4% |
| XGBoost top-25 (before costs) | 19.5% | 6.0% | 18.5% | 0.41 | −37.9% |

## What I learned

1. **Buy & hold won.** 2015–2018 was a steady bull market, and timing strategies spend time out of the market.
2. **Rule-based signals cut risk, not return.** RSI reversion had less than a third of the benchmark's drawdown. That's useful for a risk-averse investor, even though its total return was lower.
3. **The ML signal was too weak to survive costs.** Mean rank information coefficient (IC) was only **0.004**, essentially no predictive power from price-only features. Weekly rebalancing then cost more than half the gross return.
4. **Data cleaning mattered more than the model.** Unadjusted splits produced spectacular but fake results until I fixed them.

**Next steps I'd try:** fundamental and sentiment features, monthly rebalancing to cut turnover, a volatility-targeted position size, and a market-regime filter.

## Interactive app

```bash
streamlit run app.py
```

Pick any ticker, change the transaction cost and RSI level, and compare equity curves and metrics.

## Run it yourself

```bash
pip install -r requirements.txt
python run_backtest.py   # ~30 seconds; writes reports/
pytest -q
streamlit run app.py
```

## Project structure

```
├── src/
│   ├── data.py       # download + split adjustment
│   ├── signals.py    # features, RSI, SMA and RSI signals (no look-ahead)
│   └── backtest.py   # cost-aware backtest + performance metrics
├── run_backtest.py   # walk-forward ML + comparison of all strategies
├── app.py            # Streamlit explorer
├── tests/            # look-ahead, split-adjustment and cost tests
└── reports/          # metrics.json, equity curves, feature importance
```

## Tech stack

Python · pandas · NumPy · XGBoost · Matplotlib · Streamlit · pytest

*For research and education only. Not investment advice.*

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
