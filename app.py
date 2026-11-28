"""Streamlit app: explore signals and a single-stock backtest.

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.backtest import performance, run_backtest
from src.data import load_prices
from src.signals import add_features, rsi_reversion_signal, sma_crossover_signal

st.set_page_config(page_title="Trading Signal Engine", page_icon="📈", layout="wide")
st.title("Trading Signal Engine")
st.caption("S&P 500 daily prices, Feb 2013 to Feb 2018 (split-adjusted). For research only, not investment advice.")


@st.cache_data
def prices():
    return load_prices()


df = prices()
ticker = st.sidebar.selectbox("Ticker", sorted(df.ticker.unique()), index=sorted(df.ticker.unique()).index("AAPL"))
cost = st.sidebar.slider("Transaction cost (bps)", 0, 30, 5)
rsi_low = st.sidebar.slider("RSI entry level", 10, 45, 30)

g = add_features(df[df.ticker == ticker])
g["SMA crossover"] = sma_crossover_signal(g)
g["RSI reversion"] = rsi_reversion_signal(g, low=rsi_low)
g = g.set_index("date")

st.subheader(f"{ticker} price")
st.line_chart(g[["close"]].assign(SMA20=g.close.rolling(20).mean(), SMA50=g.close.rolling(50).mean()))

curves, rows = {}, {}
curves["Buy & hold"] = g["ret_1d"].fillna(0)
for name in ("SMA crossover", "RSI reversion"):
    curves[name] = run_backtest(g["ret_1d"], g[name], cost)
for name, s in curves.items():
    rows[name] = performance(s)

st.subheader("Strategy equity curves")
st.line_chart(pd.DataFrame({k: (1 + v.fillna(0)).cumprod() for k, v in curves.items()}))
st.subheader("Performance")
st.dataframe(pd.DataFrame(rows).T)
