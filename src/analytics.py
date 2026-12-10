"""Performance, volatility and correlation analytics on continuous futures."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def performance_table(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.ffill()
    last = p.iloc[-1]
    ytd_base = p[p.index.year < p.index[-1].year].iloc[-1] if (p.index.year < p.index[-1].year).any() else p.iloc[0]

    def back(n):
        return p.iloc[-1 - n] if len(p) > n else p.iloc[0]

    return pd.DataFrame({
        "last": last,
        "1D": last / back(1) - 1, "1W": last / back(5) - 1, "1M": last / back(21) - 1,
        "3M": last / back(63) - 1, "YTD": last / ytd_base - 1, "1Y": last / back(252) - 1,
        "vs 52w high": last / p.tail(252).max() - 1,
        "vs 52w low": last / p.tail(252).min() - 1,
    })


def realized_vol(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    return np.log(prices).diff().rolling(window).std() * np.sqrt(TRADING_DAYS)


def vol_table(prices: pd.DataFrame) -> pd.DataFrame:
    r = np.log(prices).diff()
    v1m = r.rolling(21).std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame({
        "vol 1M": v1m.iloc[-1],
        "vol 3M": r.tail(63).std() * np.sqrt(TRADING_DAYS),
        "vol 1Y": r.tail(252).std() * np.sqrt(TRADING_DAYS),
        # where today's 1M vol sits in its 5-year distribution
        "vol percentile 5Y": v1m.tail(1260).rank(pct=True).iloc[-1],
    })


def vol_cone(s: pd.Series, windows=(10, 21, 63, 126, 252)) -> pd.DataFrame:
    """Distribution of realised vol by window: compare today's vol to its own history."""
    r = np.log(s.dropna()).diff()
    rows = []
    for w in windows:
        v = (r.rolling(w).std() * np.sqrt(TRADING_DAYS)).dropna()
        rows.append({"window": w, "min": v.min(), "p25": v.quantile(.25), "median": v.median(),
                     "p75": v.quantile(.75), "max": v.max(), "current": v.iloc[-1]})
    return pd.DataFrame(rows).set_index("window")


def correlation(prices: pd.DataFrame, days: int = 252) -> pd.DataFrame:
    """Correlation of weekly returns (more robust than daily to settlement-time differences)."""
    w = prices.tail(days).resample("W-FRI").last().pct_change().dropna(how="all")
    return w.corr()


def drawdown(s: pd.Series) -> pd.Series:
    return s / s.cummax() - 1
