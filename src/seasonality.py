"""Seasonal patterns: average monthly returns and the typical path through the year."""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_returns(s: pd.Series) -> pd.DataFrame:
    """Year x month table of monthly returns."""
    m = s.dropna().resample("ME").last().pct_change().dropna()
    df = pd.DataFrame({"year": m.index.year, "month": m.index.month, "ret": m.values})
    table = df.pivot(index="year", columns="month", values="ret")
    table.columns = [MONTHS[c - 1] for c in table.columns]
    return table


def seasonal_stats(s: pd.Series, exclude_current_year: bool = True) -> pd.DataFrame:
    t = monthly_returns(s)
    if exclude_current_year and len(t) > 1:
        t = t.iloc[:-1] if t.index[-1] == s.index[-1].year else t
    return pd.DataFrame({
        "avg": t.mean(), "median": t.median(),
        "hit_rate": (t > 0).sum() / t.notna().sum(),
        "n_years": t.notna().sum(),
    }).reindex(MONTHS)


def seasonal_path(s: pd.Series, years: int = 10) -> pd.DataFrame:
    """Average cumulative return by trading-day-of-year (past years) vs the current year."""
    s = s.dropna()
    cur_year = s.index[-1].year
    paths = {}
    for y in range(cur_year - years, cur_year + 1):
        x = s[s.index.year == y]
        if len(x) < 20:
            continue
        r = np.log(x / x.iloc[0]).reset_index(drop=True)
        paths[y] = r
    df = pd.DataFrame(paths)
    past = df.drop(columns=[cur_year], errors="ignore")
    past = past[past.notna().sum(axis=1) >= max(2, past.shape[1] // 2)]  # enough years per day
    out = pd.DataFrame({
        "average": np.exp(past.mean(axis=1)) - 1,
        "p25": np.exp(past.quantile(0.25, axis=1)) - 1,
        "p75": np.exp(past.quantile(0.75, axis=1)) - 1,
    })
    if cur_year in df:
        out[str(cur_year)] = (np.exp(df[cur_year]) - 1).reindex(out.index)
    out.index.name = "trading_day"
    return out
