"""Does speculative positioning predict prices? Weekly COT backtests.

Timing (no look-ahead): positions are measured on Tuesday and published on
Friday afternoon. A trade is executed at the close of the first trading day
after publication (usually Monday) and held until the next execution date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 52


def execution_prices(price: pd.Series, report_dates: pd.Series) -> pd.Series:
    """Price at the first close strictly after report date + 3 days (Friday release)."""
    price = price.dropna()
    idx = price.index.searchsorted(pd.to_datetime(report_dates) + pd.Timedelta(days=3), side="right")
    valid = idx < len(price)
    out = pd.Series(np.nan, index=pd.to_datetime(report_dates))
    out[valid] = price.iloc[idx[valid]].values
    return out


STRATEGIES = {
    "Contrarian at extremes": "Short when funds are crowded long (COT index above the upper band), "
                              "long when crowded short, flat otherwise.",
    "Contrarian (scaled)": "Position proportional to (50 - COT index) / 50: the more crowded, the bigger the fade.",
    "Follow the funds": "Long when managed money is net long, short when net short.",
    "Positioning momentum": "Long when funds added to their net position over the last k weeks, short when they cut.",
}


def positions(cot_c: pd.DataFrame, strategy: str, upper: float = 80, lower: float = 20,
              k: int = 4) -> pd.Series:
    idx, net = cot_c["cot_index"], cot_c["mm_net"]
    if strategy == "Contrarian at extremes":
        pos = np.where(idx >= upper, -1.0, np.where(idx <= lower, 1.0, 0.0))
    elif strategy == "Contrarian (scaled)":
        pos = ((50 - idx) / 50).clip(-1, 1)
    elif strategy == "Follow the funds":
        pos = np.sign(net)
    elif strategy == "Positioning momentum":
        pos = np.sign(net.diff(k))
    else:
        raise ValueError(strategy)
    return pd.Series(pos, index=cot_c.index).fillna(0.0)


def run(price: pd.Series, cot_c: pd.DataFrame, strategy: str, cost_bps: float = 5, **params) -> pd.DataFrame:
    """Weekly backtest for one commodity. cot_c: enriched COT rows of that commodity."""
    cot_c = cot_c.dropna(subset=["cot_index"]).sort_values("date").reset_index(drop=True)
    px = execution_prices(price, cot_c["date"])
    df = pd.DataFrame({"date": cot_c["date"].values, "price": px.values,
                       "cot_index": cot_c["cot_index"].values,
                       "position": positions(cot_c, strategy, **params).values}).dropna(subset=["price"])
    df["asset_ret"] = df["price"].pct_change().shift(-1)          # return over the holding week
    turnover = df["position"].diff().abs().fillna(df["position"].abs())
    df["strategy_ret"] = df["position"] * df["asset_ret"] - turnover * cost_bps / 1e4
    df = df.dropna(subset=["asset_ret"]).set_index("date")
    df["strategy_equity"] = (1 + df["strategy_ret"]).cumprod()
    df["buy_hold_equity"] = (1 + df["asset_ret"]).cumprod()
    return df


def stats(returns: pd.Series, positions_: pd.Series | None = None) -> dict:
    r = returns.dropna()
    if r.empty:
        return {}
    equity = (1 + r).cumprod()
    years = len(r) / WEEKS_PER_YEAR
    vol = r.std() * np.sqrt(WEEKS_PER_YEAR)
    out = {
        "Total return": equity.iloc[-1] - 1,
        "CAGR": equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "Volatility": vol,
        "Sharpe": r.mean() * WEEKS_PER_YEAR / vol if vol > 0 else np.nan,
        "Max drawdown": (equity / equity.cummax() - 1).min(),
    }
    if positions_ is not None:
        active = positions_.reindex(r.index) != 0
        out["Hit rate"] = (r[active] > 0).mean() if active.any() else np.nan
        out["Time in market"] = active.mean()
        out["Trades"] = int((positions_.diff().fillna(0) != 0).sum())
    return out


def predictive_power(price: pd.Series, cot_c: pd.DataFrame, horizons=(1, 4, 12)) -> dict:
    """Rank correlation between the COT index and forward returns, plus quintile averages."""
    cot_c = cot_c.dropna(subset=["cot_index"]).sort_values("date")
    px = execution_prices(price, cot_c["date"]).values
    df = pd.DataFrame({"cot_index": cot_c["cot_index"].values, "price": px}).dropna()
    ic, quint = {}, {}
    for h in horizons:
        fwd = df["price"].shift(-h) / df["price"] - 1
        ok = fwd.notna()
        ic[f"{h}w"] = df.loc[ok, "cot_index"].corr(fwd[ok], method="spearman")
        q = pd.qcut(df.loc[ok, "cot_index"], 5, labels=["Q1 (short)", "Q2", "Q3", "Q4", "Q5 (long)"],
                    duplicates="drop")
        quint[f"{h}w"] = fwd[ok].groupby(q, observed=True).mean()
    return {"ic": pd.Series(ic), "quintiles": pd.DataFrame(quint)}


def scan(prices: pd.DataFrame, cot_enriched: pd.DataFrame, strategy: str, cost_bps: float = 5,
         **params) -> pd.DataFrame:
    """Run one strategy on every commodity: league table vs buy-and-hold."""
    rows = []
    for name, cot_c in cot_enriched.groupby("commodity"):
        if name not in prices:
            continue
        bt = run(prices[name], cot_c, strategy, cost_bps, **params)
        if len(bt) < 52:
            continue
        s, b = stats(bt["strategy_ret"], bt["position"]), stats(bt["asset_ret"])
        rows.append({"commodity": name, "Sharpe": s["Sharpe"], "CAGR": s["CAGR"],
                     "Max drawdown": s["Max drawdown"], "Hit rate": s["Hit rate"],
                     "Buy & hold Sharpe": b["Sharpe"], "Excess Sharpe": s["Sharpe"] - b["Sharpe"],
                     "Since": bt.index[0].year})
    return pd.DataFrame(rows).set_index("commodity").sort_values("Sharpe", ascending=False)


def portfolio(prices: pd.DataFrame, cot_enriched: pd.DataFrame, strategy: str, cost_bps: float = 5,
              **params) -> pd.DataFrame:
    """Equal-weight portfolio of the strategy across all commodities."""
    rets = {}
    for name, cot_c in cot_enriched.groupby("commodity"):
        if name in prices:
            rets[name] = run(prices[name], cot_c, strategy, cost_bps, **params)["strategy_ret"]
    df = pd.DataFrame(rets)
    # align weekly dates that differ by a day across markets
    df = df.groupby(df.index.to_period("W")).mean()
    df.index = df.index.to_timestamp()
    port = df.mean(axis=1, skipna=True)
    return pd.DataFrame({"ret": port, "equity": (1 + port).cumprod()})
