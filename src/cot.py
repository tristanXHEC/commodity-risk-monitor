"""Commitments of Traders analytics (CFTC disaggregated report).

Trader categories:
- Managed money: hedge funds and CTAs, i.e. speculative positioning.
- Producer / merchant / processor / user: physical players hedging (traders, miners, farmers...).
- Swap dealers: banks intermediating OTC swaps.

COT index = where the current managed-money net position sits within its
range over the look-back window (0 = most short, 100 = most long). Readings
above 90 or below 10 are classic "crowded trade" warnings.
"""
from __future__ import annotations

import pandas as pd

CROWDED_HIGH, CROWDED_LOW = 90, 10


def enrich(cot: pd.DataFrame, lookback_weeks: int = 156) -> pd.DataFrame:
    df = cot.copy()
    df["mm_net"] = df["mm_long"] - df["mm_short"]
    df["prod_net"] = df["prod_long"] - df["prod_short"]
    df["swap_net"] = df["swap_long"] - df["swap_short"]
    df["mm_net_pct_oi"] = df["mm_net"] / df["open_interest"]
    g = df.groupby("commodity")["mm_net"]
    lo = g.transform(lambda s: s.rolling(lookback_weeks, min_periods=52).min())
    hi = g.transform(lambda s: s.rolling(lookback_weeks, min_periods=52).max())
    df["cot_index"] = 100 * (df["mm_net"] - lo) / (hi - lo)
    df["mm_net_chg_1w"] = g.diff()
    df["mm_net_chg_4w"] = g.diff(4)
    return df


def positioning_label(idx: float) -> str:
    if pd.isna(idx):
        return "n/a"
    if idx >= CROWDED_HIGH:
        return "Crowded long"
    if idx <= CROWDED_LOW:
        return "Crowded short"
    if idx >= 65:
        return "Long"
    if idx <= 35:
        return "Short"
    return "Neutral"


def latest_table(cot_enriched: pd.DataFrame) -> pd.DataFrame:
    last = cot_enriched.sort_values("date").groupby("commodity").tail(1).set_index("commodity")
    out = last[["date", "open_interest", "mm_net", "mm_net_pct_oi", "mm_net_chg_1w",
                "mm_net_chg_4w", "cot_index", "prod_net"]].copy()
    out["positioning"] = out["cot_index"].map(positioning_label)
    return out.sort_values("cot_index", ascending=False)
