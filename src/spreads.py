"""Inter-commodity spreads and ratios watched by trading desks."""
from __future__ import annotations

import pandas as pd

BBL_GAL = 42  # gallons per barrel


def crack_321(p: pd.DataFrame) -> pd.Series:
    """3-2-1 crack spread (USD/bbl): 2 bbl gasoline + 1 bbl diesel - 3 bbl crude, per bbl of crude.

    Proxy for US refining margins (RBOB and ULSD quoted in USD/gal).
    """
    return (2 * p["RBOB gasoline"] * BBL_GAL + p["ULSD (diesel)"] * BBL_GAL - 3 * p["WTI crude"]) / 3


def gasoline_crack(p: pd.DataFrame) -> pd.Series:
    return p["RBOB gasoline"] * BBL_GAL - p["WTI crude"]


def diesel_crack(p: pd.DataFrame) -> pd.Series:
    return p["ULSD (diesel)"] * BBL_GAL - p["WTI crude"]


def brent_wti(p: pd.DataFrame) -> pd.Series:
    """Transatlantic crude arbitrage (USD/bbl)."""
    return p["Brent crude"] - p["WTI crude"]


def soybean_crush(p: pd.DataFrame) -> pd.Series:
    """Board crush (USD/bu): value of meal + oil from one bushel minus the bean.

    1 bu of soybeans (60 lb) yields ~44 lb of meal (0.022 short ton) and ~11 lb of oil.
    Meal in USD/short ton, oil in USc/lb, beans in USc/bu.
    """
    return p["Soybean meal"] * 0.022 + p["Soybean oil"] * 0.11 - p["Soybeans"] / 100


def gold_silver(p: pd.DataFrame) -> pd.Series:
    return p["Gold"] / p["Silver"]


def soy_corn(p: pd.DataFrame) -> pd.Series:
    """Ratio driving US farmers' planting decision (>2.4 tends to favour soybeans)."""
    return p["Soybeans"] / p["Corn"]


def gold_copper(p: pd.DataFrame) -> pd.Series:
    """Fear vs growth gauge: rises when markets favour safety over industrial demand."""
    return p["Gold"] / (p["Copper"] * 100)


def oil_gas(p: pd.DataFrame) -> pd.Series:
    """WTI / Henry Hub ratio (energy-equivalent parity is ~6)."""
    return p["WTI crude"] / p["Natural gas"]


SPREADS = {
    "3-2-1 crack spread (USD/bbl)": crack_321,
    "Gasoline crack (USD/bbl)": gasoline_crack,
    "Diesel crack (USD/bbl)": diesel_crack,
    "Brent - WTI (USD/bbl)": brent_wti,
    "Soybean crush (USD/bu)": soybean_crush,
    "Gold / silver ratio": gold_silver,
    "Soybean / corn ratio": soy_corn,
    "Gold / copper ratio": gold_copper,
    "Oil / gas ratio": oil_gas,
}


def zscore(s: pd.Series, window: int = 252) -> pd.Series:
    return (s - s.rolling(window).mean()) / s.rolling(window).std()


def spread_table(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, f in SPREADS.items():
        try:
            s = f(prices).dropna()
        except KeyError:
            continue
        if len(s) < 260:
            continue
        last = s.iloc[-1]
        rows.append({
            "spread": name, "last": last,
            "1M change": last - s.iloc[-22],
            "1Y mean": s.tail(252).mean(),
            "z-score 1Y": zscore(s).iloc[-1],
            "5Y percentile": (s.tail(1260) < last).mean(),
        })
    return pd.DataFrame(rows).set_index("spread")
