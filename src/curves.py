"""Futures term structure: curve shape, roll yield, calendar spreads."""
from __future__ import annotations

import numpy as np
import pandas as pd

FLAT_THRESHOLD = 0.0025  # |M2/M1 - 1| below 0.25% -> "Flat"


def live_curve(hist: pd.DataFrame, commodity: str, on=None, max_stale_days: int = 4) -> pd.DataFrame:
    """Curve of contracts quoted on (or just before) `on`, sorted by delivery month."""
    h = hist[hist["commodity"] == commodity]
    if h.empty:
        return h
    on = pd.Timestamp(on) if on is not None else h["date"].max()
    h = h[h["date"] <= on]
    last = h.sort_values("date").groupby("ticker").tail(1)
    last = last[last["date"] >= on - pd.Timedelta(days=max_stale_days)]
    # drop contracts already in (or past) their delivery month
    last = last[last["delivery"] > on - pd.offsets.MonthBegin(1)]
    return last.sort_values("delivery").reset_index(drop=True)


def curve_metrics(curve: pd.DataFrame) -> dict:
    """Shape of one curve: M1, M2, spread, annualised roll yield, 12-month slope."""
    if len(curve) < 2:
        return {}
    f1, f2 = curve.iloc[0], curve.iloc[1]
    years = max((f2["delivery"] - f1["delivery"]).days / 365.25, 1 / 12)
    spread_pct = f2["price"] / f1["price"] - 1
    # contract closest to 12 months after M1
    target = f1["delivery"] + pd.DateOffset(months=12)
    far = curve.iloc[(curve["delivery"] - target).abs().argmin()]
    far_years = max((far["delivery"] - f1["delivery"]).days / 365.25, 1 / 12)
    if spread_pct > FLAT_THRESHOLD:
        shape = "Contango"
    elif spread_pct < -FLAT_THRESHOLD:
        shape = "Backwardation"
    else:
        shape = "Flat"
    return {
        "m1": f1["price"], "m2": f2["price"],
        "m1_ticker": f1["ticker"], "m2_ticker": f2["ticker"],
        "m1_m2_spread": f1["price"] - f2["price"],
        "m1_m2_pct": spread_pct,
        # positive roll yield = backwardation (a long position gains as contracts roll up)
        "roll_yield_ann": -np.log(f2["price"] / f1["price"]) / years,
        "slope_12m": far["price"] / f1["price"] - 1,
        "slope_12m_ann": np.log(far["price"] / f1["price"]) / far_years,
        "shape": shape,
        "n_contracts": len(curve),
    }


def structure_table(hist: pd.DataFrame, commodities: list[str]) -> pd.DataFrame:
    rows = []
    for name in commodities:
        m = curve_metrics(live_curve(hist, name))
        if m:
            rows.append({"commodity": name, **m})
    return pd.DataFrame(rows).set_index("commodity") if rows else pd.DataFrame()


def calendar_spread_history(hist: pd.DataFrame, commodity: str, near: str, far: str) -> pd.Series:
    """Price difference near - far between two given contracts over time."""
    h = hist[hist["commodity"] == commodity].pivot_table(index="date", columns="ticker", values="price")
    if near not in h or far not in h:
        return pd.Series(dtype=float)
    return (h[near] - h[far]).dropna()


def rolling_m1_m2(hist: pd.DataFrame, commodity: str) -> pd.DataFrame:
    """Daily M1-M2 spread using whichever two contracts were the nearest on each day."""
    h = hist[hist["commodity"] == commodity]
    rows = []
    for d, g in h.groupby("date"):
        g = g[g["delivery"] > d - pd.offsets.MonthBegin(1)].sort_values("delivery")
        if len(g) >= 2:
            p1, p2 = g["price"].iloc[0], g["price"].iloc[1]
            rows.append({"date": d, "spread": p1 - p2, "spread_pct": p2 / p1 - 1})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def front_contract_moves(hist: pd.DataFrame, commodities: list[str]) -> pd.DataFrame:
    """1-day and 1-week moves measured on the same (front) contract.

    Continuous front-month series jump when they roll from one contract to the
    next; measuring short-term moves on a single contract removes that artefact.
    """
    rows = {}
    for name in commodities:
        cv = live_curve(hist, name)
        if cv.empty:
            continue
        t = cv.iloc[0]["ticker"]
        s = hist[hist["ticker"] == t].set_index("date")["price"].sort_index()
        if len(s) < 2:
            continue
        rows[name] = {"last": s.iloc[-1], "1D": s.iloc[-1] / s.iloc[-2] - 1,
                      "1W": s.iloc[-1] / s.iloc[-6] - 1 if len(s) >= 6 else float("nan"),
                      "front": t.split(".")[0]}
    return pd.DataFrame.from_dict(rows, orient="index")
