"""Market data: commodity futures prices.

Prices are downloaded from Yahoo Finance (front-month futures) with yfinance.
If the download fails (no internet, ticker change...), a reproducible synthetic
price history is generated so the app always runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Each commodity: Yahoo ticker, quote unit, deal unit, and the factor that
# converts one quoted price into a price per deal unit.
#   e.g. wheat is quoted in US cents per bushel, but physical cargoes are
#   traded in metric tonnes: 1 t of wheat = 36.744 bushels -> factor 36.744/100
COMMODITIES: dict[str, dict] = {
    "Brent":     {"ticker": "BZ=F",  "quote": "USD/bbl", "deal_unit": "bbl", "factor": 1.0,            "s0": 72,   "vol": 0.32},
    "WTI":       {"ticker": "CL=F",  "quote": "USD/bbl", "deal_unit": "bbl", "factor": 1.0,            "s0": 68,   "vol": 0.34},
    "Copper":    {"ticker": "HG=F",  "quote": "USD/lb",  "deal_unit": "t",   "factor": 2204.62,        "s0": 4.4,  "vol": 0.22},
    "Aluminium": {"ticker": "ALI=F", "quote": "USD/t",   "deal_unit": "t",   "factor": 1.0,            "s0": 2500, "vol": 0.20},
    "Wheat":     {"ticker": "ZW=F",  "quote": "USc/bu",  "deal_unit": "t",   "factor": 36.744 / 100,   "s0": 560,  "vol": 0.30},
    "Corn":      {"ticker": "ZC=F",  "quote": "USc/bu",  "deal_unit": "t",   "factor": 39.368 / 100,   "s0": 440,  "vol": 0.25},
    "Soybeans":  {"ticker": "ZS=F",  "quote": "USc/bu",  "deal_unit": "t",   "factor": 36.744 / 100,   "s0": 1050, "vol": 0.20},
    "Gold":      {"ticker": "GC=F",  "quote": "USD/oz",  "deal_unit": "oz",  "factor": 1.0,            "s0": 2600, "vol": 0.15},
}


def synthetic_prices(start: str, end: str, seed: int = 42) -> pd.DataFrame:
    """Correlated geometric Brownian motion — fallback when no market data."""
    dates = pd.bdate_range(start, end)
    names = list(COMMODITIES)
    n, k = len(dates), len(names)

    # Simple correlation structure: energy together, metals together, grains together
    groups = {"Brent": 0, "WTI": 0, "Copper": 1, "Aluminium": 1, "Wheat": 2, "Corn": 2, "Soybeans": 2, "Gold": 3}
    corr = np.full((k, k), 0.15)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                corr[i, j] = 1.0
            elif groups[a] == groups[b]:
                corr[i, j] = 0.75
    chol = np.linalg.cholesky(corr)

    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n, k)) @ chol.T
    vols = np.array([COMMODITIES[c]["vol"] for c in names])
    dt = 1 / 252
    log_ret = -0.5 * vols**2 * dt + vols * np.sqrt(dt) * shocks
    log_ret[0] = 0
    s0 = np.array([COMMODITIES[c]["s0"] for c in names])
    paths = s0 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(paths, index=dates, columns=names)


def download_prices(start: str, end: str) -> pd.DataFrame:
    """Front-month futures close prices from Yahoo Finance (quoted units)."""
    import yfinance as yf

    tickers = {v["ticker"]: k for k, v in COMMODITIES.items()}
    raw = yf.download(list(tickers), start=start, end=end, progress=False, auto_adjust=False)
    close = raw["Close"].rename(columns=tickers)
    close = close[list(COMMODITIES)].ffill().dropna(how="all")
    if close.empty or close.isna().all().any():
        raise ValueError("Incomplete market data")
    return close.bfill()


def get_prices(start: str, end: str, source: str = "auto") -> tuple[pd.DataFrame, str]:
    """Return (prices in quoted units, label of the data source used)."""
    if source in ("auto", "yahoo"):
        try:
            return download_prices(start, end), "Yahoo Finance (front-month futures)"
        except Exception:
            if source == "yahoo":
                raise
    return synthetic_prices(start, end), "Synthetic data (simulated, seed 42)"


def to_deal_units(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert quoted prices (USc/bu, USD/lb...) into USD per deal unit (t, bbl, oz)."""
    factors = pd.Series({c: COMMODITIES[c]["factor"] for c in prices.columns})
    return prices * factors
