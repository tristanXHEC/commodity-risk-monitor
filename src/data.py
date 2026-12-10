"""Data access: Yahoo Finance (futures prices) and CFTC (Commitments of Traders).

All sources are public and free:
- Yahoo Finance via yfinance: front-month continuous series (e.g. CL=F) and
  individual contracts (e.g. CLF27.NYM) to build futures curves.
- CFTC Public Reporting Environment (Socrata API): Disaggregated
  Commitments of Traders, futures only, weekly since 2006.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from .universe import AUX_TICKERS, MONTH_CODES, UNIVERSE, Commodity

COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"


# ------------------------------------------------------------------ prices
def _download_close(tickers: list[str], **kwargs) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, progress=False, auto_adjust=False, threads=True, **kwargs)
    if raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.dropna(how="all")


def continuous_prices(years: int = 15) -> pd.DataFrame:
    """Front-month continuous closes; columns = commodity names (+ aux tickers)."""
    mapping = {c.continuous: c.name for c in UNIVERSE}
    mapping.update({t: n for n, t in AUX_TICKERS.items()})
    close = _download_close(list(mapping), period=f"{years}y")
    if close.empty:
        raise ConnectionError("No price data returned by Yahoo Finance")
    close = close.rename(columns=mapping)
    # WTI settled at -37 USD on 20 Apr 2020: non-positive prices break returns and logs
    close = close.where(close > 0)
    return close.ffill(limit=5)


def contract_tickers(c: Commodity, n_months: int = 24, today: date | None = None) -> list[tuple[str, date]]:
    """Candidate contracts for the next `n_months` calendar months: (ticker, delivery month)."""
    today = today or date.today()
    out = []
    for k in range(n_months + 1):
        m = (today.month - 1 + k) % 12 + 1
        y = today.year + (today.month - 1 + k) // 12
        code = MONTH_CODES[m - 1]
        if code in c.months:
            out.append((c.contract(code, y), date(y, m, 1)))
    return out


def curve_history(commodities: list[Commodity], n_months: int = 24, period: str = "6mo") -> pd.DataFrame:
    """Daily closes of every live contract (long format).

    Columns: date, commodity, ticker, delivery (first day of delivery month), price.
    Contracts that stopped trading (expired) are dropped from the latest curve
    but kept in history.
    """
    meta = {}
    for c in commodities:
        for t, d in contract_tickers(c, n_months):
            meta[t] = (c.name, d)
    close = _download_close(list(meta), period=period)
    if close.empty:
        return pd.DataFrame(columns=["date", "commodity", "ticker", "delivery", "price"])
    close = close.copy()
    long = close.reset_index().melt(id_vars=close.index.name or "Date", var_name="ticker", value_name="price")
    long = long.rename(columns={close.index.name or "Date": "date"}).dropna(subset=["price"])
    long["commodity"] = long["ticker"].map(lambda t: meta[t][0])
    long["delivery"] = pd.to_datetime(long["ticker"].map(lambda t: meta[t][1]))
    return long[["date", "commodity", "ticker", "delivery", "price"]].sort_values(["commodity", "date", "delivery"])


# ------------------------------------------------------------------ COT
COT_FIELDS = {
    "report_date_as_yyyy_mm_dd": "date",
    "cftc_contract_market_code": "code",
    "open_interest_all": "open_interest",
    "m_money_positions_long_all": "mm_long",
    "m_money_positions_short_all": "mm_short",
    "prod_merc_positions_long": "prod_long",
    "prod_merc_positions_short": "prod_short",
    "swap_positions_long_all": "swap_long",
    "swap__positions_short_all": "swap_short",
}


def fetch_cot(since: str = "2010-01-01", timeout: int = 60) -> pd.DataFrame:
    """Disaggregated COT (futures only) for the whole universe, one row per week and market."""
    codes = [c.cftc_code for c in UNIVERSE if c.cftc_code]
    params = {
        "$select": ",".join(COT_FIELDS),
        "$where": f"cftc_contract_market_code in ({','.join(repr(x) for x in codes)}) "
                  f"AND report_date_as_yyyy_mm_dd >= '{since}'",
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": "50000",
    }
    url = f"{COT_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                timeout=timeout) as r:
        rows = json.load(r)
    df = pd.DataFrame(rows).rename(columns=COT_FIELDS)
    if df.empty:
        raise ConnectionError("No COT data returned by the CFTC")
    df["date"] = pd.to_datetime(df["date"])
    num = [v for v in COT_FIELDS.values() if v not in ("date", "code")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    code_to_name = {c.cftc_code: c.name for c in UNIVERSE if c.cftc_code}
    df["commodity"] = df["code"].map(code_to_name)
    return df.drop(columns="code").sort_values(["commodity", "date"]).reset_index(drop=True)
