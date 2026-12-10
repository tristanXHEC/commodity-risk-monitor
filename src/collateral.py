"""Collateral valuation and margin-call logic for a commodity finance book.

Key concepts
------------
- Market value (MV)   = quantity x price per unit (the cargo / stock pledged).
- Haircut             = discount applied to the collateral for price risk.
                        It sets the maximum loan-to-value: max LTV = 1 - haircut.
- Borrowing base      = MV x (1 - haircut): the most the bank is willing to lend.
- LTV                 = loan / MV.
- Margin call         = when LTV > max LTV, the borrower must post cash (or more
                        goods) to bring the LTV back to its initial level.
"""
from __future__ import annotations

import pandas as pd

WARNING_BUFFER = 0.05  # status "Watch" when LTV is within 5 pts of the max LTV


def book_deals(portfolio: pd.DataFrame, unit_prices: pd.DataFrame) -> pd.DataFrame:
    """Set entry price and loan amount of each deal from the price on its start date."""
    deals = portfolio.copy()
    deals["start_date"] = pd.to_datetime(deals["start_date"])
    entry = []
    for _, d in deals.iterrows():
        series = unit_prices[d["commodity"]]
        entry.append(series.loc[:d["start_date"]].iloc[-1])  # last available price
    deals["entry_price"] = entry
    deals["max_ltv"] = 1 - deals["haircut"]
    deals["loan_usd"] = deals["quantity"] * deals["entry_price"] * deals["initial_ltv"]
    return deals


def status_from_ltv(ltv: float, max_ltv: float) -> str:
    if ltv > max_ltv:
        return "Margin call"
    if ltv > max_ltv - WARNING_BUFFER:
        return "Watch"
    return "OK"


def value_deals(deals: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """Mark the book to market with one set of prices (USD per deal unit)."""
    out = deals.copy()
    out["price"] = out["commodity"].map(prices)
    out["market_value"] = out["quantity"] * out["price"]
    out["borrowing_base"] = out["market_value"] * (1 - out["haircut"])
    out["ltv"] = out["loan_usd"] / out["market_value"]
    out["coverage"] = out["borrowing_base"] / out["loan_usd"]
    out["price_change"] = out["price"] / out["entry_price"] - 1
    out["status"] = [status_from_ltv(l, m) for l, m in zip(out["ltv"], out["max_ltv"])]
    # Cash needed to restore the initial LTV (only when a call is triggered)
    restore = out["loan_usd"] - out["initial_ltv"] * out["market_value"]
    out["margin_call_usd"] = restore.where(out["status"] == "Margin call", 0.0).clip(lower=0)
    # Price drop that would trigger a call: MV_trigger = loan / max_ltv
    out["distance_to_call"] = (out["loan_usd"] / out["max_ltv"]) / out["market_value"] - 1
    return out


def ltv_history(deals: pd.DataFrame, unit_prices: pd.DataFrame) -> pd.DataFrame:
    """Daily LTV of each deal since its start date (columns = deal_id)."""
    hist = {}
    for _, d in deals.iterrows():
        p = unit_prices.loc[d["start_date"]:, d["commodity"]]
        hist[d["deal_id"]] = d["loan_usd"] / (d["quantity"] * p)
    return pd.DataFrame(hist)


def summary(valued: pd.DataFrame) -> dict:
    return {
        "exposure": valued["loan_usd"].sum(),
        "market_value": valued["market_value"].sum(),
        "weighted_ltv": valued["loan_usd"].sum() / valued["market_value"].sum(),
        "n_calls": int((valued["status"] == "Margin call").sum()),
        "n_watch": int((valued["status"] == "Watch").sum()),
        "margin_calls_usd": valued["margin_call_usd"].sum(),
    }
