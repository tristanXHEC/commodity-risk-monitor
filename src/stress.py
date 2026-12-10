"""Stress testing: revalue the book under price shocks."""
from __future__ import annotations

import pandas as pd

from .collateral import value_deals

# Predefined scenarios (price change by commodity)
SCENARIOS: dict[str, dict[str, float]] = {
    "Oil crash (-30% energy)": {"Brent": -0.30, "WTI": -0.30},
    "China slowdown (-20% metals)": {"Copper": -0.20, "Aluminium": -0.20},
    "Bumper harvest (-15% grains)": {"Wheat": -0.15, "Corn": -0.15, "Soybeans": -0.15},
    "Global recession (-25% all, gold +10%)": {
        "Brent": -0.25, "WTI": -0.25, "Copper": -0.25, "Aluminium": -0.25,
        "Wheat": -0.25, "Corn": -0.25, "Soybeans": -0.25, "Gold": 0.10,
    },
}


def apply_shocks(prices: pd.Series, shocks: dict[str, float]) -> pd.Series:
    shocked = prices.copy()
    for commodity, pct in shocks.items():
        if commodity in shocked:
            shocked[commodity] *= 1 + pct
    return shocked


def run_stress(deals: pd.DataFrame, prices: pd.Series, shocks: dict[str, float]) -> pd.DataFrame:
    return value_deals(deals, apply_shocks(prices, shocks))
