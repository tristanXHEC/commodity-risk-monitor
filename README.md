# Commodity Trade Finance Risk Monitor

A Python / Streamlit dashboard that marks a commodity trade finance book to market and flags collateral shortfalls.

Banks that finance commodity traders (cargoes in transit, inventories in storage, pre-export deals) lend against the value of the goods. When prices fall, the collateral may no longer cover the loan and the bank issues a **margin call**. This tool monitors that risk on a fictitious portfolio of 12 deals across energy, metals, grains and gold.

## Features

- **Market data**: front-month futures (Brent, WTI, copper, aluminium, wheat, corn, soybeans, gold) from Yahoo Finance, with automatic unit conversion (USc/bushel → USD/t, USD/lb → USD/t). Falls back to a correlated simulation if data is unavailable.
- **Collateral valuation**: market value, borrowing base, LTV and coverage ratio for each deal.
- **Margin-call engine**: status (OK / Watch / Margin call), cash amount needed to restore the initial LTV, and the price drop that would trigger a call ("distance to call").
- **Deal drill-down**: LTV history since inception against the trigger level.
- **Stress testing**: predefined scenarios (oil crash, China slowdown, bumper harvest, global recession) or custom shocks by commodity.
- **Unit tests** for the risk logic (`pytest`).

## Methodology

| Concept | Formula |
|---|---|
| Market value | quantity × price per unit |
| Max LTV | 1 − haircut |
| Borrowing base | market value × (1 − haircut) |
| LTV | loan / market value |
| Margin call | triggered when LTV > max LTV; amount = loan − initial LTV × market value |
| Distance to call | (loan / max LTV) / market value − 1 |

Loans are booked at each deal's start date using that day's price × the initial LTV. Haircuts are set by asset class, reflecting price volatility and liquidity (e.g. 8% gold, 12–15% base metals and crude, 20% grains).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
pytest
```

## Project structure

```
app.py               Streamlit dashboard
src/prices.py        market data download, unit conversion, synthetic fallback
src/collateral.py    deal booking, valuation, LTV, margin calls
src/stress.py        stress scenarios
data/portfolio.csv   fictitious deal book (edit to test your own deals)
tests/               unit tests
```

## Roadmap

- Futures curves: contango / backwardation and roll yield
- Portfolio VaR (historical and parametric) on collateral value
- CFTC Commitments of Traders positioning
- Concentration limits by borrower and commodity

*Educational project. The portfolio and borrowers are fictitious.*
