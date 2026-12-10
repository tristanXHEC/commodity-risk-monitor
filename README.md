# Commodity Markets Monitor

An interactive Python dashboard covering **17 commodity futures markets** (energy, metals, grains, softs, livestock): futures curves, inter-commodity spreads, seasonality, hedge-fund positioning from the CFTC, a backtest of positioning signals, volatility analytics and a daily news brief.

**Daily snapshot**: https://tristanxhec.github.io/commodity-risk-monitor/ (rebuilt every weekday morning)

All data is **public and real**, refreshed automatically: Yahoo Finance (futures prices, contract by contract), the CFTC Commitments of Traders report and Google News.

## Features

| Tab | What it shows |
|---|---|
| **Overview** | Performance (1D to 1Y) per commodity, curve shape, roll yield, volatility, fund positioning, heatmap and automatic alerts |
| **Futures curves** | Term structure today vs 1W / 1M / 3M / 6M ago, contango vs backwardation, annualised roll yield, M1–M2 spread history, calendar spread between any two contracts |
| **Spreads** | 3-2-1, gasoline and diesel crack spreads, Brent–WTI, soybean crush, gold/silver, gold/copper, soybean/corn and oil/gas ratios, with z-scores and 5-year percentiles |
| **Seasonality** | Average monthly returns and hit rates over 15 years, this year's path vs the 10-year seasonal norm, monthly return heatmap |
| **Positioning (COT)** | Managed-money net positions, COT index (0–100), crowded-trade flags, positions by trader category (funds, producers/merchants, swap dealers) vs price |
| **COT backtest** | Four weekly strategies (contrarian at extremes, scaled contrarian, follow the funds, positioning momentum) with transaction costs, Sharpe, drawdown, hit rate, rank IC and quintile analysis of forward returns, cross-commodity league table and equal-weight portfolio |
| **Volatility** | Realised volatility, 5-year percentile, volatility cones, correlation matrix of weekly returns |
| **News** | Headlines by commodity plus trade finance, trading houses and freight, filtered for relevance and tagged bullish / bearish |
| **Daily brief** | One-page morning summary: alerts, market table, curve shape, fund positioning, headlines |

A GitHub Actions workflow runs every weekday morning: it rebuilds the static website in [`docs/`](docs/) (served by GitHub Pages), commits the brief to [`briefs/`](briefs/) and opens an issue so it lands in the owner's inbox.

## Methodology highlights

- **Futures curves**: every listed contract (e.g. `CLF27.NYM`) is downloaded individually. Roll yield is `−ln(F2/F1) / Δt`: positive in backwardation, where a long position gains as it rolls.
- **Roll-free daily moves**: continuous front-month series jump when they roll to the next contract, so 1D and 1W moves are measured on a single contract.
- **COT index**: `100 × (net − min) / (max − min)` of the managed-money net position over a 1 to 5-year look-back. Readings above 90 or below 10 flag crowded trades.
- **No look-ahead in backtests**: COT positions are as of Tuesday and published Friday afternoon, so trades are executed at the close of the next trading day.
- **Crack spread**: `(2 × RBOB × 42 + ULSD × 42 − 3 × WTI) / 3` in USD/bbl. **Board crush**: `meal × 0.022 + oil × 0.11 − beans / 100` in USD/bu.
- **Headline tone**: keyword lexicon with whole-word matching. It is a quick filter, not a forecast.

**Limitations**: continuous series used for long-horizon statistics are not roll-adjusted; backtests ignore margin and financing costs, and their parameters are in-sample.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard
python scripts/daily_brief.py # morning brief in briefs/latest.md
python scripts/build_site.py  # static website in docs/index.html
pytest                        # unit tests (no network needed)
```

## Project structure

```
app.py                  Streamlit dashboard
src/universe.py         17 commodities: tickers, contract months, units, CFTC codes
src/data.py             Yahoo Finance and CFTC data access
src/curves.py           term structure, roll yield, calendar spreads
src/spreads.py          crack, crush and ratio spreads
src/seasonality.py      monthly statistics and seasonal paths
src/cot.py              Commitments of Traders analytics
src/backtest.py         COT strategies, performance statistics, predictive power
src/analytics.py        performance, volatility, correlation
src/news.py             news by commodity, relevance filter, headline tone
src/brief.py            daily brief in Markdown
scripts/daily_brief.py  brief generator used by GitHub Actions
scripts/build_site.py   static website snapshot (docs/index.html) for GitHub Pages
tests/                  unit tests
```

Built by Tristan Darley.
