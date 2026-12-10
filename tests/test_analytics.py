"""Unit tests on synthetic data (no network needed)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import analytics, backtest, curves, seasonality, spreads
from src import cot as cotlib
from src.data import contract_tickers
from src.news import headline_sentiment, parse_feed
from src.universe import BY_NAME


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def prices():
    idx = pd.bdate_range("2015-01-01", "2024-12-31")
    rng = np.random.default_rng(0)
    cols = ["WTI crude", "Brent crude", "RBOB gasoline", "ULSD (diesel)", "Gold", "Silver",
            "Soybeans", "Soybean meal", "Soybean oil", "Corn", "Copper", "Natural gas"]
    base = np.array([70, 75, 2.2, 2.5, 1800, 24, 1200, 380, 50, 450, 4.0, 3.0])
    paths = base * np.exp(np.cumsum(rng.normal(0, 0.015, (len(idx), len(cols))), axis=0))
    return pd.DataFrame(paths, index=idx, columns=cols)


def make_curve(prices_by_month, on="2026-12-09"):
    on = pd.Timestamp(on)
    rows = [{"date": on, "commodity": "X", "ticker": f"X{i}", "delivery": pd.Timestamp(d), "price": p}
            for i, (d, p) in enumerate(prices_by_month)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ universe / data
def test_contract_tickers_follow_listed_months():
    gold = contract_tickers(BY_NAME["Gold"], n_months=12, today=date(2026, 12, 10))
    assert [t for t, _ in gold][:3] == ["GCZ26.CMX", "GCG27.CMX", "GCJ27.CMX"]
    wti = contract_tickers(BY_NAME["WTI crude"], n_months=2, today=date(2026, 12, 10))
    assert [t for t, _ in wti] == ["CLZ26.NYM", "CLF27.NYM", "CLG27.NYM"]


# ------------------------------------------------------------------ curves
def test_backwardation_and_roll_yield():
    hist = make_curve([("2027-01-01", 82.0), ("2027-02-01", 81.0), ("2028-01-01", 71.0)])
    m = curves.curve_metrics(curves.live_curve(hist, "X"))
    assert m["shape"] == "Backwardation"
    assert m["roll_yield_ann"] > 0            # long position earns the roll
    assert m["slope_12m"] == pytest.approx(71 / 82 - 1)


def test_contango():
    hist = make_curve([("2027-03-01", 100.0), ("2027-05-01", 102.0)])
    assert curves.curve_metrics(curves.live_curve(hist, "X"))["shape"] == "Contango"


def test_expired_contract_dropped():
    hist = make_curve([("2026-11-01", 50.0), ("2027-01-01", 60.0), ("2027-02-01", 61.0)])
    assert curves.live_curve(hist, "X")["price"].iloc[0] == 60.0


# ------------------------------------------------------------------ spreads
def test_crack_and_crush_formulas():
    p = pd.DataFrame({"WTI crude": [80.0], "RBOB gasoline": [2.5], "ULSD (diesel)": [3.0],
                      "Soybeans": [1200.0], "Soybean meal": [350.0], "Soybean oil": [50.0]})
    assert spreads.crack_321(p).iloc[0] == pytest.approx((2 * 105 + 126 - 240) / 3)
    assert spreads.soybean_crush(p).iloc[0] == pytest.approx(350 * 0.022 + 50 * 0.11 - 12)


def test_spread_table(prices):
    t = spreads.spread_table(prices)
    assert "Gold / silver ratio" in t.index
    assert t["5Y percentile"].between(0, 1).all()


# ------------------------------------------------------------------ seasonality / analytics
def test_seasonality_shapes(prices):
    st = seasonality.seasonal_stats(prices["Corn"])
    assert list(st.index) == seasonality.MONTHS
    assert st["hit_rate"].between(0, 1).all()
    path = seasonality.seasonal_path(prices["Corn"], years=5)
    assert path["average"].iloc[0] == pytest.approx(0)


def test_vol_and_performance(prices):
    v = analytics.vol_table(prices)
    assert (v["vol 1Y"] > 0.15).all() and (v["vol 1Y"] < 0.35).all()   # 1.5% daily ~ 24% annual
    perf = analytics.performance_table(prices)
    assert perf.loc["Gold", "1D"] == pytest.approx(prices["Gold"].iloc[-1] / prices["Gold"].iloc[-2] - 1)


# ------------------------------------------------------------------ COT / backtest
@pytest.fixture
def cot(prices):
    dates = pd.date_range("2015-01-06", "2024-12-24", freq="W-TUE")
    net = np.sin(np.arange(len(dates)) / 10) * 1000
    return cotlib.enrich(pd.DataFrame({
        "date": dates, "commodity": "Corn", "open_interest": 10_000, "mm_long": 5000 + net, "mm_short": 5000,
        "prod_long": 1000, "prod_short": 3000, "swap_long": 500, "swap_short": 500}), lookback_weeks=104)


def test_cot_index_bounds(cot):
    idx = cot["cot_index"].dropna()
    assert idx.min() >= 0 and idx.max() <= 100
    assert cotlib.positioning_label(95) == "Crowded long"
    assert cotlib.positioning_label(5) == "Crowded short"


def test_execution_after_publication(prices):
    report = pd.Series(pd.to_datetime(["2024-03-05"]))                  # Tuesday
    px = backtest.execution_prices(prices["Corn"], report)
    assert px.iloc[0] == prices["Corn"].loc["2024-03-11"]               # following Monday


def test_backtest_runs_without_lookahead(prices, cot):
    bt = backtest.run(prices["Corn"], cot, "Contrarian at extremes", cost_bps=0)
    # strategy return of week t = position decided at t x return from t to t+1
    expected = bt["position"] * bt["asset_ret"]
    assert np.allclose(bt["strategy_ret"], expected)
    s = backtest.stats(bt["strategy_ret"], bt["position"])
    assert {"Sharpe", "Max drawdown", "Hit rate"} <= s.keys()


# ------------------------------------------------------------------ news
def test_news_parsing_and_tone():
    xml = """<rss><channel><item><title>Copper surges on supply disruption - Reuters</title>
    <link>https://example.com/a</link><pubDate>Thu, 10 Dec 2026 07:00:00 GMT</pubDate>
    <source url="https://reuters.com">Reuters</source></item></channel></rss>"""
    df = parse_feed(xml, "Copper")
    assert df.loc[0, "title"] == "Copper surges on supply disruption"
    assert df.loc[0, "sentiment"] == "Bullish"
    assert headline_sentiment("Wheat slumps as bumper harvest weighs") == "Bearish"


def test_off_topic_headlines_filtered():
    from src.news import is_relevant, topic_keywords
    kw = topic_keywords("Coffee")
    assert is_relevant("Arabica coffee hits record", kw)
    assert not is_relevant("NextCure announces merger vote", kw)
