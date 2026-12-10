import pandas as pd
import pytest

from src.collateral import book_deals, status_from_ltv, value_deals
from src.stress import run_stress


@pytest.fixture
def deals():
    prices = pd.DataFrame({"Brent": [100.0, 100.0]}, index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
    portfolio = pd.DataFrame([{
        "deal_id": "T1", "borrower": "X", "structure": "test", "commodity": "Brent",
        "quantity": 1000, "start_date": "2026-01-01", "haircut": 0.15, "initial_ltv": 0.75,
    }])
    return book_deals(portfolio, prices)


def test_booking(deals):
    d = deals.iloc[0]
    assert d["entry_price"] == 100
    assert d["loan_usd"] == pytest.approx(75_000)   # 1000 bbl x 100 x 75%
    assert d["max_ltv"] == pytest.approx(0.85)       # 1 - 15% haircut


def test_no_call_at_inception(deals):
    v = value_deals(deals, pd.Series({"Brent": 100.0})).iloc[0]
    assert v["status"] == "OK"
    assert v["margin_call_usd"] == 0
    # call triggered when price < 75 / 0.85 = 88.24, i.e. -11.8%
    assert v["distance_to_call"] == pytest.approx(75 / 0.85 / 100 - 1)


def test_margin_call_amount(deals):
    v = run_stress(deals, pd.Series({"Brent": 100.0}), {"Brent": -0.20}).iloc[0]
    assert v["ltv"] == pytest.approx(75_000 / 80_000)
    assert v["status"] == "Margin call"
    # restore LTV to 75%: 75,000 - 0.75 x 80,000 = 15,000
    assert v["margin_call_usd"] == pytest.approx(15_000)


def test_status_thresholds():
    assert status_from_ltv(0.70, 0.85) == "OK"
    assert status_from_ltv(0.82, 0.85) == "Watch"
    assert status_from_ltv(0.86, 0.85) == "Margin call"


def test_news_parsing():
    from src.news import parse_feed
    xml = """<rss><channel><item><title>Copper hits record - Reuters</title>
    <link>https://example.com/a</link><pubDate>Thu, 10 Dec 2026 07:00:00 GMT</pubDate>
    <source url="https://reuters.com">Reuters</source></item></channel></rss>"""
    df = parse_feed(xml, "Metals")
    assert df.loc[0, "title"] == "Copper hits record"
    assert df.loc[0, "source"] == "Reuters"
