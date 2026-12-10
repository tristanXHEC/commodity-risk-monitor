"""Daily news by commodity from Google News RSS (no API key), with a simple
bullish / bearish headline tag based on a keyword lexicon."""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import pandas as pd

from .universe import UNIVERSE

EXTRA_TOPICS = {
    "Trade finance": '"trade finance" OR "commodity finance" OR "letter of credit"',
    "Trading houses": "Vitol OR Trafigura OR Glencore OR Gunvor OR Mercuria",
    "Shipping & freight": "Baltic Dry Index OR tanker rates OR freight rates commodities",
}

EXTRA_KEYWORDS = {
    "Trade finance": ("trade finance", "commodity finance", "letter of credit", "letters of credit",
                      "trade credit", "supply chain finance", "export finance"),
    "Trading houses": ("vitol", "trafigura", "glencore", "gunvor", "mercuria"),
    "Shipping & freight": ("freight", "tanker", "baltic", "shipping", "vessel", "bulker", "charter"),
}

# A commodity headline must also mention markets, and must not be about sport, jewellery...
MARKET_WORDS = ("price", "futures", "market", "supply", "demand", "output", "production", "export",
                "import", "harvest", "crop", "trade", "mine", "mining", "stock", "inventor", "tonne",
                "barrel", "opec", "lme", "comex", "cbot", "ice ", "rally", "fall", "rise", "surge",
                "slump", "plummet", "record", "deficit", "surplus", "tariff", "rate", "fed")
EXCLUDE_WORDS = ("ticket", "bowl", "rolex", "jewel", "card", "award", "album", "record label",
                 "credit card", "hotel", "recipe")

BULLISH = ["surge", "soar", "rally", "jump", "climb", "rise", "rising", "gain", "record high", "spike",
           "bullish", "supportive", "edges higher", "increase", "firm", "boost", "strongest", "upbeat", "tight supply", "tighter", "shortage", "deficit", "supply cut", "output cut", "outage", "disruption",
           "drought", "strike", "sanction", "strong demand", "rebound", "higher"]
BEARISH = ["fall", "drop", "slump", "plunge", "plummet", "crisis", "tumble", "slide", "decline", "sink", "lower", "retreat",
           "bearish", "slip", "dip", "ease", "weak", "pressure", "loss", "decrease",
           "glut", "surplus", "oversupply", "weak demand", "bumper", "losses", "selloff", "sell-off",
           "slowdown", "recession", "inventory build", "stockpile build"]
COLUMNS = ["topic", "title", "source", "link", "published", "sentiment"]


def feed_url(query: str, lang: str = "en", country: str = "US") -> str:
    q = urllib.parse.quote(f"{query} when:3d")
    return f"https://news.google.com/rss/search?q={q}&hl={lang}&gl={country}&ceid={country}:{lang}"


def headline_sentiment(title: str) -> str:
    t = title.lower()
    def hits(words):  # whole words, allowing common suffixes ("jumps", "plunged", "rising")
        return sum(bool(re.search(rf"\b{re.escape(w)}(s|es|ed|d|ing)?\b", t)) for w in words)

    score = hits(BULLISH) - hits(BEARISH)
    return "Bullish" if score > 0 else "Bearish" if score < 0 else "Neutral"


def parse_feed(xml_text: str, topic: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    rows = []
    for item in root.iter("item"):
        title = item.findtext("title", "")
        source = item.findtext("source", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (TypeError, ValueError):
            published = pd.NaT
        rows.append({"topic": topic, "title": title, "source": source,
                     "link": item.findtext("link", ""), "published": published,
                     "sentiment": headline_sentiment(title)})
    return pd.DataFrame(rows, columns=COLUMNS)


def all_topics() -> dict[str, str]:
    topics = {c.name: c.news_query for c in UNIVERSE}
    topics.update(EXTRA_TOPICS)
    return topics


def topic_keywords(topic: str) -> tuple:
    kw = {c.name: c.keywords for c in UNIVERSE}
    kw.update(EXTRA_KEYWORDS)
    return kw.get(topic, ())


def is_relevant(title: str, keywords: tuple, need_market: bool = True) -> bool:
    t = title.lower()
    if any(x in t for x in EXCLUDE_WORDS):
        return False
    if keywords and not any(k in t for k in keywords):
        return False
    return not need_market or any(w in t for w in MARKET_WORDS)


def _fetch(topic: str, query: str, per_topic: int) -> pd.DataFrame:
    try:
        req = urllib.request.Request(feed_url(query), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            df = parse_feed(r.read().decode("utf-8"), topic)
        kw = topic_keywords(topic)
        need_market = topic not in EXTRA_KEYWORDS
        df = df[df["title"].map(lambda t: is_relevant(t, kw, need_market))]   # drop off-topic headlines
        return df.sort_values("published", ascending=False).drop_duplicates("title").head(per_topic)
    except Exception:
        return pd.DataFrame(columns=COLUMNS)  # one feed down should not break the app


def get_news(topics: list[str] | None = None, per_topic: int = 10) -> pd.DataFrame:
    table = all_topics()
    names = [t for t in (topics or list(table)) if t in table]
    with ThreadPoolExecutor(max_workers=8) as ex:
        frames = list(ex.map(lambda t: _fetch(t, table[t], per_topic), names))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames).sort_values("published", ascending=False).reset_index(drop=True)


def sentiment_summary(news: pd.DataFrame) -> pd.DataFrame:
    """Bullish minus bearish headlines by topic: a quick read of the news flow."""
    if news.empty:
        return pd.DataFrame()
    t = news.pivot_table(index="topic", columns="sentiment", values="title", aggfunc="count", fill_value=0)
    for col in ("Bullish", "Bearish", "Neutral"):
        if col not in t:
            t[col] = 0
    t["net"] = t["Bullish"] - t["Bearish"]
    t["tone"] = t["net"].map(lambda n: "Bullish" if n > 1 else "Bearish" if n < -1 else "Mixed")
    return t[["Bullish", "Bearish", "Neutral", "net", "tone"]].sort_values("net", ascending=False)
