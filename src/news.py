"""Daily market news from public RSS feeds (Google News search feeds, no API key)."""
from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import pandas as pd

TOPICS: dict[str, str] = {
    "Trade finance": '"trade finance" OR "commodity finance" OR "letter of credit"',
    "Oil": "oil prices Brent OPEC",
    "Metals": "copper aluminium prices LME",
    "Grains": "wheat corn soybean prices",
    "Gold": "gold prices",
    "Trading houses": "Vitol OR Trafigura OR Glencore OR Gunvor OR Mercuria",
}


def feed_url(query: str, lang: str = "en", country: str = "GB") -> str:
    q = urllib.parse.quote(f"{query} when:7d")
    return f"https://news.google.com/rss/search?q={q}&hl={lang}&gl={country}&ceid={country}:{lang}"


def parse_feed(xml_text: str, topic: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    rows = []
    for item in root.iter("item"):
        title = item.findtext("title", "")
        source = item.findtext("source", "")
        # Google News titles end with " - Source"; keep the headline only
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (TypeError, ValueError):
            published = pd.NaT
        rows.append({"topic": topic, "title": title, "source": source,
                     "link": item.findtext("link", ""), "published": published})
    return pd.DataFrame(rows, columns=["topic", "title", "source", "link", "published"])


def get_news(topics: list[str] | None = None, per_topic: int = 8) -> pd.DataFrame:
    frames = []
    for topic in topics or list(TOPICS):
        try:
            req = urllib.request.Request(feed_url(TOPICS[topic]), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                df = parse_feed(r.read().decode("utf-8"), topic)
            frames.append(df.sort_values("published", ascending=False).head(per_topic))
        except Exception:
            continue  # one feed down should not break the dashboard
    if not frames:
        return pd.DataFrame(columns=["topic", "title", "source", "link", "published"])
    return pd.concat(frames).sort_values("published", ascending=False).reset_index(drop=True)
