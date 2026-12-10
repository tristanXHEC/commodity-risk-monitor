"""Commodity Trade Finance Risk Monitor — Streamlit dashboard.

Run locally:  streamlit run app.py
"""
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.news import TOPICS, get_news
from src.collateral import book_deals, ltv_history, summary, value_deals
from src.prices import COMMODITIES, get_prices, to_deal_units
from src.stress import SCENARIOS, run_stress

st.set_page_config(page_title="Commodity TF Risk Monitor", layout="wide")

STATUS_COLORS = {"OK": "#2e7d32", "Watch": "#f9a825", "Margin call": "#c62828"}


@st.cache_data(ttl=3600)
def load(source: str):
    end = date.today()
    start = end - timedelta(days=400)
    prices, label = get_prices(start.isoformat(), end.isoformat(), source)
    return prices, label


@st.cache_data(ttl=3600)
def load_news(topics: tuple):
    return get_news(list(topics))


def musd(x: float) -> str:
    return f"${x / 1e6:,.1f}M"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
source = st.sidebar.radio("Market data", ["auto", "synthetic"],
                          format_func={"auto": "Live (Yahoo Finance)", "synthetic": "Synthetic"}.get)
quoted, source_label = load(source)
unit_prices = to_deal_units(quoted)
portfolio = pd.read_csv("data/portfolio.csv")
deals = book_deals(portfolio, unit_prices)
latest = unit_prices.iloc[-1]
valued = value_deals(deals, latest)
st.sidebar.caption(f"Source: {source_label}\n\nLast price date: {unit_prices.index[-1]:%d %b %Y}")

# ---------------------------------------------------------------- header
st.title("Commodity Trade Finance Risk Monitor")
st.caption("Mark-to-market of a commodity finance book: collateral value, LTV, "
           "margin calls and stress tests. Portfolio is fictitious.")

s = summary(valued)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Exposure (loans)", musd(s["exposure"]))
c2.metric("Collateral value", musd(s["market_value"]))
c3.metric("Weighted LTV", f"{s['weighted_ltv']:.1%}")
c4.metric("Deals on watch / in call", f"{s['n_watch']} / {s['n_calls']}")
c5.metric("Margin calls due", musd(s["margin_calls_usd"]))

tab_book, tab_deal, tab_mkt, tab_stress, tab_news = st.tabs(
    ["Book", "Deal drill-down", "Markets", "Stress test", "News"])

# ---------------------------------------------------------------- book
with tab_book:
    table = valued[["deal_id", "borrower", "structure", "commodity", "quantity", "loan_usd",
                    "market_value", "price_change", "ltv", "max_ltv", "distance_to_call",
                    "status", "margin_call_usd"]]
    st.dataframe(
        table.style.format({
            "quantity": "{:,.0f}", "loan_usd": "${:,.0f}", "market_value": "${:,.0f}",
            "price_change": "{:+.1%}", "ltv": "{:.1%}", "max_ltv": "{:.0%}",
            "distance_to_call": "{:+.1%}", "margin_call_usd": "${:,.0f}",
        }).map(lambda v: f"color: {STATUS_COLORS.get(v, '')}; font-weight: bold"
               if v in STATUS_COLORS else "", subset=["status"]),
        width="stretch", hide_index=True,
    )
    st.caption("Distance to call = price move that would trigger a margin call (LTV > 1 − haircut).")

    left, right = st.columns(2)
    by_com = valued.groupby("commodity")["loan_usd"].sum().sort_values(ascending=False).reset_index()
    left.plotly_chart(px.bar(by_com, x="commodity", y="loan_usd", title="Exposure by commodity",
                             labels={"loan_usd": "Loans (USD)", "commodity": ""}),
                      width="stretch")
    right.plotly_chart(px.scatter(valued, x="ltv", y="max_ltv", size="loan_usd", color="status",
                                  hover_name="deal_id", color_discrete_map=STATUS_COLORS,
                                  title="LTV vs max LTV (bubble = loan size)",
                                  labels={"ltv": "Current LTV", "max_ltv": "Max LTV"})
                       .add_shape(type="line", x0=0.6, y0=0.6, x1=1.0, y1=1.0, line=dict(dash="dot")),
                       width="stretch")

# ---------------------------------------------------------------- deal drill-down
with tab_deal:
    deal_id = st.selectbox("Deal", valued["deal_id"])
    d = valued.set_index("deal_id").loc[deal_id]
    a, b, c, e = st.columns(4)
    a.metric("Loan", musd(d["loan_usd"]))
    b.metric("Collateral", musd(d["market_value"]), f"{d['price_change']:+.1%} since start")
    c.metric("LTV", f"{d['ltv']:.1%}", f"max {d['max_ltv']:.0%}", delta_color="off")
    e.metric("Status", d["status"])
    hist = ltv_history(deals, unit_prices)[deal_id].dropna()
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="LTV")
    fig.add_hline(y=d["max_ltv"], line_color="#c62828", line_dash="dash", annotation_text="Margin call trigger")
    fig.add_hline(y=d["max_ltv"] - 0.05, line_color="#f9a825", line_dash="dot", annotation_text="Watch")
    fig.update_layout(title=f"{deal_id} — LTV since inception ({d['commodity']}, {d['structure']})",
                      yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- markets
with tab_mkt:
    picks = st.multiselect("Commodities", list(COMMODITIES), default=["Brent", "Copper", "Wheat", "Gold"])
    if picks:
        rebased = quoted[picks] / quoted[picks].iloc[0] * 100
        st.plotly_chart(px.line(rebased, title="Prices rebased to 100",
                                labels={"value": "Index", "index": "", "variable": ""}),
                        width="stretch")
    perf = pd.DataFrame({
        "Quote unit": [COMMODITIES[c]["quote"] for c in quoted.columns],
        "Last": quoted.iloc[-1].round(2),
        "1M": quoted.pct_change(21).iloc[-1],
        "3M": quoted.pct_change(63).iloc[-1],
        "Vol (ann.)": quoted.pct_change().tail(63).std() * (252 ** 0.5),
    })
    st.dataframe(perf.style.format({"1M": "{:+.1%}", "3M": "{:+.1%}", "Vol (ann.)": "{:.0%}"}),
                 width="stretch")

# ---------------------------------------------------------------- stress test
with tab_stress:
    st.write("Pick a scenario or set your own shocks, and see which deals fall into margin call.")
    scenario = st.selectbox("Scenario", ["Custom"] + list(SCENARIOS))
    preset = SCENARIOS.get(scenario, {})
    cols = st.columns(4)
    shocks = {}
    for i, c in enumerate(COMMODITIES):
        shocks[c] = cols[i % 4].slider(c, -50, 30, int(preset.get(c, 0) * 100), step=5,
                                       format="%d%%", key=f"{scenario}-{c}") / 100
    stressed = run_stress(deals, latest, shocks)
    ss = summary(stressed)
    x1, x2, x3 = st.columns(3)
    x1.metric("Weighted LTV", f"{ss['weighted_ltv']:.1%}", f"{ss['weighted_ltv'] - s['weighted_ltv']:+.1%}",
              delta_color="inverse")
    x2.metric("Deals in margin call", ss["n_calls"], ss["n_calls"] - s["n_calls"], delta_color="inverse")
    x3.metric("Margin calls due", musd(ss["margin_calls_usd"]))
    st.dataframe(
        stressed[["deal_id", "commodity", "loan_usd", "market_value", "ltv", "max_ltv", "status", "margin_call_usd"]]
        .style.format({"loan_usd": "${:,.0f}", "market_value": "${:,.0f}", "ltv": "{:.1%}",
                       "max_ltv": "{:.0%}", "margin_call_usd": "${:,.0f}"}),
        width="stretch", hide_index=True,
    )

# ---------------------------------------------------------------- news
with tab_news:
    # Daily brief: biggest price moves, then headlines refreshed every hour
    moves = quoted.pct_change().iloc[-1].sort_values()
    st.subheader(f"Daily brief — {quoted.index[-1]:%d %b %Y}")
    st.write("Biggest moves: " + " · ".join(f"**{c}** {m:+.1%}" for c, m in
                                            pd.concat([moves.head(2), moves.tail(2)]).items()))
    in_call = valued.loc[valued["status"] == "Margin call", "deal_id"].tolist()
    st.write(f"Deals in margin call: {', '.join(in_call) if in_call else 'none'}")
    topics = st.multiselect("Topics", list(TOPICS), default=list(TOPICS))
    news = load_news(tuple(topics))
    if news.empty:
        st.info("News feed unavailable right now.")
    for _, n in news.iterrows():
        when = f"{n['published']:%d %b %H:%M}" if pd.notna(n["published"]) else ""
        st.markdown(f"**[{n['title']}]({n['link']})**  \n{n['topic']} · {n['source']} · {when}")
