"""Commodity Markets Monitor — Streamlit dashboard.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics, backtest, curves, seasonality, spreads
from src import cot as cotlib
from src.brief import alerts, brief_markdown
from src.data import continuous_prices, curve_history, fetch_cot
from src.news import all_topics, get_news, sentiment_summary
from src.universe import BY_NAME, SECTORS, UNIVERSE, by_sector

st.set_page_config(page_title="Commodity Markets Monitor", page_icon="🛢️", layout="wide")

GREEN, RED, GREY, BLUE = "#2e7d32", "#c62828", "#9e9e9e", "#1565c0"
TONE = {"Bullish": GREEN, "Bearish": RED, "Neutral": GREY, "Mixed": GREY}


# ------------------------------------------------------------------ cached loaders
@st.cache_data(ttl=6 * 3600, show_spinner="Loading futures prices…")
def load_prices():
    return continuous_prices(years=15)


@st.cache_data(ttl=12 * 3600, show_spinner="Loading CFTC Commitments of Traders…")
def load_cot():
    return fetch_cot(since="2010-01-01")


@st.cache_data(ttl=6 * 3600, show_spinner="Loading futures curves…")
def load_all_curves():
    return curve_history(UNIVERSE, n_months=14, period="1mo")


@st.cache_data(ttl=6 * 3600, show_spinner="Loading contract history…")
def load_curve(name: str):
    return curve_history([BY_NAME[name]], n_months=36, period="1y")


@st.cache_data(ttl=3600, show_spinner="Loading news…")
def load_news(topics: tuple, per_topic: int = 10):
    return get_news(list(topics), per_topic)


def pct_color(v):
    if pd.isna(v) or not isinstance(v, (int, float, np.floating)):
        return ""
    return f"color: {GREEN if v > 0 else RED if v < 0 else ''}"


def fmt_pct(cols, digits=1, sign=True):
    return {c: (f"{{:+.{digits}%}}" if sign else f"{{:.{digits}%}}") for c in cols}


# ------------------------------------------------------------------ data
try:
    prices = load_prices()
except Exception as e:  # noqa: BLE001
    st.error(f"Market data unavailable right now ({e}). Please retry in a few minutes.")
    st.stop()

try:
    cot_raw = load_cot()
    cot_ok = True
except Exception:  # noqa: BLE001
    cot_raw, cot_ok = pd.DataFrame(), False

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛢️ Commodity Markets Monitor")
sector = st.sidebar.selectbox("Sector", ["All"] + SECTORS)
names = [c.name for c in by_sector(sector) if c.name in prices]
lookback = st.sidebar.select_slider("COT index look-back", [52, 104, 156, 260], value=156,
                                    format_func=lambda w: f"{w // 52} years")
st.sidebar.caption(f"Prices up to **{prices.index[-1]:%d %b %Y}** · Yahoo Finance front-month futures")
if cot_ok:
    st.sidebar.caption(f"COT report of **{cot_raw['date'].max():%d %b %Y}** · CFTC disaggregated, futures only")
st.sidebar.divider()
st.sidebar.caption("Built in Python by Tristan Darley · "
                   "[Source code](https://github.com/tristanXHEC/commodity-risk-monitor)")

cot_e = cotlib.enrich(cot_raw, lookback) if cot_ok else pd.DataFrame()
cot_latest = cotlib.latest_table(cot_e) if cot_ok else pd.DataFrame()
cot_sel = cot_latest.loc[cot_latest.index.intersection(names)] if cot_ok else None
try:
    all_curves = load_all_curves()
    structure = curves.structure_table(all_curves, names)
    front = curves.front_contract_moves(all_curves, names)
except Exception:  # noqa: BLE001
    structure, front = pd.DataFrame(), pd.DataFrame()

perf = analytics.performance_table(prices[names])
if not front.empty:  # short-term moves on the front contract, free of roll gaps
    for col in ("last", "1D", "1W"):
        perf[col] = front[col].reindex(perf.index).fillna(perf[col])
    perf.insert(1, "front", front["front"].reindex(perf.index))
vols = analytics.vol_table(prices[names])

st.title("Commodity Markets Monitor")
st.caption("Futures curves, spreads, seasonality, CFTC positioning and news across "
           f"{len(UNIVERSE)} commodities. Public data, refreshed automatically.")

tabs = st.tabs(["📊 Overview", "📈 Futures curves", "🔀 Spreads", "📅 Seasonality",
                "🧭 Positioning (COT)", "🧪 COT backtest", "🌪️ Volatility", "📰 News", "☕ Daily brief"])

# ================================================================== OVERVIEW
with tabs[0]:
    over = perf.copy()
    over.insert(0, "unit", [BY_NAME[n].unit for n in over.index])
    over.insert(0, "sector", [BY_NAME[n].sector for n in over.index])
    if not structure.empty:
        over["curve"] = structure["shape"].reindex(over.index)
        over["roll yield"] = structure["roll_yield_ann"].reindex(over.index)
    over["vol 1M"] = vols["vol 1M"]
    if cot_ok:
        over["COT index"] = cot_latest["cot_index"].reindex(over.index)
        over["funds"] = cot_latest["positioning"].reindex(over.index)

    movers = perf["1D"].sort_values()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top gainer", movers.index[-1], f"{movers.iloc[-1]:+.2%}")
    c2.metric("Top loser", movers.index[0], f"{movers.iloc[0]:+.2%}")
    if not structure.empty:
        n_back = (structure["shape"] == "Backwardation").sum()
        c3.metric("Curves in backwardation", f"{n_back} / {len(structure)}")
    if cot_ok:
        c4.metric("Crowded fund positions", int(cot_sel["positioning"].str.startswith("Crowded").sum()))

    pct_cols = ["1D", "1W", "1M", "3M", "YTD", "1Y", "vs 52w high", "vs 52w low"]
    color_cols = pct_cols + (["roll yield"] if "roll yield" in over else [])
    fmt = {"last": "{:,.2f}", "front": "{}", "vol 1M": "{:.0%}", "roll yield": "{:+.1%}", "COT index": "{:.0f}",
           **fmt_pct(pct_cols)}
    st.dataframe(over.style.format({k: v for k, v in fmt.items() if k in over}, na_rep="–")
                 .map(pct_color, subset=color_cols), width="stretch", height=640)
    st.caption("Roll yield: annualised gain (+) or cost (−) of rolling a long position from M1 to M2. "
               "COT index: managed-money net position within its look-back range "
               "(0 = most short, 100 = most long).")

    st.caption("Last, 1D and 1W are measured on the front contract shown; longer horizons use the "
               "continuous front-month series.")
    st.plotly_chart(px.imshow(
        perf[["1D", "1W", "1M", "3M", "YTD", "1Y"]].mul(100).round(1),
        text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
        title="Performance heatmap (%)"), width="stretch")

    al = alerts(perf, vols, structure, cot_sel)
    if al:
        st.subheader("Alerts")
        for a in al:
            st.markdown(f"- {a}")

# ================================================================== CURVES
with tabs[1]:
    name = st.selectbox("Commodity", names, key="curve_c")
    try:
        hist = load_curve(name)
    except Exception:  # noqa: BLE001
        hist = pd.DataFrame()
    if hist.empty:
        st.info("Contract data unavailable right now.")
    else:
        today = curves.live_curve(hist, name)
        m = curves.curve_metrics(today)
        if m:
            a, b, c, d = st.columns(4)
            a.metric("Structure", m["shape"])
            b.metric(f"M1 − M2 ({m['m1_ticker'].split('.')[0]} − {m['m2_ticker'].split('.')[0]})",
                     f"{m['m1_m2_spread']:+,.2f}", f"{-m['m1_m2_pct']:+.2%} of M1", delta_color="off")
            c.metric("Annualised roll yield", f"{m['roll_yield_ann']:+.1%}")
            d.metric("12-month slope", f"{m['slope_12m']:+.1%}")

        fig = go.Figure()
        last_date = hist["date"].max()
        for label, offset, style in [("Today", 0, "solid"), ("1 week ago", 7, "dot"),
                                     ("1 month ago", 30, "dash"), ("3 months ago", 91, "dashdot"),
                                     ("6 months ago", 182, "longdash")]:
            cv = curves.live_curve(hist, name, on=last_date - pd.Timedelta(days=offset))
            if len(cv) >= 2:
                fig.add_scatter(x=cv["delivery"], y=cv["price"], name=label, mode="lines+markers",
                                line=dict(dash=style, width=3 if offset == 0 else 1.5),
                                hovertext=cv["ticker"])
        fig.update_layout(title=f"{name} futures curve ({BY_NAME[name].unit})",
                          xaxis_title="Delivery month", yaxis_title=BY_NAME[name].unit, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

        m12 = curves.rolling_m1_m2(hist, name)
        if not m12.empty:
            f2 = px.area(m12, y="spread", title="M1 − M2 calendar spread over time "
                                               "(positive = backwardation, negative = contango)")
            f2.add_hline(y=0, line_color=GREY)
            st.plotly_chart(f2, width="stretch")

        st.subheader("Calendar spread between any two contracts")
        tickers = today["ticker"].tolist()
        if len(tickers) >= 2:
            x1, x2 = st.columns(2)
            near = x1.selectbox("Near contract", tickers, index=0)
            far = x2.selectbox("Far contract", tickers, index=min(len(tickers) - 1, 6))
            cs = curves.calendar_spread_history(hist, name, near, far)
            if not cs.empty:
                st.plotly_chart(px.line(cs, title=f"{near} − {far}",
                                        labels={"value": BY_NAME[name].unit, "date": ""})
                                .update_layout(showlegend=False), width="stretch")
        with st.expander("Contracts on the curve"):
            st.dataframe(today[["ticker", "delivery", "price", "date"]], width="stretch", hide_index=True)

    if not structure.empty:
        st.subheader("Term structure across the universe")
        s = structure.reindex([n for n in names if n in structure.index]).sort_values("roll_yield_ann")
        st.plotly_chart(px.bar(s, x="roll_yield_ann", y=s.index, orientation="h", color="shape",
                               color_discrete_map={"Backwardation": GREEN, "Contango": RED, "Flat": GREY},
                               labels={"roll_yield_ann": "Annualised roll yield", "y": ""},
                               title="Roll yield by commodity").update_xaxes(tickformat=".0%"),
                        width="stretch")

# ================================================================== SPREADS
with tabs[2]:
    st.dataframe(spreads.spread_table(prices).style.format({
        "last": "{:,.2f}", "1M change": "{:+,.2f}", "1Y mean": "{:,.2f}",
        "z-score 1Y": "{:+.2f}", "5Y percentile": "{:.0%}"}).map(
        lambda v: f"color: {RED if v > 2 else GREEN if v < -2 else ''}", subset=["z-score 1Y"]),
        width="stretch")
    choice = st.selectbox("Spread", list(spreads.SPREADS))
    years = st.slider("History (years)", 1, 15, 5, key="spread_years")
    full = spreads.SPREADS[choice](prices).dropna()
    s = full[full.index >= full.index[-1] - pd.DateOffset(years=years)]
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s, name=choice)
    fig.add_scatter(x=s.index, y=full.rolling(252).mean().reindex(s.index), name="1Y average",
                    line=dict(dash="dot"))
    fig.update_layout(title=choice, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.area(spreads.zscore(full).reindex(s.index),
                            title="Z-score vs 1-year mean (beyond ±2 = stretched)")
                    .add_hline(y=2, line_dash="dot", line_color=RED)
                    .add_hline(y=-2, line_dash="dot", line_color=GREEN).update_layout(showlegend=False),
                    width="stretch")
    with st.expander("How to read these spreads"):
        st.markdown("""
- **Crack spreads**: refining margin (products minus crude). Wide cracks = strong product demand, refiners run hard.
- **Brent − WTI**: transatlantic arbitrage; drives US crude exports.
- **Soybean crush**: margin of turning beans into meal and oil; drives processors' demand for beans.
- **Gold / silver, gold / copper**: risk appetite gauges (precious vs industrial demand).
- **Soybean / corn**: US planting economics; a high ratio pushes acreage towards soybeans.
- **Oil / gas**: value of a barrel vs a MMBtu; energy parity is ~6, US gas usually trades far cheaper.
""")

# ================================================================== SEASONALITY
with tabs[3]:
    name = st.selectbox("Commodity", names, key="season_c")
    s = prices[name].dropna()
    stats_ = seasonality.seasonal_stats(s)
    cur_month = seasonality.MONTHS[prices.index[-1].month - 1]
    a, b = st.columns(2)
    a.metric(f"Average {cur_month} return", f"{stats_.at[cur_month, 'avg']:+.1%}")
    b.metric(f"{cur_month} positive in", f"{stats_.at[cur_month, 'hit_rate']:.0%} of years")
    st.plotly_chart(px.bar(stats_, y="avg", color=stats_["avg"] > 0,
                           color_discrete_map={True: GREEN, False: RED},
                           hover_data={"hit_rate": ":.0%", "median": ":.1%"},
                           title=f"{name}: average monthly return ({int(stats_['n_years'].max())} years)",
                           labels={"avg": "Average return", "index": ""}).update_yaxes(tickformat=".0%")
                    .update_layout(showlegend=False), width="stretch")
    path = seasonality.seasonal_path(s, years=10)
    fig = go.Figure()
    fig.add_scatter(x=path.index, y=path["p75"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=path.index, y=path["p25"], fill="tonexty", line=dict(width=0),
                    name="25–75% range", fillcolor="rgba(21,101,192,0.15)")
    fig.add_scatter(x=path.index, y=path["average"], name="10-year average", line=dict(color=BLUE))
    cy = [c for c in path.columns if c.isdigit()]
    if cy:
        fig.add_scatter(x=path.index, y=path[cy[0]], name=cy[0], line=dict(color=RED, width=3))
    fig.update_layout(title="Year-to-date path: this year vs the seasonal norm",
                      xaxis_title="Trading day of year", yaxis_tickformat=".0%", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.imshow(seasonality.monthly_returns(s).mul(100).round(1), text_auto=True, aspect="auto",
                              color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                              title="Monthly returns by year (%)"), width="stretch")

# ================================================================== POSITIONING
with tabs[4]:
    if not cot_ok:
        st.info("CFTC data unavailable right now.")
    else:
        lt = cot_sel.sort_values("cot_index")
        st.plotly_chart(px.bar(lt, x="cot_index", y=lt.index, orientation="h", color="positioning",
                               color_discrete_map={"Crowded long": RED, "Long": "#ef9a9a", "Neutral": GREY,
                                                   "Short": "#a5d6a7", "Crowded short": GREEN},
                               title=f"Managed-money COT index ({lookback // 52}-year range)",
                               labels={"cot_index": "COT index (0–100)", "y": ""})
                        .add_vline(x=90, line_dash="dot").add_vline(x=10, line_dash="dot"), width="stretch")
        st.dataframe(cot_sel.style.format({
            "date": "{:%d %b %Y}", "open_interest": "{:,.0f}", "mm_net": "{:+,.0f}", "mm_net_pct_oi": "{:+.1%}",
            "mm_net_chg_1w": "{:+,.0f}", "mm_net_chg_4w": "{:+,.0f}", "cot_index": "{:.0f}",
            "prod_net": "{:+,.0f}"}), width="stretch")

        cot_names = [n for n in names if n in set(cot_e["commodity"])]
        name = st.selectbox("Commodity", cot_names, key="cot_c")
        cc = cot_e[cot_e["commodity"] == name].set_index("date")
        years = st.slider("History (years)", 1, 16, 5, key="cot_years")
        cc = cc[cc.index >= cc.index[-1] - pd.DateOffset(years=years)]
        px_ = prices[name].reindex(cc.index, method="ffill")
        fig = go.Figure()
        fig.add_bar(x=cc.index, y=cc["mm_net"], name="Managed money net (contracts)",
                    marker_color=np.where(cc["mm_net"] >= 0, GREEN, RED))
        fig.add_scatter(x=cc.index, y=px_, name=f"Price ({BY_NAME[name].unit})", yaxis="y2",
                        line=dict(color="black"))
        fig.update_layout(title=f"{name}: speculative positioning vs price", hovermode="x unified",
                          yaxis2=dict(overlaying="y", side="right"), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.plotly_chart(px.line(cc[["mm_net", "prod_net", "swap_net"]].rename(columns={
            "mm_net": "Managed money", "prod_net": "Producers / merchants", "swap_net": "Swap dealers"}),
            title="Net positions by trader category (contracts)", labels={"value": "", "date": ""}),
            width="stretch")
        st.caption("Producers and merchants (physical hedgers) are usually net short: they sell forward "
                   "the goods they hold. Funds take the other side. Extremes in fund positioning often "
                   "precede reversals, which is what the backtest tab tests.")

# ================================================================== BACKTEST
with tabs[5]:
    if not cot_ok:
        st.info("CFTC data unavailable right now.")
    else:
        st.markdown("Does hedge-fund positioning predict commodity prices? Weekly strategies driven by the "
                    "CFTC report, traded the first day **after** publication (no look-ahead).")
        a, b, c = st.columns(3)
        strategy = a.selectbox("Strategy", list(backtest.STRATEGIES))
        cost = b.number_input("Transaction cost (bps per trade)", 0.0, 50.0, 5.0, 1.0)
        name = c.selectbox("Commodity", [n for n in names if n in set(cot_e["commodity"])], key="bt_c")
        st.caption(backtest.STRATEGIES[strategy])
        params = {}
        if strategy == "Contrarian at extremes":
            lo, hi = st.slider("Bands (go long below / short above)", 0, 100, (20, 80))
            params = {"lower": lo, "upper": hi}
        elif strategy == "Positioning momentum":
            params = {"k": st.slider("Look-back k (weeks)", 1, 12, 4)}

        bt = backtest.run(prices[name], cot_e[cot_e["commodity"] == name], strategy, cost, **params)
        s_stats = backtest.stats(bt["strategy_ret"], bt["position"])
        b_stats = backtest.stats(bt["asset_ret"])
        st.dataframe(pd.DataFrame({"Strategy": s_stats, "Buy & hold": b_stats}).T.style.format({
            "Total return": "{:+.0%}", "CAGR": "{:+.1%}", "Volatility": "{:.0%}", "Sharpe": "{:.2f}",
            "Max drawdown": "{:.0%}", "Hit rate": "{:.0%}", "Time in market": "{:.0%}", "Trades": "{:.0f}"},
            na_rep="–"), width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=bt.index, y=bt["strategy_equity"], name=strategy, line=dict(color=BLUE, width=2.5))
        fig.add_scatter(x=bt.index, y=bt["buy_hold_equity"], name="Buy & hold", line=dict(color=GREY))
        fig.update_layout(title=f"{name}: growth of 1 USD", yaxis_type="log", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        dd = pd.DataFrame({"Strategy": analytics.drawdown(bt["strategy_equity"]),
                           "Buy & hold": analytics.drawdown(bt["buy_hold_equity"])})
        st.plotly_chart(px.area(dd, title="Drawdown", labels={"value": "", "date": ""})
                        .update_yaxes(tickformat=".0%"), width="stretch")

        st.subheader("Predictive power of the COT index")
        pp = backtest.predictive_power(prices[name], cot_e[cot_e["commodity"] == name])
        x1, x2 = st.columns([1, 2])
        x1.dataframe(pp["ic"].rename("Rank IC").to_frame().style.format("{:+.3f}"), width="stretch")
        x1.caption("Spearman correlation between the COT index and forward returns. "
                   "Negative = contrarian signal (crowded longs underperform).")
        x2.plotly_chart(px.bar(pp["quintiles"].reset_index().melt(id_vars="cot_index"), x="cot_index",
                               y="value", color="variable", barmode="group",
                               title="Average forward return by COT-index quintile",
                               labels={"value": "Forward return", "cot_index": "", "variable": "Horizon"})
                        .update_yaxes(tickformat=".1%"), width="stretch")

        st.subheader("Same strategy on every commodity")
        cot_in = cot_e[cot_e["commodity"].isin(names)]
        sc = backtest.scan(prices, cot_in, strategy, cost, **params)
        st.dataframe(sc.style.format({"Sharpe": "{:.2f}", "CAGR": "{:+.1%}", "Max drawdown": "{:.0%}",
                                      "Hit rate": "{:.0%}", "Buy & hold Sharpe": "{:.2f}",
                                      "Excess Sharpe": "{:+.2f}"}).map(pct_color, subset=["Excess Sharpe"]),
                     width="stretch")
        port = backtest.portfolio(prices[names], cot_in, strategy, cost, **params)
        ps = backtest.stats(port["ret"])
        st.plotly_chart(px.line(port, y="equity",
                                title=f"Equal-weight portfolio across {len(sc)} commodities: "
                                      f"Sharpe {ps['Sharpe']:.2f}, CAGR {ps['CAGR']:+.1%}, "
                                      f"max drawdown {ps['Max drawdown']:.0%}",
                                labels={"equity": "Growth of 1 USD", "date": ""}), width="stretch")
        with st.expander("Methodology and caveats"):
            st.markdown("""
- **Data**: CFTC disaggregated COT (futures only) since 2010; Yahoo front-month continuous futures.
- **Timing**: positions as of Tuesday, published Friday; trades at the close of the next trading day.
- **Returns**: weekly, from execution price to the next execution price, minus costs on each change in position.
- **Caveats**: front-month continuous series include roll gaps (not roll-adjusted), no margin or financing
  costs, and parameters are chosen in-sample, so results are indicative only (~800 weeks per market).
""")

# ================================================================== VOLATILITY
with tabs[6]:
    st.dataframe(vols.style.format({"vol 1M": "{:.0%}", "vol 3M": "{:.0%}", "vol 1Y": "{:.0%}",
                                    "vol percentile 5Y": "{:.0%}"})
                 .bar(subset=["vol percentile 5Y"], color="#ef9a9a", vmin=0, vmax=1), width="stretch")
    picks = st.multiselect("Commodities", names, default=names[:4], key="vol_c")
    if picks:
        rv = analytics.realized_vol(prices[picks]).tail(756)
        st.plotly_chart(px.line(rv, title="1-month realised volatility (annualised)",
                                labels={"value": "", "Date": "", "variable": ""}).update_yaxes(tickformat=".0%"),
                        width="stretch")
    name = st.selectbox("Volatility cone", names, key="cone_c")
    cone = analytics.vol_cone(prices[name])
    fig = go.Figure()
    for col, dash in [("max", "dot"), ("p75", "dash"), ("median", "solid"), ("p25", "dash"), ("min", "dot")]:
        fig.add_scatter(x=cone.index, y=cone[col], name=col, line=dict(dash=dash, color=GREY))
    fig.add_scatter(x=cone.index, y=cone["current"], name="current", mode="lines+markers",
                    line=dict(color=RED, width=3))
    fig.update_layout(title=f"{name}: today's realised vol vs its 15-year distribution",
                      xaxis_title="Window (trading days)", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.imshow(analytics.correlation(prices[names]).round(2), text_auto=True,
                              color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto",
                              title="Correlation of weekly returns, last 12 months"), width="stretch")

# ================================================================== NEWS
with tabs[7]:
    topics = st.multiselect("Topics", list(all_topics()),
                            default=names[:6] + ["Trade finance", "Trading houses"])
    news = load_news(tuple(topics))
    if news.empty:
        st.info("News feed unavailable right now.")
    else:
        summ = sentiment_summary(news)
        st.plotly_chart(px.bar(summ.reset_index(), x="net", y="topic", orientation="h", color="tone",
                               color_discrete_map=TONE, title="Headline tone: bullish minus bearish headlines",
                               labels={"net": "Net tone", "topic": ""}), width="stretch")
        f1, f2 = st.columns(2)
        tone = f1.multiselect("Tone", ["Bullish", "Bearish", "Neutral"], default=["Bullish", "Bearish", "Neutral"])
        q = f2.text_input("Search headlines")
        shown = news[news["sentiment"].isin(tone)]
        if q:
            shown = shown[shown["title"].str.contains(q, case=False, regex=False)]
        for i, topic in enumerate([t for t in topics if t in set(shown["topic"])]):
            g = shown[shown["topic"] == topic]
            with st.expander(f"**{topic}** · {len(g)} headlines", expanded=i == 0):
                for _, n in g.iterrows():
                    when = f"{n['published']:%d %b %H:%M}" if pd.notna(n["published"]) else ""
                    dot = {"Bullish": "🟢", "Bearish": "🔴"}.get(n["sentiment"], "⚪")
                    st.markdown(f"{dot} [{n['title']}]({n['link']})  \n<small>{n['source']} · {when}</small>",
                                unsafe_allow_html=True)
        st.caption("Tone is a keyword-based tag on headlines (e.g. 'surge', 'shortage' vs 'slump', 'glut'): "
                   "a quick filter, not a forecast.")

# ================================================================== BRIEF
with tabs[8]:
    md = brief_markdown(prices[names], structure, cot_sel, load_news(tuple(names), 3), perf=perf)
    st.markdown(md)
    st.download_button("Download brief (Markdown)", md, file_name=f"brief_{prices.index[-1]:%Y-%m-%d}.md")
