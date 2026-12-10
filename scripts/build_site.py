"""Build a static, self-contained snapshot of the dashboard: docs/index.html.

Run every weekday by GitHub Actions; served by GitHub Pages (Settings > Pages >
branch main, folder /docs). Usage:  python scripts/build_site.py
"""
from __future__ import annotations

import html
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import analytics, backtest, curves, spreads  # noqa: E402
from src import cot as cotlib  # noqa: E402
from src.brief import alerts  # noqa: E402
from src.data import continuous_prices, curve_history, fetch_cot  # noqa: E402
from src.news import get_news  # noqa: E402
from src.seasonality import MONTHS, seasonal_stats  # noqa: E402
from src.universe import BY_NAME, UNIVERSE  # noqa: E402

TEAL, RED, GREEN, GREY = "#0b5d63", "#c0392b", "#2e7d32", "#8a8f98"
CURVE_SET = ["WTI crude", "Brent crude", "Natural gas", "Gold", "Copper", "Corn", "Soybeans", "Coffee"]
REPO = "https://github.com/tristanXHEC/commodity-risk-monitor"


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", size=12, color="#7d838c"),
                      title_font=dict(size=14), legend=dict(orientation="h", y=-0.15), hovermode="closest")
    fig.update_xaxes(gridcolor="rgba(128,128,128,.15)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.15)", zeroline=False)
    return fig


def div(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False,
                                                                         "responsive": True})


def pct(v, d=1, sign=True):
    if pd.isna(v):
        return "–"
    return f"{v:+.{d}%}" if sign else f"{v:.{d}%}"


def cls(v):
    return "" if pd.isna(v) or v == 0 else ("up" if v > 0 else "dn")


# ------------------------------------------------------------------ build
def build() -> str:
    names = [c.name for c in UNIVERSE]
    prices = continuous_prices(years=15)
    hist = curve_history(UNIVERSE, n_months=14, period="3mo")
    structure = curves.structure_table(hist, names)
    front = curves.front_contract_moves(hist, names)
    perf = analytics.performance_table(prices[names])
    for col in ("last", "1D", "1W"):
        perf[col] = front[col].reindex(perf.index).fillna(perf[col])
    vols = analytics.vol_table(prices[names])
    cot_e = cotlib.enrich(fetch_cot(since="2010-01-01"), 156)
    cot_latest = cotlib.latest_table(cot_e)
    news = get_news(per_topic=4)
    asof = prices.index[-1]

    # ---------------- alerts
    al = alerts(perf, vols, structure, cot_latest)
    al_html = "".join(f"<li>{esc(a).replace('**', '')}</li>" for a in al) or "<li>Nothing unusual today</li>"

    # ---------------- market table
    rows = []
    for c in perf.sort_values("1D", ascending=False).index:
        p, u = perf.loc[c], BY_NAME[c].unit
        shape = structure["shape"].get(c, "–") if not structure.empty else "–"
        ry = structure["roll_yield_ann"].get(c) if not structure.empty else None
        funds = cot_latest["positioning"].get(c, "–")
        idx = cot_latest["cot_index"].get(c)
        rows.append(
            f"<tr><td>{esc(c)}<small>{esc(BY_NAME[c].sector)}</small></td>"
            f"<td class=n>{p['last']:,.2f}<small>{esc(u)}</small></td>"
            + "".join(f"<td class='n {cls(p[k])}'>{pct(p[k])}</td>" for k in ["1D", "1W", "1M", "YTD", "1Y"])
            + f"<td class=n>{pct(vols.at[c, 'vol 1M'], 0, False)}</td>"
            f"<td><span class='tag {esc(shape.lower())}'>{esc(shape)}</span></td>"
            f"<td class='n {cls(ry)}'>{pct(ry)}</td>"
            f"<td>{esc(funds)}<small>{'' if pd.isna(idx) else f'COT {idx:.0f}'}</small></td></tr>")
    table = "".join(rows)

    # ---------------- heatmap
    hm = perf[["1D", "1W", "1M", "3M", "YTD", "1Y"]].mul(100).round(1)
    f_hm = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, colorscale="RdYlGn", zmid=0,
                                text=hm.values, texttemplate="%{text:+.1f}", showscale=False))
    f_hm.update_yaxes(autorange="reversed")
    f_hm = style(f_hm, 560).update_layout(title="Performance (%)")

    # ---------------- curves (small multiples, today vs 1M ago)
    curve_divs = []
    last_date = hist["date"].max()
    for c in CURVE_SET:
        fig = go.Figure()
        for label, off, dash, col in [("Today", 0, "solid", TEAL), ("1 month ago", 30, "dot", GREY)]:
            cv = curves.live_curve(hist, c, on=last_date - pd.Timedelta(days=off))
            if len(cv) >= 2:
                fig.add_scatter(x=cv["delivery"], y=cv["price"], name=label, mode="lines+markers",
                                line=dict(dash=dash, color=col, width=2.5 if off == 0 else 1.5),
                                marker=dict(size=5), hovertext=cv["ticker"])
        shape = structure["shape"].get(c, "") if not structure.empty else ""
        style(fig, 260).update_layout(title=f"{c} · {shape}", showlegend=False)
        curve_divs.append(div(fig))
    s_ry = structure.sort_values("roll_yield_ann")
    f_ry = go.Figure(go.Bar(x=s_ry["roll_yield_ann"], y=s_ry.index, orientation="h",
                            marker_color=[GREEN if v > 0 else RED for v in s_ry["roll_yield_ann"]]))
    f_ry = style(f_ry, 520).update_layout(title="Annualised roll yield (backwardation +, contango −)")
    f_ry.update_xaxes(tickformat=".0%")

    # ---------------- spreads
    sp = spreads.spread_table(prices)
    sp_rows = "".join(
        f"<tr><td>{esc(k)}</td><td class=n>{r['last']:,.2f}</td><td class='n {cls(r['1M change'])}'>"
        f"{r['1M change']:+,.2f}</td><td class=n>{r['1Y mean']:,.2f}</td><td class=n>{r['z-score 1Y']:+.2f}</td>"
        f"<td class=n>{r['5Y percentile']:.0%}</td></tr>" for k, r in sp.iterrows())
    crack = spreads.crack_321(prices).dropna().tail(1260).resample("W").last()
    f_cr = style(go.Figure(go.Scatter(x=crack.index, y=crack, line=dict(color=TEAL), fill="tozeroy",
                                      fillcolor="rgba(11,93,99,.12)")), 300)
    f_cr.update_layout(title="3-2-1 crack spread, USD/bbl (5 years)")
    gs = spreads.gold_silver(prices).dropna().tail(1260).resample("W").last()
    f_gs = style(go.Figure(go.Scatter(x=gs.index, y=gs, line=dict(color=RED))), 300)
    f_gs.update_layout(title="Gold / silver ratio (5 years)")

    # ---------------- positioning
    ct = cot_latest.sort_values("cot_index")
    colors = [RED if v >= 90 else GREEN if v <= 10 else GREY for v in ct["cot_index"]]
    f_cot = go.Figure(go.Bar(x=ct["cot_index"], y=ct.index, orientation="h", marker_color=colors))
    f_cot.add_vline(x=90, line_dash="dot", line_color=RED).add_vline(x=10, line_dash="dot", line_color=GREEN)
    f_cot = style(f_cot, 520).update_layout(title=f"Hedge-fund COT index, 3-year range "
                                                  f"(report of {cot_e['date'].max():%d %b %Y})")
    f_cot.update_xaxes(range=[0, 100])

    # ---------------- backtest
    strat = "Contrarian (scaled)"
    sc = backtest.scan(prices, cot_e, strat, 5)
    port = backtest.portfolio(prices, cot_e, strat, 5)
    ps = backtest.stats(port["ret"])
    f_bt = style(go.Figure(go.Scatter(x=port.index, y=port["equity"], line=dict(color=TEAL, width=2.5))), 320)
    f_bt.update_layout(title=f"Fade-the-crowd portfolio, {len(sc)} markets: Sharpe {ps['Sharpe']:.2f}, "
                             f"CAGR {ps['CAGR']:+.1%}, max drawdown {ps['Max drawdown']:.0%}")
    bt_rows = "".join(
        f"<tr><td>{esc(k)}</td><td class=n>{r['Sharpe']:.2f}</td><td class='n {cls(r['CAGR'])}'>{r['CAGR']:+.1%}"
        f"</td><td class=n>{r['Max drawdown']:.0%}</td><td class=n>{r['Buy & hold Sharpe']:.2f}</td>"
        f"<td class='n {cls(r['Excess Sharpe'])}'>{r['Excess Sharpe']:+.2f}</td></tr>" for k, r in sc.iterrows())

    # ---------------- seasonality and volatility
    month = MONTHS[asof.month - 1]
    seas = pd.Series({c: seasonal_stats(prices[c]).at[month, "avg"] for c in names}).sort_values()
    f_se = go.Figure(go.Bar(x=seas.values, y=seas.index, orientation="h",
                            marker_color=[GREEN if v > 0 else RED for v in seas.values]))
    f_se = style(f_se, 520).update_layout(title=f"Average {month} return, last 15 years")
    f_se.update_xaxes(tickformat=".0%")
    corr = analytics.correlation(prices[names]).round(2)
    f_co = style(go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale="RdBu",
                                      zmin=-1, zmax=1, showscale=False, text=corr.values,
                                      texttemplate="%{text:.1f}")), 560)
    f_co.update_layout(title="Correlation of weekly returns, last 12 months")
    f_co.update_yaxes(autorange="reversed")

    # ---------------- news
    news_html = []
    for topic, g in news.groupby("topic", sort=False):
        items = "".join(
            f"<li class='{esc(n['sentiment'].lower())}'><a href='{esc(n['link'])}'>{esc(n['title'])}</a>"
            f"<small>{esc(n['source'])}</small></li>" for _, n in g.head(4).iterrows())
        news_html.append(f"<div class=nb><h4>{esc(topic)}</h4><ul>{items}</ul></div>")

    built = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")
    top, bot = perf["1D"].idxmax(), perf["1D"].idxmin()
    n_back = int((structure["shape"] == "Backwardation").sum())
    n_crowd = int(cot_latest["positioning"].str.startswith("Crowded").sum())

    return TEMPLATE.format(
        plotly=get_plotlyjs_version(), asof=f"{asof:%A %d %B %Y}", built=built, repo=REPO,
        top=esc(top), top_v=pct(perf.at[top, "1D"], 2), bot=esc(bot), bot_v=pct(perf.at[bot, "1D"], 2),
        n_back=n_back, n_struct=len(structure), n_crowd=n_crowd, n=len(names),
        alerts=al_html, table=table, heatmap=div(f_hm), curves="".join(f"<div>{d}</div>" for d in curve_divs),
        roll=div(f_ry), spreads=sp_rows, crack=div(f_cr), gs=div(f_gs), cot=div(f_cot), bt=div(f_bt),
        bt_rows=bt_rows, seas=div(f_se), corr=div(f_co), news="".join(news_html),
    )


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Commodity Markets Monitor</title>
<meta name="claude:search" content="Daily dashboard of 17 commodity futures markets: performance, futures curves and roll yield, spreads, hedge-fund positioning from the CFTC, a backtest of positioning signals, seasonality, correlations and headlines. A one-page market bulletin in the style of a financial newspaper's data desk.">
<script src="https://cdn.plot.ly/plotly-{plotly}.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Libre+Caslon+Text:wght@400;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* VOICE: a central bank market bulletin, calm and exact
   IDEA: the morning commodities page of a financial daily
   PICTURE: the cross-market table and the futures curves
   COLOUR and TYPE: white, ink, deep teal; Libre Caslon titles, Inter text
   LAYOUT: headline figures, then sections down the page, charts in a grid */
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#0d1416);--ink:light-dark(#14161a,#e6eaec);--mute:light-dark(#5f6670,#9aa3ab);--rule:light-dark(#e3e6ea,#23303a);--teal:light-dark(#0b5d63,#4fb3b9);--up:light-dark(#1e7a35,#5cc77a);--dn:light-dark(#b3261e,#ff7b72);--soft:light-dark(#f4f7f7,#13201f)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
h1,h2{{font-family:"Libre Caslon Text",Georgia,serif;font-weight:400;line-height:1.08;text-wrap:balance;margin:0}}
h1{{font-size:clamp(32px,5vw,52px)}}h2{{font-size:clamp(24px,3vw,32px);margin-bottom:6px}}
.band{{padding:clamp(28px,4vw,56px) max(5vw,16px);max-width:1340px;margin:0 auto}}
.band+.band{{border-top:1px solid var(--rule)}}
.lede{{color:var(--mute);max-width:68ch;margin:6px 0 18px}}
small{{display:block;color:var(--mute);font-size:13px}}
.up{{color:var(--up)}}.dn{{color:var(--dn)}}
a{{color:var(--teal)}}
@media (prefers-reduced-motion:reduce){{*,*::before,*::after{{animation:none!important;transition:none!important}}}}
</style></head><body>

<style>
header{{background:var(--teal);color:#fff}}header .band{{display:grid;gap:22px}}
header p{{margin:0;opacity:.85}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1px;background:rgba(255,255,255,.25);border:1px solid rgba(255,255,255,.25)}}
.kpis div{{background:var(--teal);padding:14px 16px}}.kpis b{{display:block;font:400 26px/1.1 "Libre Caslon Text",serif}}
.kpis span{{font-size:13px;opacity:.85}}
nav.scroll{{display:flex;gap:18px;overflow-x:auto;white-space:nowrap;font-size:14px}}nav a{{color:#fff;opacity:.9}}
</style>
<header><div class="band">
<p>Commodity Markets Monitor · prices of {asof}</p>
<h1>The morning commodities page, built from public data in Python</h1>
<div class="kpis">
<div><b>{top}</b><span>top gainer, {top_v}</span></div>
<div><b>{bot}</b><span>top loser, {bot_v}</span></div>
<div><b>{n_back} / {n_struct}</b><span>curves in backwardation</span></div>
<div><b>{n_crowd}</b><span>crowded hedge-fund positions</span></div>
</div>
<nav class="scroll"><a href="#markets">Markets</a><a href="#curves">Curves</a><a href="#spreads">Spreads</a><a href="#positioning">Positioning</a><a href="#backtest">Backtest</a><a href="#seasonality">Seasonality</a><a href="#news">News</a><a href="{repo}">Source code</a></nav>
</div></header>

<style>
.alerts{{background:var(--soft);border-left:3px solid var(--teal);padding:12px 18px;margin:0 0 22px}}.alerts ul{{margin:6px 0 0;padding-left:18px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th{{text-align:left;font-weight:600;color:var(--mute);font-size:12px;border-bottom:1px solid var(--ink);padding:6px 8px}}
td{{border-bottom:1px solid var(--rule);padding:7px 8px;vertical-align:top}}td small{{font-size:11px}}.n{{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
th.n{{text-align:right}}.scroll{{overflow-x:auto}}
.tag{{font-size:12px;padding:2px 8px;border-radius:10px;background:var(--soft);white-space:nowrap}}.tag.backwardation{{color:var(--up)}}.tag.contango{{color:var(--dn)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px}}
.grid4{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}}
</style>
<section class="band" id="markets">
<h2>Markets</h2><p class="lede">Daily and weekly moves are measured on the front contract, so roll dates do not distort them. Curve shape and roll yield come from every listed contract; fund positioning from the latest CFTC report.</p>
<div class="alerts"><b>Alerts</b><ul>{alerts}</ul></div>
<div class="scroll"><table><thead><tr><th>Commodity</th><th class=n>Last</th><th class=n>1D</th><th class=n>1W</th><th class=n>1M</th><th class=n>YTD</th><th class=n>1Y</th><th class=n>Vol 1M</th><th>Curve</th><th class=n>Roll yield</th><th>Funds</th></tr></thead><tbody>{table}</tbody></table></div>
<div class="grid" style="margin-top:20px"><div>{heatmap}</div><div>{corr}</div></div>
</section>

<section class="band" id="curves">
<h2>Futures curves</h2><p class="lede">Teal: today. Grey dots: one month ago. A downward-sloping curve (backwardation) signals tight prompt supply and pays a long position to roll; an upward slope (contango) signals ample stocks.</p>
<div class="grid4">{curves}</div>
<div style="margin-top:16px">{roll}</div>
</section>

<section class="band" id="spreads">
<h2>Spreads and ratios</h2><p class="lede">Refining margins, arbitrage and relative value. A z-score beyond ±2 means the spread is stretched against its one-year average.</p>
<div class="scroll"><table><thead><tr><th>Spread</th><th class=n>Last</th><th class=n>1M change</th><th class=n>1Y mean</th><th class=n>Z-score</th><th class=n>5Y percentile</th></tr></thead><tbody>{spreads}</tbody></table></div>
<div class="grid" style="margin-top:16px"><div>{crack}</div><div>{gs}</div></div>
</section>

<section class="band" id="positioning">
<h2>Hedge-fund positioning</h2><p class="lede">COT index: where managed money's net position sits in its three-year range. Above 90 the trade is crowded long, below 10 crowded short; both often precede reversals.</p>
{cot}
</section>

<section class="band" id="backtest">
<h2>Does fading the crowd pay?</h2><p class="lede">Weekly strategy since 2010: position proportional to how far funds sit from neutral, against them. Trades execute the first day after the Friday publication, with 5 bp costs. Indicative only: front-month series are not roll-adjusted and parameters are in-sample.</p>
{bt}
<div class="scroll"><table><thead><tr><th>Commodity</th><th class=n>Sharpe</th><th class=n>CAGR</th><th class=n>Max drawdown</th><th class=n>Buy &amp; hold Sharpe</th><th class=n>Excess Sharpe</th></tr></thead><tbody>{bt_rows}</tbody></table></div>
</section>

<section class="band" id="seasonality">
<h2>Seasonality</h2><p class="lede">How each market has behaved in the current month over the last fifteen years.</p>
{seas}
</section>

<style>
.news{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px 28px}}
.nb h4{{margin:0 0 6px;font-size:15px;border-bottom:1px solid var(--ink);padding-bottom:4px}}
.nb ul{{list-style:none;margin:0;padding:0}}.nb li{{padding:6px 0 6px 12px;border-left:3px solid var(--rule);margin-bottom:6px;font-size:14px;line-height:1.35}}
.nb li.bullish{{border-color:var(--up)}}.nb li.bearish{{border-color:var(--dn)}}.nb a{{color:var(--ink);text-decoration:none}}.nb a:hover{{text-decoration:underline}}
footer{{color:var(--mute);font-size:13px}}
</style>
<section class="band" id="news">
<h2>Headlines</h2><p class="lede">By market, filtered for relevance. Green edge: bullish wording; red: bearish; grey: neutral.</p>
<div class="news">{news}</div>
</section>

<footer class="band">Built {built} by a Python pipeline: Yahoo Finance futures, CFTC Commitments of Traders, Google News. Code, methodology and the interactive version: <a href="{repo}">{repo}</a>. By Tristan Darley.</footer>

</body></html>
"""


if __name__ == "__main__":
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(build(), encoding="utf-8")
    print(f"Wrote {out / 'index.html'}")
