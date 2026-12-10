"""Morning brief in Markdown: movers, alerts, curve shape, positioning, headlines."""
from __future__ import annotations

import pandas as pd

from .analytics import performance_table, vol_table
from .universe import UNIVERSE

MOVE_ALERT = 0.03        # daily move >= 3%
VOL_PCTL_ALERT = 0.90    # 1M vol in the top decile of the last 5 years


def alerts(perf: pd.DataFrame, vol: pd.DataFrame, structure: pd.DataFrame | None = None,
           cot_latest: pd.DataFrame | None = None) -> list[str]:
    out = []
    for c in perf.index:
        if abs(perf.at[c, "1D"]) >= MOVE_ALERT:
            out.append(f"**{c}** moved {perf.at[c, '1D']:+.1%} on the day")
        if vol.at[c, "vol percentile 5Y"] >= VOL_PCTL_ALERT:
            out.append(f"**{c}** volatility at the {vol.at[c, 'vol percentile 5Y']:.0%} percentile of 5 years "
                       f"({vol.at[c, 'vol 1M']:.0%} annualised)")
        if perf.at[c, "vs 52w high"] > -0.01:
            out.append(f"**{c}** at a 52-week high")
        elif perf.at[c, "vs 52w low"] < 0.01:
            out.append(f"**{c}** at a 52-week low")
    if cot_latest is not None and not cot_latest.empty:
        for c, row in cot_latest.iterrows():
            if row["positioning"].startswith("Crowded"):
                out.append(f"**{c}** funds {row['positioning'].lower()} (COT index {row['cot_index']:.0f})")
    return out


def brief_markdown(prices: pd.DataFrame, structure: pd.DataFrame | None = None,
                   cot_latest: pd.DataFrame | None = None, news: pd.DataFrame | None = None,
                   perf: pd.DataFrame | None = None) -> str:
    """perf: optional performance table (e.g. with roll-free front-contract moves)."""
    names = [c.name for c in UNIVERSE if c.name in prices]
    p = prices[names]
    perf = perf.loc[names] if perf is not None else performance_table(p)
    vol = vol_table(p)
    lines = [f"# Commodity markets brief: {p.index[-1]:%A %d %B %Y}", ""]

    al = alerts(perf, vol, structure, cot_latest)
    lines += ["## Alerts", ""] + ([f"- {a}" for a in al] or ["- Nothing unusual today"]) + [""]

    lines += ["## Markets", "",
              "| Commodity | Last | 1D | 1W | 1M | YTD | Vol 1M | Curve | Funds |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    units = {c.name: c.unit for c in UNIVERSE}
    for c in perf.sort_values("1D", ascending=False).index:
        r = perf.loc[c]
        shape = structure.at[c, "shape"] if structure is not None and c in structure.index else "–"
        funds = cot_latest.at[c, "positioning"] if cot_latest is not None and c in cot_latest.index else "–"
        lines.append(f"| {c} | {r['last']:,.2f} {units[c]} | {r['1D']:+.1%} | {r['1W']:+.1%} | "
                     f"{r['1M']:+.1%} | {r['YTD']:+.1%} | {vol.at[c, 'vol 1M']:.0%} | {shape} | {funds} |")
    lines.append("")

    if news is not None and not news.empty:
        lines += ["## Headlines", ""]
        for topic, g in news.groupby("topic", sort=False):
            lines.append(f"**{topic}**")
            for _, n in g.head(3).iterrows():
                lines.append(f"- [{n['title']}]({n['link']}) ({n['source']}, {n['sentiment'].lower()})")
            lines.append("")
    return "\n".join(lines)
