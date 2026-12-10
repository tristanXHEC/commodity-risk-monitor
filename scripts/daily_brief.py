"""Generate the daily brief (run every weekday morning by GitHub Actions).

Writes briefs/YYYY-MM-DD.md and briefs/latest.md.
Usage:  python scripts/daily_brief.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import cot as cotlib  # noqa: E402
from src.brief import brief_markdown  # noqa: E402
from src.curves import front_contract_moves, structure_table  # noqa: E402
from src.analytics import performance_table  # noqa: E402
from src.data import continuous_prices, curve_history, fetch_cot  # noqa: E402
from src.news import get_news  # noqa: E402
from src.universe import UNIVERSE  # noqa: E402


def main() -> None:
    prices = continuous_prices(years=6)
    names = [c.name for c in UNIVERSE]
    perf = performance_table(prices[names])
    try:
        hist = curve_history(UNIVERSE, n_months=14, period="1mo")
        structure = structure_table(hist, names)
        front = front_contract_moves(hist, names)
        for col in ("last", "1D", "1W"):  # roll-free short-term moves
            perf[col] = front[col].reindex(perf.index).fillna(perf[col])
    except Exception:
        structure = None
    try:
        cot_latest = cotlib.latest_table(cotlib.enrich(fetch_cot(since="2020-01-01")))
    except Exception:
        cot_latest = None
    md = brief_markdown(prices, structure, cot_latest, get_news(per_topic=3), perf=perf)
    md += "\n---\n*Sources: Yahoo Finance (futures), CFTC (Commitments of Traders), Google News.*\n"
    out = ROOT / "briefs"
    out.mkdir(exist_ok=True)
    (out / f"{prices.index[-1]:%Y-%m-%d}.md").write_text(md)
    (out / "latest.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
