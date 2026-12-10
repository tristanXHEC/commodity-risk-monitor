"""Commodity universe: tickers, contract months, units and CFTC codes.

Contract month codes: F Jan, G Feb, H Mar, J Apr, K May, M Jun,
                      N Jul, Q Aug, U Sep, V Oct, X Nov, Z Dec
"""
from __future__ import annotations

from dataclasses import dataclass, field

MONTH_CODES = "FGHJKMNQUVXZ"
ALL_MONTHS = MONTH_CODES


@dataclass(frozen=True)
class Commodity:
    name: str
    sector: str
    root: str                 # futures root symbol, e.g. CL
    exchange: str             # Yahoo suffix for single contracts, e.g. NYM
    unit: str                 # quote unit
    months: str = ALL_MONTHS  # listed / liquid contract months
    cftc_code: str | None = None
    news_query: str = ""
    keywords: tuple = field(default_factory=tuple)

    @property
    def continuous(self) -> str:
        """Yahoo ticker of the front-month continuous contract."""
        return f"{self.root}=F"

    def contract(self, month_code: str, year: int) -> str:
        return f"{self.root}{month_code}{year % 100:02d}.{self.exchange}"


UNIVERSE: list[Commodity] = [
    # Energy
    Commodity("WTI crude", "Energy", "CL", "NYM", "USD/bbl", cftc_code="067651",
              news_query="WTI crude oil price", keywords=("wti", "crude", "oil", "opec")),
    Commodity("Brent crude", "Energy", "BZ", "NYM", "USD/bbl", cftc_code="06765T",
              news_query="Brent crude oil price", keywords=("brent", "crude", "oil", "opec")),
    Commodity("Natural gas", "Energy", "NG", "NYM", "USD/MMBtu", cftc_code="023651",
              news_query="natural gas prices Henry Hub LNG", keywords=("natural gas", "lng", "henry hub")),
    Commodity("ULSD (diesel)", "Energy", "HO", "NYM", "USD/gal", cftc_code="022651",
              news_query="diesel gasoil prices", keywords=("diesel", "gasoil", "distillate", "heating oil")),
    Commodity("RBOB gasoline", "Energy", "RB", "NYM", "USD/gal", cftc_code="111659",
              news_query="gasoline prices RBOB refinery", keywords=("gasoline", "rbob", "refinery")),
    # Metals
    Commodity("Gold", "Metals", "GC", "CMX", "USD/oz", "GJMQVZ", "088691",
              news_query="gold price", keywords=("gold",)),
    Commodity("Silver", "Metals", "SI", "CMX", "USD/oz", "HKNUZ", "084691",
              news_query="silver price", keywords=("silver",)),
    Commodity("Copper", "Metals", "HG", "CMX", "USD/lb", "HKNUZ", "085692",
              news_query="copper price LME", keywords=("copper",)),
    Commodity("Platinum", "Metals", "PL", "NYM", "USD/oz", "FJNV", "076651",
              news_query="platinum price", keywords=("platinum",)),
    # Agriculture
    Commodity("Corn", "Agriculture", "ZC", "CBT", "USc/bu", "HKNUZ", "002602",
              news_query="corn prices harvest", keywords=("corn", "maize")),
    Commodity("Wheat", "Agriculture", "ZW", "CBT", "USc/bu", "HKNUZ", "001602",
              news_query="wheat prices", keywords=("wheat",)),
    Commodity("Soybeans", "Agriculture", "ZS", "CBT", "USc/bu", "FHKNQUX", "005602",
              news_query="soybean prices", keywords=("soybean", "soy")),
    Commodity("Sugar", "Softs", "SB", "NYB", "USc/lb", "HKNV", "080732",
              news_query="raw sugar prices", keywords=("sugar",)),
    Commodity("Coffee", "Softs", "KC", "NYB", "USc/lb", "HKNUZ", "083731",
              news_query="arabica coffee prices", keywords=("coffee", "arabica")),
    Commodity("Cocoa", "Softs", "CC", "NYB", "USD/t", "HKNUZ", "073732",
              news_query="cocoa prices", keywords=("cocoa",)),
    Commodity("Cotton", "Softs", "CT", "NYB", "USc/lb", "HKNZ", "033661",
              news_query="cotton prices", keywords=("cotton",)),
    Commodity("Live cattle", "Livestock", "LE", "CME", "USc/lb", "GJMQVZ", "057642",
              news_query="live cattle futures beef prices", keywords=("cattle", "beef")),
]

# Extra continuous tickers needed only for spreads (soybean crush)
AUX_TICKERS = {"Soybean meal": "ZM=F", "Soybean oil": "ZL=F"}

BY_NAME = {c.name: c for c in UNIVERSE}
SECTORS = list(dict.fromkeys(c.sector for c in UNIVERSE))


def by_sector(sector: str | None = None) -> list[Commodity]:
    return [c for c in UNIVERSE if sector in (None, "All", c.sector)]
