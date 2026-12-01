"""XBRL financial facts of each company (SEC companyfacts API).

For every CIK, the facts of the concepts below are reduced to one
parquet file in cache/xbrl/ (the raw JSON, 4-8 MB per company, is not
kept). Each row is one reported value:
  concept, rank (position of the tag in the concept's list, 0 = best),
  start, end (period; start is empty for balance-sheet items), val,
  filed (date of the SEC filing that reported it), form.
The same value is reported again in later filings (comparatives): the
first `filed` date is when it became public; a different value filed
later for the same period is a correction.

Usage: python data_pipeline/sources/xbrl.py   (resumable)
"""

import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sources import sec  # noqa: E402

CACHE = ROOT / "cache" / "xbrl"
VERSION = 2  # bump when CONCEPTS change: files are downloaded again
URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
# concept: (namespace, unit, tags in order of preference)
CONCEPTS = {
    "revenue": (
        "us-gaap",
        "USD",
        [
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueGoodsNet",
            "SalesRevenueServicesNet",
            "RevenuesNetOfInterestExpense",
        ],
    ),
    "net_income": (
        "us-gaap",
        "USD",
        [
            "NetIncomeLoss",
            "ProfitLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
        ],
    ),
    "gross_profit": ("us-gaap", "USD", ["GrossProfit"]),
    "cost_of_revenue": (
        "us-gaap",
        "USD",
        [
            "CostOfRevenue",
            "CostOfGoodsAndServicesSold",
            "CostOfGoodsSold",
            (
                "CostOfGoodsAndServiceExcluding"
                "DepreciationDepletionAndAmortization"
            ),
        ],
    ),
    "operating_income": ("us-gaap", "USD", ["OperatingIncomeLoss"]),
    "cfo": (
        "us-gaap",
        "USD",
        [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
    ),
    "eps": (
        "us-gaap",
        "USD/shares",
        [
            "EarningsPerShareDiluted",
            "EarningsPerShareBasicAndDiluted",
            "EarningsPerShareBasic",
        ],
    ),
    "assets": ("us-gaap", "USD", ["Assets"]),
    "equity": (
        "us-gaap",
        "USD",
        [
            "StockholdersEquity",
            (
                "StockholdersEquityIncludingPortion"
                "AttributableToNoncontrollingInterest"
            ),
        ],
    ),
    "liabilities": ("us-gaap", "USD", ["Liabilities"]),
    "shares": ("dei", "shares", ["EntityCommonStockSharesOutstanding"]),
    "shares_wavg": (
        "us-gaap",
        "shares",
        [
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic",
        ],
    ),
}
COLUMNS = ["concept", "rank", "start", "end", "val", "filed", "form"]


def reduce_facts(data: dict) -> pd.DataFrame:
    """Rows of the wanted concepts from a companyfacts JSON document."""
    frames = []
    facts = data.get("facts", {})
    for concept, (namespace, unit, tags) in CONCEPTS.items():
        for rank, tag in enumerate(tags):
            values = facts.get(namespace, {}).get(tag, {}).get("units", {})
            if unit not in values:
                continue
            df = pd.DataFrame(values[unit])
            df["concept"], df["rank"] = concept, rank
            if "start" not in df:
                df["start"] = None
            frames.append(df.reindex(columns=COLUMNS))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    for col in ("start", "end", "filed"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    out["val"] = out["val"].astype(float)
    out["rank"] = out["rank"].astype("int8")
    return out.dropna(subset=["end", "filed", "val"])


def company_facts(cik: int, fetch: bool = True) -> pd.DataFrame:
    """Reduced facts of one CIK (empty if the SEC has none)."""
    path = CACHE / f"{cik}.v{VERSION}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if not fetch:
        return pd.DataFrame(columns=COLUMNS)
    try:
        data = json.loads(sec.get(URL.format(cik=cik), cache=False))
    except requests.HTTPError as err:
        if err.response is None or err.response.status_code != 404:
            raise
        data = {}  # no XBRL facts (e.g. gone before 2009)
    facts = reduce_facts(data)
    CACHE.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(path)
    return facts


def company_ciks(membership: pd.DataFrame) -> dict[str, list[int]]:
    """CIKs of each company of the membership table."""
    out = {}
    for comp, ciks in zip(membership["company_id"], membership["ciks"]):
        ciks = [int(c) for c in ciks]
        if not ciks and comp.startswith("cik:"):
            ciks = [int(comp.split(":")[1])]
        out.setdefault(comp, [])
        out[comp] += [c for c in ciks if c not in out[comp]]
    return out


def main():
    membership = pd.read_parquet(ROOT / "cache" / "sp500_membership.parquet")
    labels = pd.read_parquet(
        ROOT / "cache" / "labels.parquet", columns=["company_id"]
    )
    wanted = set(labels["company_id"].unique())
    ciks = sorted(
        {
            c
            for comp, cs in company_ciks(membership).items()
            if comp in wanted
            for c in cs
        }
    )
    todo = [
        c for c in ciks if not (CACHE / f"{c}.v{VERSION}.parquet").exists()
    ]
    print(f"{len(ciks)} CIKs, {len(todo)} to download", flush=True)
    for i, cik in enumerate(todo, 1):
        facts = company_facts(cik)
        if i % 25 == 0 or i == len(todo):
            print(
                f"{i}/{len(todo)} (last: {cik}, {len(facts)} facts)",
                flush=True,
            )


if __name__ == "__main__":
    main()
