"""Industry of each company: SEC SIC code -> Fama-French 12 industries.

The SIC code comes from the SEC submissions file of the company's most
recent CIK. It is the *current* code, not the one of each past date;
changes are rare (mergers, reorganizations), so the bias is small.

The SIC -> industry table is Kenneth French's Siccodes12 file; codes
outside every range belong to "Other".
"""

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

from sources import sec

RAW = Path(__file__).resolve().parents[1] / "cache" / "raw"
FF12_TXT = RAW / "Siccodes12.txt"
FF12_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "Siccodes12.zip"
)
OTHER = "Other"


def ff12_ranges() -> pd.DataFrame:
    """SIC ranges of the 12 industries (columns lo, hi, industry)."""
    if not FF12_TXT.exists():
        archive = requests.get(FF12_URL, timeout=60).content
        text = zipfile.ZipFile(io.BytesIO(archive)).read("Siccodes12.txt")
        RAW.mkdir(parents=True, exist_ok=True)
        FF12_TXT.write_bytes(text)
    rows, industry = [], None
    for line in FF12_TXT.read_text(encoding="latin-1").splitlines():
        head = re.match(r"^\s*\d+\s+(\w+)\s", line)
        span = re.match(r"^\s*(\d{4})-(\d{4})\s*$", line)
        if head:
            industry = head.group(1)
        elif span and industry:
            rows.append((int(span.group(1)), int(span.group(2)), industry))
    return pd.DataFrame(rows, columns=["lo", "hi", "industry"])


def ff12(sic, ranges: pd.DataFrame) -> str:
    """Fama-French 12 industry of one SIC code."""
    if pd.isna(sic):
        return OTHER
    hit = ranges[(ranges["lo"] <= int(sic)) & (ranges["hi"] >= int(sic))]
    return hit["industry"].iloc[0] if len(hit) else OTHER


def company_sic(ciks) -> float:
    """SIC code of the most recent CIK of a company that has one."""
    for cik in reversed([int(c) for c in ciks]):
        url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
        sic = json.loads(sec.get(url)).get("sic")
        if sic:
            return float(sic)
    return float("nan")


def company_industries(membership: pd.DataFrame) -> pd.DataFrame:
    """One row per company: sic, industry (Fama-French 12)."""
    ranges = ff12_ranges()
    companies = membership.drop_duplicates("company_id")
    rows = []
    for comp, ciks in zip(companies["company_id"], companies["ciks"]):
        if len(ciks) == 0 and comp.startswith("cik:"):
            ciks = [comp.split(":")[1]]
        sic = company_sic(ciks)
        rows.append((comp, sic, ff12(sic, ranges)))
    return pd.DataFrame(rows, columns=["company_id", "sic", "industry"])
