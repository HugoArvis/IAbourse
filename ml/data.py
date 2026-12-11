"""Model dataset: labels joined with features, and the period split.

Periods (decided 2026-11-28):
  development  2010 to 2023, used for every choice (features, models,
               settings);
  holdout      2024 on, evaluated once at the end of phase 3.
The last GAP trading days of 2023 are dropped from development: their
labels use prices of 2024.
"""

import ctypes
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE = Path(__file__).resolve().parents[1] / "data_pipeline" / "cache"
HORIZONS = (5, 21)
HOLDOUT_START = pd.Timestamp("2024-01-01")
GAP = 25  # trading days between training and test (purge)
MARKET_FEATURES = ["mkt_ret_21", "mkt_vol_21", "dispersion_21"]
FAMILIES = {
    "price": [
        "mom_12_1",
        "mom_6_1",
        "rev_21",
        "rev_5",
        "ret_1",
        "vol_21",
        "vol_63",
        "vol_252",
        "beta_252",
        "ivol_63",
        "max_21",
        "skew_63",
        "dvol_21",
        "amihud_21",
        "volume_ratio",
        "high_52w",
        "sma_200",
        "overnight_21",
        "intraday_21",
        "range_21",
    ],
    "market": MARKET_FEATURES,
    "sector": [
        "ind_mom_12_1",
        "ind_rev_21",
        "rel_ind_mom_12_1",
        "rel_ind_rev_21",
    ],
    "pca": [
        "resid_rev_5",
        "resid_rev_21",
        "resid_mom_12_1",
        "ivol_pca_63",
        "r2_pca",
        "absorption_ratio",
    ],
    "peers": ["peer_rev_5", "peer_rev_21", "peer_mom_12_1", "rel_peer_21"],
    "fundamental": [
        "ep",
        "bm",
        "sp",
        "cfp",
        "log_mcap",
        "gp_assets",
        "roe",
        "roa",
        "op_margin",
        "accruals",
        "leverage",
        "asset_growth",
        "sales_growth",
        "earnings_change",
        "share_issuance",
        "sue",
        "days_since_report",
    ],
}
FEATURE_FILES = [
    "labels_residual.parquet",  # beta-adjusted labels (y_res_h)
    "features_price.parquet",
    "features_peer.parquet",
    "features_fundamental.parquet",
]


def release_memory() -> None:
    """Give freed memory back to the system (arrow pool, then glibc).

    Without it the process keeps ~3x the size of its tables.
    """
    pa.default_memory_pool().release_unused()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc (macOS, Windows): nothing to do
        pass


def read_lean(path: Path, names=None, filters=None) -> pd.DataFrame:
    """Read a parquet file with company_id as a category."""
    table = pq.read_table(
        path, columns=names, filters=filters, read_dictionary=["company_id"]
    )
    frame = table.to_pandas(self_destruct=True, split_blocks=True)
    del table
    release_memory()
    return frame


def row_key(frame: pd.DataFrame, companies) -> np.ndarray:
    """Integer key of (date, company): day x 10^4 + company code."""
    days = frame["date"].to_numpy().astype("datetime64[D]")
    codes = frame["company_id"].astype(companies).cat.codes.to_numpy()
    return days.astype(np.int64) * 10_000 + codes


def load_dataset(
    cache: Path = CACHE, columns=None, development_only: bool = False
) -> pd.DataFrame:
    """Labels and every feature file, one row per member-day.

    columns: features / labels to keep (date and company_id always
    kept); None keeps everything.
    development_only: keep the development period only (see
    `development`), filtered before the joins.

    Memory matters (5 GB machine): files are read through pyarrow with
    company_id as a category, joined on an integer key (day number x
    10^4 + company code) and the result is not sorted (every
    computation groups by date).
    """
    keys = ["date", "company_id"]
    filters = None

    def read(name):
        path = cache / name
        names = pq.read_schema(path).names
        if columns is not None:
            names = keys + [c for c in names if c in columns and c not in keys]
        return read_lean(path, names, filters)

    df = read("labels.parquet")
    if development_only:
        df = development(df)
        filters = [("date", "<=", df["date"].max())]
    companies = pd.CategoricalDtype(sorted(df["company_id"].unique()))

    df.index = row_key(df, companies)
    for name in FEATURE_FILES:
        if (cache / name).exists():
            features = read(name)
            features.index = row_key(features, companies)
            df = df.join(features.drop(columns=keys), how="inner")
            del features
            release_memory()
    df["company_id"] = df["company_id"].astype(companies)
    return df.reset_index(drop=True)


def stock_features(df: pd.DataFrame | None = None) -> list[str]:
    """Price and volume features of one stock (ranks)."""
    return list(FAMILIES["price"])


def features_of(*families: str) -> list[str]:
    """Columns of the given feature families, in order."""
    return [c for f in families for c in FAMILIES[f]]


def development(df: pd.DataFrame, gap: int = GAP) -> pd.DataFrame:
    """Rows of the development period whose labels end before 2024."""
    days = np.sort(df["date"].unique())
    before = days[days < HOLDOUT_START]
    last = before[-gap - 1]
    return df[df["date"] <= last]
