"""Model dataset: labels joined with features, and the period split.

Periods (decided 2026-11-28):
  development  2010 to 2023, used for every choice (features, models,
               settings);
  holdout      2024 on, evaluated once at the end of phase 3.
The last GAP trading days of 2023 are dropped from development: their
labels use prices of 2024.
"""

from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[1] / "data_pipeline" / "cache"
HORIZONS = (5, 21)
HOLDOUT_START = pd.Timestamp("2024-01-01")
GAP = 25  # trading days between training and test (purge)
MARKET_FEATURES = ["mkt_ret_21", "mkt_vol_21", "dispersion_21"]


def load_dataset(cache: Path = CACHE) -> pd.DataFrame:
    """Labels and price features, one row per member-day."""
    labels = pd.read_parquet(cache / "labels.parquet")
    features = pd.read_parquet(cache / "features_price.parquet")
    df = labels.merge(features, on=["date", "company_id"], how="inner")
    return df.sort_values(["date", "company_id"]).reset_index(drop=True)


def stock_features(df: pd.DataFrame) -> list[str]:
    """Feature columns of one stock (ranks), in file order."""
    label_cols = {"date", "company_id", "suspect_open"}
    label_cols |= {
        f"{k}_{h}" for k in ("ret", "ex", "y", "trunc") for h in HORIZONS
    }
    return [
        c
        for c in df.columns
        if c not in label_cols and c not in MARKET_FEATURES
    ]


def development(df: pd.DataFrame, gap: int = GAP) -> pd.DataFrame:
    """Rows of the development period whose labels end before 2024."""
    days = np.sort(df["date"].unique())
    before = days[days < HOLDOUT_START]
    last = before[-gap - 1]
    return df[df["date"] <= last]
