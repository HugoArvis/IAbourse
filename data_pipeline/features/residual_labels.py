"""Beta-adjusted labels: terciles of the return left after the market.

Notebook 07 showed that the model's lead came from beta: with labels on
raw excess returns, high-beta stocks fill the best third in rising
markets. These labels remove that part (decided 2026-12-11).

For (company, t) and horizon h, with the same window as labels.py
(open t+1 -> open t+1+h):
    resid = ret_h - beta * mkt_h
  - mkt_h: mean ret_h of the members labelled that day (the mean that
    labels.py subtracts), so mkt_h = ret_h - ex_h;
  - beta: beta_252 of price_features.py before ranking (daily returns,
    252 days, equal-weight market of the members), known at the close
    of t; a missing beta (under 80% of the window) counts as 1.
Then, as labels.py: excess over the date mean (`ex_res_h`) and its
tercile per date (`y_res_h`: 0 worst, 1 middle, 2 best).

Output: cache/labels_residual.parquet (same rows as labels.parquet;
also the raw `beta`, NaN when missing)
Usage: python data_pipeline/features/residual_labels.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.labels import HORIZONS, _tercile, member_mask  # noqa: E402
from features.price_features import (  # noqa: E402
    Roller,
    _beta_ivol,
    market_returns,
)

CACHE = ROOT / "cache"


def row_key(frame: pd.DataFrame, companies) -> np.ndarray:
    """Integer key of (date, company): day x 10^4 + company code
    (-1 for a company outside `companies`)."""
    days = frame["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    codes = frame["company_id"].astype(companies).cat.codes.to_numpy()
    return np.where(codes >= 0, days * 10_000 + codes, -1)


def raw_beta(panel: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Unranked beta_252 of every panel row (date, company_id, beta)."""
    p = panel[["date", "company_id", "ret"]].sort_values(
        ["company_id", "date"]
    )
    p = p.reset_index(drop=True)
    market = market_returns(p, member_mask(p, membership))
    m = p["date"].map(market)
    beta, _ = _beta_ivol(Roller(p["company_id"]), p["ret"], m, 252)
    out = p[["date", "company_id"]].copy()
    out["beta"] = beta.to_numpy(np.float32)
    return out


def build(labels: pd.DataFrame, beta: pd.DataFrame) -> pd.DataFrame:
    """Residual labels for the rows of labels.parquet.

    Rows are matched on an integer key (a merge of 2M rows on text keys
    needs too much memory).
    """
    companies = pd.CategoricalDtype(sorted(labels["company_id"].unique()))
    b_key = row_key(beta, companies)
    by_key = pd.Series(beta["beta"].to_numpy(), index=b_key)[b_key >= 0]
    out = labels[["date", "company_id"]].copy()
    b = by_key.reindex(row_key(out, companies)).to_numpy(np.float64)
    out["beta"] = b.astype(np.float32)  # raw beta_252 (NaN kept)
    out["beta_missing"] = np.isnan(b)
    b = np.nan_to_num(b, nan=1.0)
    for h in HORIZONS:
        ret = labels[f"ret_{h}"].to_numpy(np.float64)
        mkt = ret - labels[f"ex_{h}"].to_numpy(np.float64)
        resid = pd.Series(ret - b * mkt, index=out.index)
        ok = labels[f"y_{h}"].notna().to_numpy()
        ex, y = _tercile(resid[ok], out.loc[ok, "date"])
        out[f"ex_res_{h}"] = ex.reindex(out.index)
        out[f"y_res_{h}"] = y.reindex(out.index)
    return out


def main():
    columns = ["date", "company_id"] + [
        f"{c}_{h}" for h in HORIZONS for c in ("ret", "ex", "y")
    ]
    labels = pd.read_parquet(CACHE / "labels.parquet", columns=columns)
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet", columns=["date", "company_id", "ret"]
    )
    membership = pd.read_parquet(CACHE / "sp500_membership.parquet")
    beta = raw_beta(panel, membership)
    del panel
    out = build(labels, beta)
    out.to_parquet(CACHE / "labels_residual.parquet")

    print(
        f"{len(out):,} member-days, beta missing "
        f"{out['beta_missing'].mean():.2%}"
    )
    for h in HORIZONS:
        same = (out[f"y_res_{h}"] == labels[f"y_{h}"]).mean()
        corr = np.corrcoef(
            out[f"ex_res_{h}"].fillna(0), labels[f"ex_{h}"].fillna(0)
        )[0, 1]
        print(
            f"h={h:>2}: labelled {out[f'y_res_{h}'].notna().mean():.2%}, "
            f"same tercile as raw {same:.1%}, corr with raw excess "
            f"{corr:.2f}"
        )


if __name__ == "__main__":
    main()
