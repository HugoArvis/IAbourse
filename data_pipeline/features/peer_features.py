"""Sector, PCA and peer-group features, known at the close of day t.

Rules (decided 2026-11-29):
  - sector = Fama-French 12 industry of the current SEC SIC code;
  - PCA on daily returns, 252-day window, 5 factors, re-estimated at
    each month end with data up to that day, used until the next one;
  - peer groups = k-means (12 groups) on the PCA exposures, re-estimated
    monthly with the PCA;
  - the sector itself is not a feature (only features built from it);
  - stock features are ranked among the members of the day, the market
    feature stays raw; rolling features need 80% of their window.

PCA at a month end e (members of e with 80% of the window):
  standardized returns -> SVD -> factor returns F (window x 5); every
  company with 80% of the window (member or not) gets its exposures B
  and R2 by regressing its returns on [1, F]. On each day t, the factor
  returns are estimated by a cross-sectional regression of the members'
  returns on [1, B] (latest B of a month end <= t); the residual return
  is the part the factors do not explain.

Peer and sector means are equal-weight means of the members' returns of
the day, leaving the stock itself out.

Features:
  ind_mom_12_1, ind_rev_21    sector momentum (t-252 -> t-21), 21 days
  rel_ind_mom_12_1, rel_ind_rev_21   stock minus sector (log returns)
  resid_rev_5, resid_rev_21   sum of residual returns, 5 / 21 days
  resid_mom_12_1              sum of residual returns, t-251 -> t-21
  ivol_pca_63                 std of residual returns, 63 days
  r2_pca                      share of variance explained by the factors
  peer_rev_5, peer_rev_21, peer_mom_12_1   same for the k-means group
  rel_peer_21                 stock minus peers, 21 days (log returns)
  absorption_ratio            variance share of the 5 factors (raw)

Output: cache/features_peer.parquet
Usage: python data_pipeline/features/peer_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.labels import START, member_mask  # noqa: E402
from features.price_features import Roller  # noqa: E402
from sources.industries import company_industries  # noqa: E402

CACHE = ROOT / "cache"
WINDOW = 252
N_FACTORS = 5
N_GROUPS = 12
MIN_FRAC = 0.8
MARKET_FEATURES = ["absorption_ratio"]


def month_ends(days: pd.DatetimeIndex, first: pd.Timestamp):
    """Last trading day of each month, from the month before `first`.

    The last day of the data counts only if the next business day is in
    another month: the calendar is known in advance, so a month end
    never depends on how far the data go. (Weekdays only: a holiday on
    the last business day of a month would shift that month end.)
    """
    s = pd.Series(days, index=days)
    ends = s.groupby([days.year, days.month]).max()
    ends = pd.DatetimeIndex(ends.to_numpy())
    last = ends[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:
        ends = ends[:-1]  # month not finished yet
    return ends[ends >= first - pd.offsets.MonthBegin(2)]


def estimate(window: pd.DataFrame, members: np.ndarray):
    """PCA of one window (days x companies, NaN = no return).

    Returns exposures B (companies x factors), R2 per company and the
    absorption ratio; companies with < 80% of the window are dropped.
    """
    enough = window.notna().mean() >= MIN_FRAC
    fit_cols = window.columns[enough & members]
    z = window[fit_cols]
    z = ((z - z.mean()) / z.std()).fillna(0).to_numpy()
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    absorption = (s[:N_FACTORS] ** 2).sum() / (s**2).sum()
    factors = z @ vt[:N_FACTORS].T  # window x factors
    x = np.column_stack([np.ones(len(window)), factors])

    cols = window.columns[enough]
    exposures = np.full((len(cols), N_FACTORS), np.nan)
    r2 = np.full(len(cols), np.nan)
    for j, col in enumerate(cols):
        y = window[col].to_numpy()
        ok = ~np.isnan(y)
        coef, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
        resid = y[ok] - x[ok] @ coef
        exposures[j] = coef[1:]
        r2[j] = 1 - resid.var() / y[ok].var()
    return (
        pd.DataFrame(exposures, index=cols),
        pd.Series(r2, index=cols),
        absorption,
    )


def groups(exposures: pd.DataFrame, members: pd.Index) -> pd.Series:
    """k-means groups on standardized exposures, fitted on members."""
    z = (exposures - exposures.mean()) / exposures.std()
    fit = z.loc[z.index.intersection(members)]
    km = KMeans(N_GROUPS, n_init=10, random_state=0).fit(fit.to_numpy())
    return pd.Series(km.predict(z.to_numpy()), index=z.index)


def monthly_models(
    returns: pd.DataFrame, member: pd.DataFrame, first: pd.Timestamp
) -> dict:
    """PCA exposures, R2, groups and absorption at each month end."""
    models = {}
    days = returns.index
    for end in month_ends(days, first):
        i = days.get_loc(end)
        if i + 1 < WINDOW:
            continue
        window = returns.iloc[i + 1 - WINDOW : i + 1]
        members = member.loc[end].to_numpy()
        exposures, r2, absorption = estimate(window, members)
        member_ids = returns.columns[members]
        models[end] = {
            "B": exposures,
            "r2": r2,
            "group": groups(exposures, member_ids),
            "absorption": absorption,
        }
    return models


def residuals(returns, member, models) -> pd.DataFrame:
    """Residual return of each company and day.

    NaN for companies without exposures.
    """
    out = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    ends = sorted(models)
    for t in returns.index:
        k = np.searchsorted(ends, t, side="right") - 1
        if k < 0:
            continue
        b = models[ends[k]]["B"]
        r = returns.loc[t, b.index]
        fit = r.notna() & member.loc[t, b.index]
        if fit.sum() <= N_FACTORS + 1:
            continue
        x = np.column_stack([np.ones(len(b)), b.to_numpy()])
        coef, *_ = np.linalg.lstsq(
            x[fit.to_numpy()], r[fit].to_numpy(), rcond=None
        )
        out.loc[t, b.index] = r.to_numpy() - x @ coef
    return out


def leave_one_out_mean(returns, member, group) -> pd.DataFrame:
    """Equal-weight mean return of the other members of the same group.

    group: DataFrame (days x companies) of group labels (NaN = none).
    """
    r = returns.where(member)
    out = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for g in pd.unique(group.to_numpy().ravel()):
        if pd.isna(g):
            continue
        in_g = group == g
        total = r.where(in_g).sum(axis=1)
        count = r.where(in_g).notna().sum(axis=1)
        own = r.where(in_g).fillna(0)
        own_n = r.where(in_g).notna().astype(int)
        peers = count.to_numpy()[:, None] - own_n
        mean = (total.to_numpy()[:, None] - own) / peers.where(peers > 0)
        out = out.where(~in_g, mean)
    return out


def _long(wide: pd.DataFrame, name: str) -> pd.Series:
    s = wide.stack(future_stack=True)
    s.index.names = ["date", "company_id"]
    return s.rename(name)


def build(panel, membership, industries, start=START) -> pd.DataFrame:
    p = panel[["date", "company_id", "ret"]].sort_values(
        ["company_id", "date"]
    )
    p = p.reset_index(drop=True)
    p["member"] = member_mask(p, membership)
    returns = p.pivot(index="date", columns="company_id", values="ret")
    member = (
        p.pivot(index="date", columns="company_id", values="member")
        .fillna(False)
        .astype(bool)
    )

    models = monthly_models(returns, member, start)
    resid = residuals(returns, member, models)
    ends = pd.DatetimeIndex(sorted(models))

    def daily(key: str) -> pd.DataFrame:
        """Month-end values carried forward to the following days.

        Days before the first month end stay NaN (no model yet).
        """
        monthly = pd.DataFrame({e: models[e][key] for e in ends}).T.reindex(
            columns=returns.columns
        )
        return monthly.reindex(returns.index, method="ffill")

    group = daily("group")
    r2 = daily("r2")
    absorption = pd.Series({e: models[e]["absorption"] for e in ends}).reindex(
        returns.index, method="ffill"
    )
    sector_of = industries.set_index("company_id")["industry"]
    sector = pd.DataFrame(
        np.tile(
            sector_of.reindex(returns.columns).to_numpy(), (len(returns), 1)
        ),
        index=returns.index,
        columns=returns.columns,
    )

    long = pd.concat(
        [
            _long(np.log1p(returns), "log_ret"),
            _long(resid, "resid"),
            _long(
                np.log1p(leave_one_out_mean(returns, member, sector)),
                "log_sector",
            ),
            _long(
                np.log1p(leave_one_out_mean(returns, member, group)),
                "log_peer",
            ),
            _long(r2, "r2_pca"),
        ],
        axis=1,
    ).reset_index()
    long = long.merge(
        p[["date", "company_id", "member"]],
        on=["date", "company_id"],
        how="inner",
    )
    long = long.sort_values(["company_id", "date"]).reset_index(drop=True)

    roll = Roller(long["company_id"])
    f = pd.DataFrame(index=long.index)
    own_21 = roll(long["log_ret"], 21, "sum")
    own_mom = roll.shift(roll(long["log_ret"], 231, "sum"), 21)
    sector_21 = roll(long["log_sector"], 21, "sum")
    sector_mom = roll.shift(roll(long["log_sector"], 231, "sum"), 21)
    peer_21 = roll(long["log_peer"], 21, "sum")
    f["ind_mom_12_1"] = sector_mom
    f["ind_rev_21"] = sector_21
    f["rel_ind_mom_12_1"] = own_mom - sector_mom
    f["rel_ind_rev_21"] = own_21 - sector_21
    f["resid_rev_5"] = roll(long["resid"], 5, "sum")
    f["resid_rev_21"] = roll(long["resid"], 21, "sum")
    f["resid_mom_12_1"] = roll.shift(roll(long["resid"], 231, "sum"), 21)
    f["ivol_pca_63"] = roll(long["resid"], 63, "std")
    f["r2_pca"] = long["r2_pca"]
    f["peer_rev_5"] = roll(long["log_peer"], 5, "sum")
    f["peer_rev_21"] = peer_21
    f["peer_mom_12_1"] = roll.shift(roll(long["log_peer"], 231, "sum"), 21)
    f["rel_peer_21"] = own_21 - peer_21

    keep = (long["member"] & (long["date"] >= start)).to_numpy()
    out = long.loc[keep, ["date", "company_id"]].reset_index(drop=True)
    f = f[keep].reset_index(drop=True)
    for col in f.columns:
        out[col] = f[col].groupby(out["date"]).rank(pct=True)
        out[col] = out[col].astype(np.float32)
    out["absorption_ratio"] = out["date"].map(absorption).astype(np.float32)
    return out


def main():
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet", columns=["date", "company_id", "ret"]
    )
    membership = pd.read_parquet(CACHE / "sp500_membership.parquet")
    industries = company_industries(membership)
    features = build(panel, membership, industries)
    features.to_parquet(CACHE / "features_peer.parquet")
    print(
        f"{len(features):,} member-days, "
        f"{features['company_id'].nunique()} companies, "
        f"{features.shape[1] - 2} features"
    )
    missing = features.drop(columns=["date", "company_id"]).isna().mean()
    print("missing share per feature:")
    print(missing.round(4).to_string())


if __name__ == "__main__":
    main()
