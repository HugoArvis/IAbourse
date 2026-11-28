"""Price and volume features, known at the close of each day t.

Every feature of (company, t) only uses data up to the close of t. Daily
returns are chained from the panel's `ret` (total return), never from
price levels, which jump where a series switches ticker or source.

Rules (decided 2026-11-28):
  - stock features are replaced by their percentile rank among the
    index members of the day (0 to 1); market features stay raw;
  - the market is the equal-weight mean return of the members of the
    day with a return;
  - a rolling feature is NaN when fewer than 80% of the days of its
    window have a value. Spin-off / special-dividend days (`ret` NaN)
    count as missing, never as 0%.

Windows count trading days of the company's own series. History before
2010 is used for the windows only; rows start in 2010 like the labels.
Before 2010 the panel only holds later members, so the market return
of 2009 (used by 2010 betas) is a mean over those companies.

Features (window in trading days):
  mom_12_1, mom_6_1   return from t-252 / t-126 to t-21
  rev_21, rev_5       return over the last 21 / 5 days
  ret_1               return of day t
  vol_21/63/252       standard deviation of daily returns
  beta_252            beta to the market
  ivol_63             residual volatility after the market (63 days)
  max_21              largest daily return
  skew_63             skewness of daily returns
  dvol_21             log of the mean dollar volume (size proxy)
  amihud_21           mean |return| / dollar volume (illiquidity)
  volume_ratio        mean volume over 5 days / over 63 days
  high_52w            total-return index vs its 252-day high, minus 1
  sma_200             total-return index vs its 200-day mean, minus 1
  overnight_21        sum of log returns close(t-1) -> open(t)
  intraday_21         sum of log returns open(t) -> close(t)
  range_21            mean (high - low) / close
  mkt_ret_21          market log return over 21 days       (raw)
  mkt_vol_21          market volatility over 21 days       (raw)
  dispersion_21       cross-sectional std of rev_21         (raw)

Output: cache/features_price.parquet
Usage: python data_pipeline/features/price_features.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.labels import START, member_mask  # noqa: E402

CACHE = ROOT / "cache"
MIN_FRAC = 0.8
PANEL_COLUMNS = [
    "date",
    "company_id",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ret",
]
MARKET_FEATURES = ["mkt_ret_21", "mkt_vol_21", "dispersion_21"]


class Roller:
    """Rolling statistics within each company (rows sorted by date)."""

    def __init__(self, company: pd.Series):
        self.company = company

    def __call__(self, values: pd.Series, window: int, how: str):
        min_periods = math.ceil(MIN_FRAC * window)
        rolling = values.groupby(self.company).rolling(
            window, min_periods=min_periods
        )
        return getattr(rolling, how)().droplevel(0).sort_index()

    def shift(self, values: pd.Series, periods: int) -> pd.Series:
        return values.groupby(self.company).shift(periods)


def market_returns(p: pd.DataFrame, member: np.ndarray) -> pd.Series:
    """Equal-weight mean return of the members of each day."""
    return p.loc[member, "ret"].groupby(p.loc[member, "date"]).mean()


def _beta_ivol(roll: Roller, x: pd.Series, m: pd.Series, window: int):
    """Beta to the market and residual volatility over `window` days."""
    m = m.where(x.notna())  # same days for both series
    mean_x = roll(x, window, "mean")
    mean_m = roll(m, window, "mean")
    cov = roll(x * m, window, "mean") - mean_x * mean_m
    var_m = roll(m * m, window, "mean") - mean_m**2
    var_x = roll(x * x, window, "mean") - mean_x**2
    var_m = var_m.where(var_m > 0)
    beta = cov / var_m
    resid = (var_x - cov**2 / var_m).clip(lower=0)
    return beta, np.sqrt(resid)


def raw_features(p: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Unranked features, one row per panel row (p sorted)."""
    roll = Roller(p["company_id"])
    ret = p["ret"]
    log_ret = np.log1p(ret)
    f = pd.DataFrame(index=p.index)

    sum_21 = roll(log_ret, 21, "sum")
    f["mom_12_1"] = np.expm1(roll.shift(roll(log_ret, 231, "sum"), 21))
    f["mom_6_1"] = np.expm1(roll.shift(roll(log_ret, 105, "sum"), 21))
    f["rev_21"] = np.expm1(sum_21)
    f["rev_5"] = np.expm1(roll(log_ret, 5, "sum"))
    f["ret_1"] = ret

    for window in (21, 63, 252):
        f[f"vol_{window}"] = roll(ret, window, "std")
    m = p["date"].map(market)
    f["beta_252"], _ = _beta_ivol(roll, ret, m, 252)
    _, f["ivol_63"] = _beta_ivol(roll, ret, m, 63)
    f["max_21"] = roll(ret, 21, "max")
    f["skew_63"] = roll(ret, 63, "skew")

    dollar_volume = (p["close"] * p["volume"]).where(p["volume"] > 0)
    mean_dollar_volume = roll(dollar_volume, 21, "mean")
    f["dvol_21"] = np.log(mean_dollar_volume.where(mean_dollar_volume > 0))
    f["amihud_21"] = roll(ret.abs() / dollar_volume, 21, "mean")
    volume = p["volume"].where(p["volume"] > 0)
    f["volume_ratio"] = roll(volume, 5, "mean") / roll(volume, 63, "mean")

    # Total-return index in logs, restarted per company; unknown days 0.
    log_index = log_ret.fillna(0).groupby(p["company_id"]).cumsum()
    f["high_52w"] = np.exp(log_index - roll(log_index, 252, "max")) - 1
    index = np.exp(log_index)
    f["sma_200"] = index / roll(index, 200, "mean") - 1
    # close(t-1) -> open(t) = (1 + ret(t)) * open(t) / close(t)
    intraday = np.log(p["close"] / p["open"])
    f["overnight_21"] = roll(log_ret - intraday, 21, "sum")
    f["intraday_21"] = roll(intraday, 21, "sum")
    f["range_21"] = roll((p["high"] - p["low"]) / p["close"], 21, "mean")
    return f.replace([np.inf, -np.inf], np.nan)


def market_features(
    market: pd.Series, rev_21: pd.Series, dates: pd.Series
) -> pd.DataFrame:
    """Date-level features: market return, volatility, dispersion."""
    min_periods = math.ceil(MIN_FRAC * 21)
    log_market = np.log1p(market)
    out = pd.DataFrame(index=market.index)
    out["mkt_ret_21"] = log_market.rolling(21, min_periods=min_periods).sum()
    out["mkt_vol_21"] = market.rolling(21, min_periods=min_periods).std()
    out["dispersion_21"] = rev_21.groupby(dates).std()
    return out


def build(
    panel: pd.DataFrame, membership: pd.DataFrame, start=START
) -> pd.DataFrame:
    """One row per member-day from `start`, ranked stock features."""
    p = (
        panel[PANEL_COLUMNS]
        .sort_values(["company_id", "date"])
        .reset_index(drop=True)
    )
    member = member_mask(p, membership)
    market = market_returns(p, member)
    raw = raw_features(p, market)

    keep = member & (p["date"] >= start).to_numpy()
    out = p.loc[keep, ["date", "company_id"]].reset_index(drop=True)
    raw = raw[keep].reset_index(drop=True)
    for col in raw.columns:
        ranks = raw[col].groupby(out["date"]).rank(pct=True)
        out[col] = ranks.astype(np.float32)
    mkt = market_features(market, raw["rev_21"], out["date"])
    for col in MARKET_FEATURES:
        out[col] = out["date"].map(mkt[col]).astype(np.float32)
    return out


def main():
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet", columns=PANEL_COLUMNS
    )
    membership = pd.read_parquet(CACHE / "sp500_membership.parquet")
    features = build(panel, membership)
    features.to_parquet(CACHE / "features_price.parquet")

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
