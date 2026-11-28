"""Out-of-sample evaluation of a score: IC and simple portfolios."""

import numpy as np
import pandas as pd


def daily_ic(
    dates: pd.Series, score: pd.Series, target: pd.Series
) -> pd.Series:
    """Rank correlation of score and target within each day."""
    d = pd.DataFrame({"date": dates, "s": score, "t": target}).dropna()
    by = d.groupby("date")
    x = by["s"].rank(pct=True)
    y = by["t"].rank(pct=True)
    x = x - x.groupby(d["date"]).transform("mean")
    y = y - y.groupby(d["date"]).transform("mean")
    s = pd.DataFrame({"xy": x * y, "xx": x * x, "yy": y * y})
    s = s.groupby(d["date"]).sum()
    return s["xy"] / np.sqrt(s["xx"] * s["yy"])


def quintile_spread(dates, score, excess) -> pd.Series:
    """Mean excess return of the top minus the bottom score quintile."""
    d = pd.DataFrame({"date": dates, "s": score, "x": excess}).dropna()
    q = d.groupby("date")["s"].rank(pct=True)
    top = d["x"].where(q > 0.8).groupby(d["date"]).mean()
    bottom = d["x"].where(q <= 0.2).groupby(d["date"]).mean()
    return top - bottom


def top_n(dates, score, excess, n=50) -> pd.Series:
    """Mean excess return of the n best-scored stocks of each day."""
    d = pd.DataFrame({"date": dates, "s": score, "x": excess}).dropna()
    rank = d.groupby("date")["s"].rank(ascending=False, method="first")
    return d["x"].where(rank <= n).groupby(d["date"]).mean()


def yearly_report(dates, score, excess, h: int) -> pd.DataFrame:
    """Per-year mean IC, ICIR and annualized portfolio excess returns.

    Annualized as mean per-period return x 252 / h: an order of
    magnitude without costs, not a backtest.
    """
    ic = daily_ic(dates, score, excess)
    spread = quintile_spread(dates, score, excess)
    top = top_n(dates, score, excess)
    year = ic.index.year
    out = pd.DataFrame(
        {
            "IC": ic.groupby(year).mean(),
            "ICIR": ic.groupby(year).mean() / ic.groupby(year).std(),
            "Q5-Q1 /an": spread.groupby(spread.index.year).mean() * 252 / h,
            "top 50 /an": top.groupby(top.index.year).mean() * 252 / h,
        }
    )
    out.loc["moyenne"] = out.mean()
    return out
