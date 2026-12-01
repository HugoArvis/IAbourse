"""Portfolio backtest of a stock score (decided 2026-12-02).

Timing (as the labels): the score of day t is known at the close of t,
orders are filled at the open of t+1. Day d of the simulation is the
return from the open of d to the open of d+1.

Portfolio: long-only, the n best-scored index members, equal weight.
Every `step` trading days (5 = weekly), starting at `offset`:
  - held stocks still eligible and ranked <= sell_rank are kept
    (buffer zone; sell_rank=None sells everything outside the top n);
  - the best-ranked stocks not held fill the portfolio up to n;
  - all positions are reset to equal weight.
Between rebalances weights drift with returns. Costs: `cost_bps` per
side on the traded value (sum of |new - drifted weights|), paid at the
open of the execution day.

A stock whose series ends (acquisition, bankruptcy) earns its return up
to its last close, then 0% (cash) until the next rebalance sells it.
Days with an unknown total return (spin-off / special dividend, wrong
in free data) count as 0%.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Rules:
    n: int = 50
    sell_rank: int | None = 100
    step: int = 5
    offset: int = 0
    cost_bps: float = 5.0


def open_to_open(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily open-to-open total return of each company.

    Row d: open(d) -> open(d+1) = (1 + ret(d+1)) * oc(d+1) / oc(d), with
    oc = open / close (ratios within a day: splits and series switches
    cancel). Last row of a series: open -> close of that day.
    """
    p = panel[["date", "company_id", "open", "close", "ret"]].sort_values(
        ["company_id", "date"]
    )
    oc = (p["open"] / p["close"]).to_numpy()
    ret = p["ret"].fillna(0).to_numpy()  # unknown total return: 0%
    same_next = np.r_[
        p["company_id"].to_numpy()[1:] == p["company_id"].to_numpy()[:-1],
        False,
    ]
    nxt_ret = np.r_[ret[1:], np.nan]
    nxt_oc = np.r_[oc[1:], np.nan]
    r = np.where(same_next, (1 + nxt_ret) * nxt_oc / oc - 1, 1 / oc - 1)
    out = p[["date", "company_id"]].copy()
    out["r"] = r.astype(np.float64)
    return out.reset_index(drop=True)


def benchmark_open_to_open(prices: pd.DataFrame) -> pd.Series:
    """Open-to-open total return of an ETF (columns Open, Close,
    Adj Close), indexed by date."""
    total = prices["Adj Close"].pct_change().shift(-1)  # close d -> d+1
    oc = prices["Open"] / prices["Close"]
    r = (1 + total) * oc.shift(-1) / oc - 1
    r.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    return r.dropna()


def simulate(scores: np.ndarray, returns: np.ndarray, rules: Rules) -> dict:
    """Run the portfolio over T days and C companies.

    scores: T x C, NaN where a company is not eligible (not a member,
    no score); returns: T x C open-to-open returns (NaN = no price).
    Returns daily net returns, traded value and number of positions.
    """
    t_days, _ = scores.shape
    c = rules.cost_bps / 1e4
    weights = np.zeros(scores.shape[1])
    net = np.zeros(t_days)
    traded = np.zeros(t_days)
    positions = np.zeros(t_days, dtype=int)
    pending_cost = 0.0
    for t in range(t_days):
        r = np.nan_to_num(returns[t], nan=0.0)
        gross = weights @ r
        net[t] = (1 - pending_cost) * (1 + gross) - 1
        pending_cost = 0.0
        if weights.sum() > 0:
            weights = weights * (1 + r) / (1 + gross)
        positions[t] = int((weights > 0).sum())
        rebalance = t >= rules.offset and (t - rules.offset) % rules.step == 0
        if not rebalance or t + 1 >= t_days:
            continue
        s = scores[t]
        eligible = np.flatnonzero(~np.isnan(s))
        if len(eligible) < rules.n:
            continue
        order = eligible[np.argsort(-s[eligible], kind="stable")]
        rank = np.full(len(s), np.inf)
        rank[order] = np.arange(1, len(order) + 1)
        held = np.flatnonzero(weights > 0)
        limit = rules.sell_rank if rules.sell_rank else rules.n
        keep = held[rank[held] <= limit]
        keep = keep[np.argsort(rank[keep])][: rules.n]
        kept = set(keep.tolist())
        new = [i for i in order if i not in kept][: rules.n - len(keep)]
        target = np.zeros_like(weights)
        target[np.r_[keep, new].astype(int)] = 1.0 / rules.n
        traded[t + 1] = np.abs(target - weights).sum()
        pending_cost = c * traded[t + 1]
        weights = target
    return {"net": net, "traded": traded, "positions": positions}


def metrics(
    net: pd.Series,
    bench: pd.Series | None = None,
    traded: pd.Series | None = None,
) -> dict:
    """Annualized summary of daily returns (indexed by date)."""
    n = len(net)
    growth = float(np.prod(1 + net))
    wealth = (1 + net).cumprod()
    out = {
        "return /yr": growth ** (TRADING_DAYS / n) - 1,
        "vol /yr": net.std() * np.sqrt(TRADING_DAYS),
        "sharpe": net.mean() / net.std() * np.sqrt(TRADING_DAYS),
        "max drawdown": float((wealth / wealth.cummax() - 1).min()),
    }
    if bench is not None:
        b = bench.reindex(net.index).fillna(0)
        bench_growth = float(np.prod(1 + b))
        out["excess /yr"] = out["return /yr"] - (
            bench_growth ** (TRADING_DAYS / n) - 1
        )
        out["beta"] = float(np.cov(net, b)[0, 1] / b.var())
        active = net - b
        out["tracking error"] = active.std() * np.sqrt(TRADING_DAYS)
    if traded is not None:
        out["turnover /yr"] = traded.sum() * TRADING_DAYS / n
    return out


def yearly_returns(net: pd.Series) -> pd.Series:
    """Compounded return of each calendar year."""
    return (1 + net).groupby(net.index.year).prod() - 1
