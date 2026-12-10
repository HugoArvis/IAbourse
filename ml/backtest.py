"""Portfolio backtest of a stock score (decided 2026-12-02).

Timing (as the labels): the score of day t is known at the close of t,
orders are filled at the open of t+1. Day d of the simulation is the
return from the open of d to the open of d+1.

Portfolio: long-only, the n best-scored index members, equal weight.
Every `step` trading days (5 = weekly), starting at `offset`:
  - held stocks still eligible and ranked <= sell_rank are kept
    (buffer zone; sell_rank=None sells everything outside the top n);
  - the best-ranked stocks not held fill the portfolio up to n;
  - positions get their target weight: equal, or inverse to the
    stock's 63-day volatility (`weighting`), capped at `max_weight`;
  - with a tolerance `band`, a kept position whose drifted weight is
    within [target / band, target * band] is left as it is (no trade);
    weights are then rescaled to sum to 1.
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
    weighting: str = "equal"  # or "inverse_vol"
    band: float | None = None  # e.g. 1.5; None resets every position
    max_weight: float = 0.05  # risk rule: max 3-5% per stock


def target_weights(vol: np.ndarray | None, rules: Rules) -> np.ndarray:
    """Weights of the chosen stocks (vol: their 63-day volatility),
    summing to 1, none above rules.max_weight."""
    n = rules.n if vol is None else len(vol)
    if rules.weighting == "equal" or vol is None:
        w = np.full(n, 1.0 / n)
    elif rules.weighting == "inverse_vol":
        inv = 1 / vol
        known = np.isfinite(inv) & (inv > 0)
        inv[~known] = np.median(inv[known]) if known.any() else 1.0
        w = inv / inv.sum()
    else:
        raise ValueError(f"unknown weighting {rules.weighting!r}")
    cap = max(rules.max_weight, 1.0 / n)
    for _ in range(n):  # move the excess of capped stocks to the others
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = w < cap - 1e-12
        w[free] += excess * w[free] / w[free].sum()
    return w


def rank_rows(scores: np.ndarray) -> np.ndarray:
    """Percentile rank of each row (NaN kept), like rank(pct=True)."""
    return pd.DataFrame(scores).rank(axis=1, pct=True).to_numpy()


def neutralize(scores: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Part of each day's score not explained by an exposure.

    Day by day: rank of the score regressed (OLS) on the rank of the
    exposure (e.g. beta_252) among eligible stocks; returns the
    residual. A missing exposure counts as the median (0.5).
    """
    y_all = rank_rows(scores)
    x_all = rank_rows(np.where(np.isnan(scores), np.nan, exposure))
    out = np.full(scores.shape, np.nan)
    for t in range(scores.shape[0]):
        ok = ~np.isnan(y_all[t])
        if ok.sum() < 3:
            continue
        y = y_all[t, ok]
        x = np.nan_to_num(x_all[t, ok], nan=0.5)
        xc = x - x.mean()
        b = (xc @ (y - y.mean())) / (xc @ xc) if xc @ xc > 0 else 0.0
        out[t, ok] = y - y.mean() - b * xc
    return out


def smooth(scores: np.ndarray, days: int) -> np.ndarray:
    """Mean of the daily ranks over the last `days` days (days a stock
    had no score are skipped); NaN where today's score is NaN."""
    ranks = pd.DataFrame(rank_rows(scores))
    mean = ranks.rolling(days, min_periods=1).mean().to_numpy()
    return np.where(np.isnan(scores), np.nan, mean)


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


def simulate(
    scores: np.ndarray,
    returns: np.ndarray,
    rules: Rules,
    vol: np.ndarray | None = None,
) -> dict:
    """Run the portfolio over T days and C companies.

    scores: T x C, NaN where a company is not eligible (not a member,
    no score); returns: T x C open-to-open returns (NaN = no price);
    vol: T x C volatility known at the close of each day (needed for
    rules.weighting == "inverse_vol").
    Returns daily net returns, traded value and number of positions.
    """
    if rules.weighting != "equal" and vol is None:
        raise ValueError("inverse_vol weighting needs vol")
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
        chosen = np.r_[keep, new].astype(int)
        target = np.zeros_like(weights)
        target[chosen] = target_weights(
            None if vol is None else vol[t, chosen].astype(float), rules
        )
        if rules.band and len(keep):
            ratio = weights[keep] / target[keep]
            calm = (
                (ratio >= 1 / rules.band)
                & (ratio <= rules.band)
                & (weights[keep] <= rules.max_weight)
            )
            target[keep[calm]] = weights[keep[calm]]
            target /= target.sum()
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
