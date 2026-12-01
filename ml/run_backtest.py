"""Backtest every strategy of the benchmark ladder, 2015-2023.

Strategies (higher score = buy):
  momentum      mom_12_1
  low_vol       inverse of vol_63
  reversal      inverse of rev_21
  multi_factor  mean of the three ranks above
  <model>_5, <model>_21, <model>_combo   out-of-sample scores of the
      walk-forward models (5 days, 21 days, mean of their daily ranks)
      for linear, lgbm_market and lgbm_fund_sector.
Rules: the main setting (50 stocks, weekly, sell outside the top 100,
5 bps per side) and variants (costs 0 / 10 / 20 bps, no buffer, monthly,
20 or 100 stocks), each run from 5 different starting days.
Benchmarks: equal-weight mean of the members (no costs), SPY, RSP.

Output: cache/backtest/runs.parquet (daily net return and traded value
of every run) and cache/backtest/benchmarks.parquet.
Usage (from the repo root): python -m ml.run_backtest
"""

import numpy as np
import pandas as pd

from ml.backtest import Rules, benchmark_open_to_open, open_to_open, simulate
from ml.data import CACHE, load_dataset, release_memory
from ml.run_baselines import add_scores

OUT = CACHE / "backtest"
MODELS = ["linear", "lgbm_market", "lgbm_fund_sector"]
MAIN = Rules()
VARIANTS = {
    "main": MAIN,
    "cost_0": Rules(cost_bps=0),
    "cost_10": Rules(cost_bps=10),
    "cost_20": Rules(cost_bps=20),
    "no_buffer": Rules(sell_rank=None),
    "monthly": Rules(step=21),
    "n_20": Rules(n=20, sell_rank=40),
    "n_100": Rules(n=100, sell_rank=200),
}
OFFSETS = 5


def strategy_scores(df: pd.DataFrame) -> pd.DataFrame:
    """One score column per strategy, one row per member-day."""
    s = pd.DataFrame({"date": df["date"], "company_id": df["company_id"]})
    s["momentum"] = df["mom_12_1"]
    s["low_vol"] = 1 - df["vol_63"]
    s["reversal"] = 1 - df["rev_21"]
    s["multi_factor"] = s[["momentum", "low_vol", "reversal"]].mean(axis=1)
    by_day = df.groupby("date")
    for m in MODELS:
        s[f"{m}_5"] = df[f"{m}_5"]
        s[f"{m}_21"] = df[f"{m}_21"]
        s[f"{m}_combo"] = (
            by_day[f"{m}_5"].rank(pct=True) + by_day[f"{m}_21"].rank(pct=True)
        ) / 2
    return s


def matrices(scores: pd.DataFrame, panel: pd.DataFrame):
    """Dates, companies, return matrix and one score matrix per
    strategy (NaN = not eligible)."""
    dates = pd.DatetimeIndex(np.sort(scores["date"].unique()))
    companies = np.sort(scores["company_id"].astype(str).unique())
    r = open_to_open(panel)
    r = r[r["date"].isin(dates) & r["company_id"].isin(companies)]
    returns = (
        r.pivot(index="date", columns="company_id", values="r")
        .reindex(index=dates, columns=companies)
        .to_numpy()
    )
    keys = scores.assign(company_id=scores["company_id"].astype(str))
    out = {}
    for col in scores.columns.drop(["date", "company_id"]):
        out[col] = (
            keys.pivot(index="date", columns="company_id", values=col)
            .reindex(index=dates, columns=companies)
            .to_numpy()
        )
    return dates, companies, returns, out


def benchmarks(dates, companies, returns, member) -> pd.DataFrame:
    """Daily open-to-open returns of the benchmarks."""
    out = pd.DataFrame(index=dates)
    members_r = np.where(member, returns, np.nan)
    out["universe_ew"] = np.nanmean(members_r, axis=1)
    for etf in ("SPY", "RSP"):
        prices = pd.read_parquet(
            CACHE / "prices" / "benchmark" / f"{etf}.parquet"
        )
        out[etf] = benchmark_open_to_open(prices).reindex(dates)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    df = load_dataset(
        columns=["mom_12_1", "vol_63", "rev_21"], development_only=True
    )
    df = add_scores(df, MODELS)
    df = df.dropna(subset=[f"{m}_{h}" for m in MODELS for h in (5, 21)])
    scores = strategy_scores(df)
    del df
    release_memory()
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet",
        columns=["date", "company_id", "open", "close", "ret"],
    )
    dates, companies, returns, score_mats = matrices(scores, panel)
    del panel, scores
    release_memory()
    member = ~np.isnan(score_mats["momentum"]) | ~np.isnan(
        score_mats[f"{MODELS[0]}_5"]
    )
    benchmarks(dates, companies, returns, member).to_parquet(
        OUT / "benchmarks.parquet"
    )

    frames = []
    for name, mat in score_mats.items():
        for variant, rules in VARIANTS.items():
            for k in range(OFFSETS):
                offset = k * max(rules.step // OFFSETS, 1)
                run = simulate(
                    mat, returns, Rules(**{**rules.__dict__, "offset": offset})
                )
                frames.append(
                    pd.DataFrame(
                        {
                            "date": dates,
                            "strategy": name,
                            "variant": variant,
                            "offset": offset,
                            "net": run["net"].astype(np.float32),
                            "traded": run["traded"].astype(np.float32),
                        }
                    )
                )
        print(f"{name}: done", flush=True)
    runs = pd.concat(frames, ignore_index=True)
    for col in ("strategy", "variant"):
        runs[col] = runs[col].astype("category")
    runs.to_parquet(OUT / "runs.parquet")
    print(
        f"{runs[['strategy', 'variant', 'offset']].drop_duplicates().shape[0]}"
        f" runs, {len(dates)} days ({dates[0].date()} -> {dates[-1].date()})"
    )


if __name__ == "__main__":
    main()
