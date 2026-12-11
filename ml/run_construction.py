"""Portfolio construction variants, 2015-2023 (decided 2026-12-02).

Goal: lower the beta and the turnover of the top-50 portfolio of
notebook 06, then check whether the model still beats the multi-factor
rule. Every variant was fixed before being run (no tuning on results).

Strategies: lgbm_fund_sector_5 (best model), lgbm_fund_sector_combo
(5 + 21 days), multi_factor (the bar to beat), low_vol (reference).
Score transforms:
  raw             the score as in notebook 06
  neutral         daily rank residual on the beta_252 rank (A1)
  smooth          mean of the daily ranks over 10 days (B1)
  neutral_smooth  neutral, then smoothed
Portfolio rules (top 50, weekly, sell outside the top 100):
  base            equal weight, every position reset (notebook 06)
  invvol          weights inverse to 63-day volatility, max 5% (A3)
  band            kept positions left alone within 1/1.5x-1.5x (B2)
  invvol_band     both
Costs 0 and 5 bps per side, each run from the 5 weekdays.

Output: cache/backtest/construction.parquet (daily net return and
traded value of every run).
Usage (from the repo root): python -m ml.run_construction
"""

import numpy as np
import pandas as pd

from ml.backtest import Rules, neutralize, simulate, smooth
from ml.data import CACHE, load_dataset, release_memory
from ml.run_backtest import OFFSETS, OUT, matrices, strategy_scores
from ml.run_baselines import add_scores

STRATEGIES = [
    "lgbm_fund_sector_5",
    "lgbm_fund_sector_combo",
    "multi_factor",
    "low_vol",
]
SMOOTH_DAYS = 10
VOL_DAYS = 63
TRANSFORMS = ["raw", "neutral", "smooth", "neutral_smooth"]
RULES = {
    "base": Rules(),
    "invvol": Rules(weighting="inverse_vol"),
    "band": Rules(band=1.5),
    "invvol_band": Rules(weighting="inverse_vol", band=1.5),
}
COSTS = [0.0, 5.0]


def volatility(panel: pd.DataFrame, dates, companies) -> np.ndarray:
    """63-day standard deviation of daily close-to-close returns, known
    at the close of each date (NaN below 80% of the window; days with
    an unknown total return are missing, never 0%)."""
    wide = panel.pivot(index="date", columns="company_id", values="ret")
    vol = wide.rolling(VOL_DAYS, min_periods=int(0.8 * VOL_DAYS)).std()
    return vol.reindex(index=dates, columns=companies).to_numpy()


def transformed(score: np.ndarray, beta: np.ndarray) -> dict:
    """The four versions of one strategy's score matrix."""
    neutral = neutralize(score, beta)
    return {
        "raw": score,
        "neutral": neutral,
        "smooth": smooth(score, SMOOTH_DAYS),
        "neutral_smooth": smooth(neutral, SMOOTH_DAYS),
    }


def run_grid(scores: pd.DataFrame, strategies, rules: dict, path) -> None:
    """Simulate every strategy x transform x rules x cost x start day.

    scores: one row per member-day with date, company_id, beta_252 and
    one column per strategy (higher = buy). Writes the daily net return
    and traded value of every run to `path`.
    """
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet",
        columns=["date", "company_id", "open", "close", "ret"],
    )
    dates, companies, returns, mats = matrices(
        scores[["date", "company_id", "beta_252", *strategies]], panel
    )
    panel["company_id"] = panel["company_id"].astype(str)
    vol = volatility(panel, dates, companies)
    del panel
    release_memory()
    beta = mats.pop("beta_252")

    frames = []
    for name in strategies:
        for transform, mat in transformed(mats.pop(name), beta).items():
            for rule_name, rule in rules.items():
                for cost in COSTS:
                    for k in range(OFFSETS):
                        offset = k * max(rule.step // OFFSETS, 1)
                        run_rules = Rules(
                            **{
                                **rule.__dict__,
                                "offset": offset,
                                "cost_bps": cost,
                            }
                        )
                        run = simulate(mat, returns, run_rules, vol)
                        frames.append(
                            pd.DataFrame(
                                {
                                    "date": dates,
                                    "strategy": name,
                                    "transform": transform,
                                    "rules": rule_name,
                                    "cost_bps": np.float32(cost),
                                    "offset": offset,
                                    "net": run["net"].astype(np.float32),
                                    "traded": run["traded"].astype(np.float32),
                                }
                            )
                        )
            print(f"{name} / {transform}: done", flush=True)
        release_memory()
    runs = pd.concat(frames, ignore_index=True)
    for col in ("strategy", "transform", "rules"):
        runs[col] = runs[col].astype("category")
    runs.to_parquet(path)
    print(f"{len(frames)} runs, {len(dates)} days")


def main():
    df = load_dataset(
        columns=["mom_12_1", "vol_63", "rev_21", "beta_252"],
        development_only=True,
    )
    df = add_scores(df, ["linear", "lgbm_market", "lgbm_fund_sector"])
    df = df.dropna(
        subset=[
            f"{m}_{h}"
            for m in ("linear", "lgbm_market", "lgbm_fund_sector")
            for h in (5, 21)
        ]
    )
    scores = strategy_scores(df)[["date", "company_id"] + STRATEGIES]
    scores["beta_252"] = df["beta_252"].to_numpy()
    del df
    release_memory()
    run_grid(scores, STRATEGIES, RULES, OUT / "construction.parquet")


if __name__ == "__main__":
    main()
