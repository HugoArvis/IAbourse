"""Backtest of the label / objective variants, 2015-2023.

Decided 2026-12-11 (step A, before running): the four versions of the
best feature set (price + market + sector + fundamental),
  lgbm_fund_sector  raw labels, multiclass (notebooks 05-07)
  lgbm_fs_res       beta-adjusted labels, multiclass
  lgbm_fs_rank      raw labels, lambdarank
  lgbm_fs_rank_res  beta-adjusted labels, lambdarank
each with the 5-day score and the 5 + 21 days combination (mean of the
daily ranks), against multi_factor and low_vol. Score transforms of
notebook 07 (raw, neutral, smooth, neutral_smooth), base portfolio rules
(top 50, weekly, sell outside the top 100, equal weight), costs 0 and
5 bps, 5 start days.

Output: cache/backtest/label_variants.parquet
Usage (from the repo root): python -m ml.run_label_variants
"""

from ml.backtest import Rules
from ml.data import load_dataset, release_memory
from ml.run_backtest import OUT
from ml.run_baselines import add_scores
from ml.run_construction import run_grid

MODELS = [
    "lgbm_fund_sector",
    "lgbm_fs_res",
    "lgbm_fs_rank",
    "lgbm_fs_rank_res",
]
STRATEGIES = [f"{m}_{v}" for m in MODELS for v in ("5", "combo")] + [
    "multi_factor",
    "low_vol",
]


def main():
    df = load_dataset(
        columns=["mom_12_1", "vol_63", "rev_21", "beta_252"],
        development_only=True,
    )
    df = add_scores(df, MODELS)
    df = df.dropna(subset=[f"{m}_{h}" for m in MODELS for h in (5, 21)])
    by_day = df.groupby("date", observed=True)
    for m in MODELS:
        df[f"{m}_combo"] = (
            by_day[f"{m}_5"].rank(pct=True) + by_day[f"{m}_21"].rank(pct=True)
        ) / 2
    df["low_vol"] = 1 - df["vol_63"]
    df["reversal"] = 1 - df["rev_21"]
    # as run_backtest.strategy_scores: mean of the available ranks
    df["multi_factor"] = df[["mom_12_1", "low_vol", "reversal"]].mean(axis=1)
    scores = df[["date", "company_id", "beta_252", *STRATEGIES]]
    del df, by_day
    release_memory()
    run_grid(
        scores,
        STRATEGIES,
        {"base": Rules()},
        OUT / "label_variants.parquet",
    )


if __name__ == "__main__":
    main()
