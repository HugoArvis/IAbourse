"""Train the baseline models on every walk-forward fold.

Models: linear (stock features), LightGBM (stock features), LightGBM
(stock + market features); horizons 5 and 21 days; test years 2015 to
2023. One file per (model, horizon, year) in cache/baselines/:
predictions of the test year, feature importance and settings. Runs
already done are skipped, so the script can be stopped and resumed.

Usage (from the repo root): python -m ml.run_baselines
"""

import json
import time

import pandas as pd

from ml.cv import walk_forward
from ml.data import (
    CACHE,
    HORIZONS,
    MARKET_FEATURES,
    development,
    load_dataset,
    stock_features,
)
from ml.models import GBDT, Linear

OUT = CACHE / "baselines"


def make_models(stock: list[str]) -> list:
    return [
        Linear(stock),
        GBDT(stock, name="lgbm"),
        GBDT(stock + MARKET_FEATURES, name="lgbm_market"),
    ]


def run_one(df, fold, model, h):
    target = f"y_{h}"
    labelled = df[df[target].notna()]
    rows = {
        k: labelled[labelled["date"].isin(getattr(fold, k))]
        for k in ("train", "fit", "valid", "test")
    }
    start = time.time()
    model.fit(rows["train"], rows["fit"], rows["valid"], target)
    test = rows["test"][["date", "company_id"]].copy()
    test["score"] = model.predict(rows["test"]).astype("float32")
    info = {
        "model": model.name,
        "horizon": h,
        "year": fold.year,
        "seconds": round(time.time() - start, 1),
        "rounds": getattr(model, "best_rounds", None),
        "train_rows": len(rows["train"]),
        "importance": model.importance().round(6).to_dict(),
    }
    return test, info


def main():
    OUT.mkdir(exist_ok=True)
    df = development(load_dataset())
    stock = stock_features(df)
    folds = walk_forward(df["date"])
    for fold in folds:
        for h in HORIZONS:
            for model in make_models(stock):
                path = OUT / f"{model.name}_{h}_{fold.year}.parquet"
                if path.exists():
                    continue
                test, info = run_one(df, fold, model, h)
                test.to_parquet(path)
                path.with_suffix(".json").write_text(json.dumps(info))
                print(
                    f"{fold.year} h={h:>2} {model.name:12s} "
                    f"{info['seconds']:>6.1f} s  rounds={info['rounds']}",
                    flush=True,
                )


def load_predictions() -> pd.DataFrame:
    """All saved test predictions (model, horizon, date, company_id)."""
    frames = []
    for path in sorted(OUT.glob("*.parquet")):
        info = json.loads(path.with_suffix(".json").read_text())
        frames.append(
            pd.read_parquet(path).assign(
                model=info["model"], horizon=info["horizon"]
            )
        )
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    main()
