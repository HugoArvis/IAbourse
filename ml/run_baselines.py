"""Train the baseline models on every walk-forward fold.

Models (name: features):
  linear        price (logistic regression)
  lgbm          price
  lgbm_market   price + market
  lgbm_sector   price + market + sector
  lgbm_pca      price + market + pca
  lgbm_peers    price + market + peers
  lgbm_all      price + market + sector + pca + peers
  linear_fund   price + fundamental (logistic regression)
  lgbm_fund     price + market + fundamental
  lgbm_fund_sector  price + market + sector + fundamental
Label and objective variants of lgbm_fund_sector (decided 2026-12-11):
  lgbm_fs_res       beta-adjusted labels (y_res), multiclass
  lgbm_fs_rank      raw excess return (ex), lambdarank on day deciles
  lgbm_fs_rank_res  beta-adjusted return (ex_res), lambdarank
Horizons 5 and 21 days; test years 2015 to 2023. One file per (model,
horizon, year) in cache/baselines/: predictions of the test year,
feature importance and settings. Runs already done are skipped, so the
script can be stopped and resumed.

Usage (from the repo root):
  python -m ml.run_baselines              every model
  python -m ml.run_baselines lgbm_pca     only some models
"""

import gc
import json
import resource
import sys
import time

import numpy as np
import pandas as pd

from ml.cv import walk_forward
from ml.data import (
    CACHE,
    HORIZONS,
    features_of,
    load_dataset,
    read_lean,
    release_memory,
    row_key,
)
from ml.models import GBDT, Linear

OUT = CACHE / "baselines"


def peak_mb() -> int:
    """Peak resident memory of this process so far (MB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def make_models() -> list:
    base = ("price", "market")
    return [
        Linear(features_of("price")),
        GBDT(features_of("price"), name="lgbm"),
        GBDT(features_of(*base), name="lgbm_market"),
        GBDT(features_of(*base, "sector"), name="lgbm_sector"),
        GBDT(features_of(*base, "pca"), name="lgbm_pca"),
        GBDT(features_of(*base, "peers"), name="lgbm_peers"),
        GBDT(features_of(*base, "sector", "pca", "peers"), name="lgbm_all"),
        Linear(features_of("price", "fundamental"), name="linear_fund"),
        GBDT(features_of(*base, "fundamental"), name="lgbm_fund"),
        GBDT(
            features_of(*base, "sector", "fundamental"),
            name="lgbm_fund_sector",
        ),
        GBDT(
            features_of(*base, "sector", "fundamental"),
            name="lgbm_fs_res",
            label="y_res",
        ),
        GBDT(
            features_of(*base, "sector", "fundamental"),
            name="lgbm_fs_rank",
            label="ex",
            objective="lambdarank",
        ),
        GBDT(
            features_of(*base, "sector", "fundamental"),
            name="lgbm_fs_rank_res",
            label="ex_res",
            objective="lambdarank",
        ),
    ]


def run_one(df, fold, model, h):
    """Train on one fold, predict its test year.

    Rows are taken in (date, company) order, as positions in df: no
    copy of the table (memory), same layout for every model.
    """
    target = f"{model.label}_{h}"
    labelled = df[target].notna().to_numpy()
    dates = df["date"].to_numpy()
    order = np.lexsort((df["company_id"].cat.codes.to_numpy(), dates))

    def rows(days):
        keep = labelled & np.isin(dates, days)
        return order[keep[order]]

    idx = {
        k: rows(getattr(fold, k)) for k in ("train", "fit", "valid", "test")
    }
    start = time.time()
    model.fit(df, idx["train"], idx["fit"], idx["valid"], target)
    test = df.iloc[idx["test"]][["date", "company_id"]].reset_index(drop=True)
    test["score"] = model.predict(df, idx["test"]).astype("float32")
    info = {
        "model": model.name,
        "horizon": h,
        "year": fold.year,
        "seconds": round(time.time() - start, 1),
        "rounds": getattr(model, "best_rounds", None),
        "train_rows": len(idx["train"]),
        "importance": model.importance().round(6).to_dict(),
    }
    return test, info


def main(names: list[str]):
    OUT.mkdir(exist_ok=True)
    models = [m for m in make_models() if not names or m.name in names]
    needed = {c for m in models for c in m.features}
    needed |= {f"{m.label}_{h}" for m in models for h in HORIZONS}
    df = load_dataset(columns=needed, development_only=True)
    folds = walk_forward(df["date"])
    for fold in folds:
        for h in HORIZONS:
            for model in models:
                path = OUT / f"{model.name}_{h}_{fold.year}.parquet"
                if path.exists():
                    continue
                test, info = run_one(df, fold, model, h)
                test.to_parquet(path)
                path.with_suffix(".json").write_text(json.dumps(info))
                del test
                gc.collect()
                release_memory()  # else freed memory piles up between runs
                print(
                    f"{fold.year} h={h:>2} {model.name:12s} "
                    f"{info['seconds']:>6.1f} s  rounds={info['rounds']}  "
                    f"peak {peak_mb()} MB",
                    flush=True,
                )


def add_scores(df: pd.DataFrame, models=None) -> pd.DataFrame:
    """Rows of df with at least one test score, one column per model.

    Columns "<model>_<horizon>" (float32); models: names to add, None
    for all. Joined on the integer row key to keep memory low.
    """
    paths = {}
    for path in sorted(OUT.glob("*.json")):
        info = json.loads(path.read_text())
        if models is None or info["model"] in models:
            name = f"{info['model']}_{info['horizon']}"
            paths.setdefault(name, []).append(path.with_suffix(".parquet"))
    companies = df["company_id"].dtype
    out = df.set_index(row_key(df, companies))
    for name, files in paths.items():
        s = pd.concat([read_lean(p) for p in files], ignore_index=True)
        score = pd.Series(s["score"].to_numpy(), index=row_key(s, companies))
        out[name] = score.reindex(out.index).to_numpy(np.float32)
        del s, score
        release_memory()
    out = out[out[list(paths)].notna().any(axis=1)]
    return out.reset_index(drop=True)


if __name__ == "__main__":
    main(sys.argv[1:])
