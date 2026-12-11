"""Baseline models on tercile labels; score = P(best) - P(worst).

P(middle) + 2 P(best) (the expected class) equals 1 + P(best) - P(worst)
since the three probabilities sum to 1: both scores rank stocks alike.

Labels: "y" (terciles of the raw excess return, labels.py) or "y_res"
(terciles of the beta-adjusted return, residual_labels.py).
Objectives of GBDT: "multiclass", or "lambdarank" (decided 2026-12-11):
LightGBM learning to rank, one group per day. For lambdarank the label
column is the continuous return ("ex" or "ex_res"); relevance = its
decile within the day (0-9, linear gains), pairs over the whole list,
early stopping on the validation daily IC; the score is the raw model
output. A first setup (terciles, NDCG of the top 50) learned nothing:
validation IC ~0 and NDCG flat, early stop after ~2 rounds.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

LGBM_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 1000,  # noisy labels: large leaves
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 63,
    "num_threads": 6,
    "verbose": -1,
    "seed": 0,
}
RANK_PARAMS = {
    **{k: v for k, v in LGBM_PARAMS.items() if k != "num_class"},
    "objective": "lambdarank",
    "metric": "None",  # early stopping on daily_ic_metric
    "label_gain": list(range(10)),
    "lambdarank_truncation_level": 1000,  # whole list (~500 a day)
}
MAX_ROUNDS = 2000
EARLY_STOP = 50


def score(proba: np.ndarray) -> np.ndarray:
    """P(best) - P(worst) from class probabilities (n, 3)."""
    return proba[:, 2] - proba[:, 0]


def matrix(df: pd.DataFrame, columns: list[str], rows) -> np.ndarray:
    """float32 matrix of some rows and columns, without copying df.

    Building it column by column allocates only the result (taking rows
    of a DataFrame first would copy them twice).
    """
    out = np.empty((len(rows), len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        out[:, j] = df[col].to_numpy()[rows]
    return out


def labels(df: pd.DataFrame, target: str, rows) -> np.ndarray:
    return df[target].to_numpy()[rows].astype(int)


def day_deciles(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Decile (0-9) of each value within its group of consecutive
    rows."""
    day = np.repeat(np.arange(len(groups)), groups)
    pct = pd.Series(values).groupby(day).rank(pct=True).to_numpy()
    return np.minimum((pct * 10).astype(int), 9)


def daily_ic_metric(groups: np.ndarray):
    """LightGBM eval function: mean daily rank correlation between the
    predictions and the labels (groups = rows per day, in order)."""
    day = np.repeat(np.arange(len(groups)), groups)

    def ic(preds, data):
        frame = pd.DataFrame({"d": day, "p": preds, "y": data.get_label()})
        ranks = frame.groupby("d")[["p", "y"]].rank(pct=True)
        ranks["d"] = day
        value = ranks.groupby("d").corr().xs("p", level=1)["y"].mean()
        return "daily_ic", float(value), True

    return ic


class Linear:
    """Multinomial logistic regression on stock feature ranks.

    Ranks are centred on 0 and missing ranks set to the middle (0).
    """

    def __init__(
        self, features: list[str], name: str = "linear", label: str = "y"
    ):
        self.features = features
        self.name = name
        self.label = label
        self.model = LogisticRegression(max_iter=500)

    def _x(self, df: pd.DataFrame, rows) -> np.ndarray:
        x = matrix(df, self.features, rows) - 0.5
        return np.nan_to_num(x, nan=0.0)

    def fit(self, df, train, fit, valid, target):
        """Fit on all training rows (no early stopping needed).

        train, fit, valid: row positions in df.
        """
        self.model.fit(self._x(df, train), labels(df, target, train))
        return self

    def predict(self, df: pd.DataFrame, rows) -> np.ndarray:
        return score(self.model.predict_proba(self._x(df, rows)))

    def importance(self) -> pd.Series:
        """Coefficient of the best class minus the worst class."""
        coef = self.model.coef_
        return pd.Series(coef[2] - coef[0], index=self.features)


class GBDT:
    """LightGBM (multiclass or lambdarank), early stopping on the
    validation days, then refit on all training days with the best
    number of rounds."""

    def __init__(
        self,
        features: list[str],
        name: str = "lgbm",
        label: str = "y",
        objective: str = "multiclass",
    ):
        if objective not in ("multiclass", "lambdarank"):
            raise ValueError(f"unknown objective {objective!r}")
        self.features = features
        self.name = name
        self.label = label
        self.objective = objective
        self.params = LGBM_PARAMS if objective == "multiclass" else RANK_PARAMS
        self.best_rounds = None

    def _data(self, df, rows, target, reference=None):
        """Dataset of some rows; for ranking, rows must be sorted by
        date (one query group per day)."""
        group = None
        if self.objective == "lambdarank":
            dates = df["date"].to_numpy()[rows]
            if (dates[1:] < dates[:-1]).any():
                raise ValueError("rows must be sorted by date for ranking")
            group = np.unique(dates, return_counts=True)[1]
            label = day_deciles(df[target].to_numpy()[rows], group)
        else:
            label = labels(df, target, rows)
        return lgb.Dataset(
            matrix(df, self.features, rows),
            label=label,
            group=group,
            reference=reference,
            free_raw_data=True,
        )

    def fit(self, df, train, fit, valid, target):
        """Early stopping on (fit, valid), then refit on `train`.

        train, fit, valid: row positions in df.
        """
        d_fit = self._data(df, fit, target)
        d_valid = self._data(df, valid, target, reference=d_fit)
        feval = None
        if self.objective == "lambdarank":
            feval = daily_ic_metric(d_valid.get_group())
        probe = lgb.train(
            self.params,
            d_fit,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[d_valid],
            feval=feval,
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        self.best_rounds = max(probe.best_iteration, 1)
        del probe, d_fit, d_valid
        self.model = lgb.train(
            self.params,
            self._data(df, train, target),
            num_boost_round=self.best_rounds,
        )
        return self

    def predict(self, df: pd.DataFrame, rows) -> np.ndarray:
        x = matrix(df, self.features, rows)
        out = self.model.predict(x, num_iteration=self.best_rounds)
        return out if self.objective == "lambdarank" else score(out)

    def importance(self) -> pd.Series:
        """Total gain of each feature, as a share of the total."""
        gain = self.model.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.features)
