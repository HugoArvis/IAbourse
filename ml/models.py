"""Baseline models on tercile labels; score = P(best) - P(worst).

P(middle) + 2 P(best) (the expected class) equals 1 + P(best) - P(worst)
since the three probabilities sum to 1: both scores rank stocks alike.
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
MAX_ROUNDS = 2000
EARLY_STOP = 50


def score(proba: np.ndarray) -> np.ndarray:
    """P(best) - P(worst) from class probabilities (n, 3)."""
    return proba[:, 2] - proba[:, 0]


class Linear:
    """Multinomial logistic regression on stock feature ranks.

    Ranks are centred on 0 and missing ranks set to the middle (0).
    """

    name = "linear"

    def __init__(self, features: list[str]):
        self.features = features
        self.model = LogisticRegression(max_iter=500)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return (df[self.features] - 0.5).fillna(0).to_numpy(np.float32)

    def fit(self, train, fit, valid, target):
        """Fit on all training days (no early stopping needed)."""
        self.model.fit(self._x(train), train[target].astype(int))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return score(self.model.predict_proba(self._x(df)))

    def importance(self) -> pd.Series:
        """Coefficient of the best class minus the worst class."""
        coef = self.model.coef_
        return pd.Series(coef[2] - coef[0], index=self.features)


class GBDT:
    """LightGBM multiclass, early stopping on the validation days, then
    refit on all training days with the best number of rounds."""

    def __init__(self, features: list[str], name: str = "lgbm"):
        self.features = features
        self.name = name
        self.best_rounds = None

    def _data(self, df, target, reference=None):
        return lgb.Dataset(
            df[self.features],
            label=df[target].astype(int),
            reference=reference,
            free_raw_data=True,
        )

    def fit(self, train, fit, valid, target):
        """Early stopping on (fit, valid), then refit on `train`."""
        d_fit = self._data(fit, target)
        d_valid = self._data(valid, target, reference=d_fit)
        probe = lgb.train(
            LGBM_PARAMS,
            d_fit,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[d_valid],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        self.best_rounds = max(probe.best_iteration, 1)
        self.model = lgb.train(
            LGBM_PARAMS,
            self._data(train, target),
            num_boost_round=self.best_rounds,
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return score(
            self.model.predict(
                df[self.features], num_iteration=self.best_rounds
            )
        )

    def importance(self) -> pd.Series:
        """Total gain of each feature, as a share of the total."""
        gain = self.model.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.features)
