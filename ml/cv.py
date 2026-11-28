"""Walk-forward folds with a purge gap (expanding training window).

For each test year Y: train on every day before Y minus GAP trading
days, test on the days of Y. For early stopping, the training window is
split again the same way: `fit` days, a gap, then the last `valid_days`.

A label of day t uses prices up to t+1+h; with GAP >= h+2 no training
label overlaps the days that follow the gap.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.data import GAP


@dataclass
class Fold:
    year: int
    train: np.ndarray  # every training day (sorted)
    fit: np.ndarray  # training days used while early stopping
    valid: np.ndarray  # last training days, early stopping only
    test: np.ndarray


def walk_forward(
    dates, first_year=2015, last_year=2023, gap=GAP, valid_days=252
) -> list[Fold]:
    days = np.sort(pd.unique(pd.Series(dates)))
    years = pd.DatetimeIndex(days).year
    folds = []
    for year in range(first_year, last_year + 1):
        test = days[years == year]
        if len(test) == 0:
            continue
        train = days[: max(np.searchsorted(days, test[0]) - gap, 0)]
        valid = train[-valid_days:]
        fit = train[: max(len(train) - valid_days - gap, 0)]
        folds.append(Fold(year, train, fit, valid, test))
    return folds
