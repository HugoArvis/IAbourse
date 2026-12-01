"""Tests of ml/ (folds, score, evaluation, models on synthetic data).

Run from the repo root: python -m ml.tests.test_ml
"""

import numpy as np
import pandas as pd

from ml.cv import walk_forward
from ml.data import GAP, HOLDOUT_START, development
from ml.evaluate import daily_ic, top_n
from ml.models import GBDT, Linear, matrix, score

DAYS = pd.bdate_range("2010-01-04", "2024-06-28")
RNG = np.random.default_rng(0)


def gap_between(days, a, b):
    """Trading days strictly between day a and day b."""
    return np.searchsorted(days, b) - np.searchsorted(days, a) - 1


def test_folds_are_purged_and_ordered():
    folds = walk_forward(DAYS)
    assert [f.year for f in folds] == list(range(2015, 2024))
    for f in folds:
        assert pd.Timestamp(f.test[0]).year == f.year
        assert pd.Timestamp(f.test[-1]).year == f.year
        assert gap_between(DAYS, f.train[-1], f.test[0]) >= GAP
        assert gap_between(DAYS, f.fit[-1], f.valid[0]) >= GAP
        assert f.valid[-1] == f.train[-1] and len(f.valid) == 252
        assert f.train[0] == DAYS[0]  # expanding window


def test_gap_covers_the_longest_label():
    # label of day t ends at the open of t+1+21: before the test start
    assert GAP >= 21 + 2


def test_development_labels_end_before_holdout():
    df = pd.DataFrame({"date": DAYS})
    dev = development(df)
    last = dev["date"].max()
    first_holdout = DAYS[DAYS >= HOLDOUT_START][0]
    assert gap_between(DAYS, last, first_holdout) >= 21 + 1
    assert last.year == 2023


def test_score_and_expected_class_rank_alike():
    p = RNG.dirichlet([1, 1, 1], size=200)
    expected_class = p[:, 1] + 2 * p[:, 2]
    assert np.allclose(expected_class, 1 + score(p))


def test_daily_ic_and_top_n():
    dates = pd.Series(np.repeat(DAYS[:3], 100))
    x = pd.Series(RNG.normal(size=300))
    assert np.allclose(daily_ic(dates, x, x), 1)
    assert np.allclose(daily_ic(dates, x, -x), -1)
    top = top_n(dates, x, x, n=10)
    best = x.groupby(dates).apply(lambda s: s.nlargest(10).mean())
    assert np.allclose(top.to_numpy(), best.to_numpy())


def synthetic(n_days=300, n_stocks=200):
    """Feature f1 predicts the tercile; f2 is noise."""
    d = pd.DataFrame(
        {
            "date": np.repeat(DAYS[:n_days], n_stocks),
            "f1": RNG.random(n_days * n_stocks),
            "f2": RNG.random(n_days * n_stocks),
        }
    )
    signal = d["f1"] + RNG.normal(0, 0.5, len(d))
    d["y_5"] = signal.groupby(d["date"]).transform(
        lambda s: pd.qcut(s, 3, labels=False)
    )
    return d, signal


def test_models_learn_a_planted_signal():
    d, signal = synthetic()
    pos = np.arange(len(d))
    train = pos[d["date"] < DAYS[200]]
    fit = pos[d["date"] < DAYS[150]]
    valid = pos[(d["date"] >= DAYS[150]) & (d["date"] < DAYS[200])]
    test = pos[d["date"] >= DAYS[200]]
    for model in (Linear(["f1", "f2"]), GBDT(["f1", "f2"])):
        model.fit(d, train, fit, valid, "y_5")
        scores = pd.Series(model.predict(d, test), index=d.index[test])
        ic = daily_ic(d["date"].iloc[test], scores, signal.iloc[test]).mean()
        assert ic > 0.3, (model.name, ic)
        imp = model.importance()
        assert abs(imp["f1"]) > abs(imp["f2"]), model.name


def test_matrix_takes_rows_and_columns():
    d = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, np.nan, 6.0]})
    m = matrix(d, ["b", "a"], np.array([2, 1]))
    assert m.dtype == np.float32
    assert m[0].tolist() == [6.0, 3.0] and np.isnan(m[1, 0])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
