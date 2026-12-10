"""Tests of ml/backtest.py. Run from the repo root:
python -m ml.tests.test_backtest
"""

import numpy as np
import pandas as pd

from ml.backtest import (
    Rules,
    benchmark_open_to_open,
    metrics,
    open_to_open,
    simulate,
)

DAYS = pd.bdate_range("2020-01-01", periods=30)


def test_open_to_open_returns():
    close = 100 * 1.01 ** np.arange(len(DAYS))
    panel = pd.DataFrame(
        {
            "date": DAYS,
            "company_id": "A",
            "open": close * 0.99,
            "close": close,
            "ret": pd.Series(close).pct_change(),
        }
    )
    split = panel.copy()  # 2:1 split on day 10: levels halve, ret same
    split.loc[10:, ["open", "close"]] /= 2
    for p in (panel, split):
        r = open_to_open(p)["r"].to_numpy()
        assert np.allclose(r[:-1], 0.01)
        assert np.isclose(r[-1], 1 / 0.99 - 1)  # last day: open -> close


def test_benchmark_open_to_open():
    close = 100 * 1.02 ** np.arange(len(DAYS))
    prices = pd.DataFrame(
        {"Open": close * 0.98, "Close": close, "Adj Close": close},
        index=DAYS,
    )
    assert np.allclose(benchmark_open_to_open(prices), 0.02)


def returns_and_scores(t=12):
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, (t, 3))
    scores = np.tile([3.0, 2.0, 1.0], (t, 1))  # A best, then B, then C
    return returns, scores


def test_timing_and_costs():
    returns, scores = returns_and_scores()
    out = simulate(scores, returns, Rules(n=1, sell_rank=None, cost_bps=10))
    net = out["net"]
    assert net[0] == 0  # decided at the close of day 0
    assert np.isclose(net[1], (1 - 0.001) * (1 + returns[1, 0]) - 1)
    assert np.allclose(net[2:], returns[2:, 0])  # no more trades
    assert out["traded"][1] == 1 and out["traded"][2:].sum() == 0


def test_buffer_keeps_a_stock_that_slips():
    returns, scores = returns_and_scores()
    scores[5:] = [2.0, 3.0, 1.0]  # A falls to rank 2 at day 5
    with_buffer = simulate(
        scores, returns, Rules(n=1, sell_rank=2, cost_bps=0)
    )
    without = simulate(scores, returns, Rules(n=1, sell_rank=None, cost_bps=0))
    assert with_buffer["traded"][6:].sum() == 0  # A kept
    assert np.isclose(without["traded"][6], 2)  # sell A, buy B
    assert np.allclose(without["net"][6:], returns[6:, 1])


def test_equal_weight_reset_and_drift():
    returns = np.zeros((11, 2))
    returns[1, 0] = 0.10  # A gains 10% on day 1
    scores = np.ones((11, 2))
    out = simulate(scores, returns, Rules(n=2, step=5, cost_bps=0))
    assert np.isclose(out["net"][1], 0.05)
    # weights drift to 0.55/1.05 and 0.50/1.05, reset to 0.5 each
    assert np.isclose(out["traded"][6], 2 * (0.55 / 1.05 - 0.5))


def test_delisted_stock_becomes_cash():
    returns, scores = returns_and_scores()
    returns[4:, 0] = np.nan  # A has no price after day 3
    scores[4:, 0] = np.nan  # and is no longer eligible
    out = simulate(
        scores, returns, Rules(n=1, sell_rank=None, step=5, cost_bps=0)
    )
    assert np.allclose(out["net"][4:6], 0)  # cash until the rebalance
    assert np.allclose(out["net"][6:], returns[6:, 1])  # then B


def test_metrics():
    net = pd.Series(
        np.full(252, 0.001), index=pd.bdate_range("2020-01-01", periods=252)
    )
    m = metrics(net, bench=net * 0, traded=pd.Series(0.5, index=net.index))
    assert np.isclose(m["return /yr"], 1.001**252 - 1)
    assert np.isclose(m["excess /yr"], m["return /yr"])
    assert m["max drawdown"] == 0
    assert np.isclose(m["turnover /yr"], 126)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
