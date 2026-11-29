"""Tests of features/peer_features.py on synthetic returns.

Run: python data_pipeline/tests/test_peer_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.peer_features import (  # noqa: E402
    N_FACTORS,
    build,
    estimate,
    leave_one_out_mean,
    month_ends,
)

DAYS = pd.bdate_range("2019-01-01", periods=420)
RNG = np.random.default_rng(1)
N = 40


def synthetic():
    """Returns = 3 factors x loadings + noise; 2 sectors."""
    factors = RNG.normal(0, 0.01, (len(DAYS), 3))
    loadings = RNG.normal(1, 0.5, (N, 3))
    noise = RNG.normal(0, 0.01, (len(DAYS), N))
    ret = factors @ loadings.T + noise
    cids = [f"C{i:02d}" for i in range(N)]
    panel = pd.DataFrame(ret, index=DAYS, columns=cids).stack()
    panel = panel.rename("ret").rename_axis(["date", "company_id"])
    panel = panel.reset_index()
    membership = pd.DataFrame(
        {"company_id": cids, "start": DAYS[0], "end": pd.NaT}
    )
    industries = pd.DataFrame(
        {"company_id": cids, "industry": ["A", "B"] * (N // 2)}
    )
    return panel, membership, industries, noise


def test_month_ends():
    ends = month_ends(DAYS, DAYS[300])
    assert all(e in DAYS for e in ends)
    assert all(
        pd.Timestamp(e) + pd.offsets.BDay(1) not in ends
        or pd.Timestamp(e).month
        != (pd.Timestamp(e) + pd.offsets.BDay(1)).month
        for e in ends
    )
    assert ends[0] < DAYS[300]


def test_pca_recovers_factor_structure():
    panel, _, _, noise = synthetic()
    returns = panel.pivot(index="date", columns="company_id", values="ret")
    window = returns.iloc[:252]
    exposures, r2, absorption = estimate(window, np.ones(N, dtype=bool))
    assert exposures.shape == (N, N_FACTORS)
    assert r2.min() > 0.5  # factors explain most of each stock
    assert 0.5 < absorption <= 1


def test_leave_one_out_mean():
    returns = pd.DataFrame(
        {
            "a": [0.01, 0.02],
            "b": [0.03, 0.04],
            "c": [0.05, np.nan],
            "d": [0.5, 0.5],
        }
    )
    member = returns.notna() & True
    member["d"] = False  # not a member: never counted as a peer
    group = pd.DataFrame(
        {"a": ["x", "x"], "b": ["x", "x"], "c": ["x", "x"], "d": ["x", "x"]}
    )
    out = leave_one_out_mean(returns, member, group)
    assert np.isclose(out.loc[0, "a"], (0.03 + 0.05) / 2)
    assert np.isclose(out.loc[1, "a"], 0.04)  # c has no return that day
    assert np.isclose(out.loc[0, "d"], (0.01 + 0.03 + 0.05) / 3)


def test_no_look_ahead():
    panel, membership, industries, _ = synthetic()
    full = build(panel, membership, industries, start=DAYS[300])
    for k in (330, 385, 419):
        cut = build(
            panel[panel["date"] <= DAYS[k]],
            membership,
            industries,
            start=DAYS[300],
        )
        a = full[full["date"] == DAYS[k]].reset_index(drop=True)
        b = cut[cut["date"] == DAYS[k]].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


def test_residual_features_follow_the_noise():
    panel, membership, industries, noise = synthetic()
    out = build(panel, membership, industries, start=DAYS[300])
    day = out[out["date"] == DAYS[-1]].set_index("company_id")
    true = pd.Series(
        noise[-5:].sum(axis=0), index=[f"C{i:02d}" for i in range(N)]
    )
    corr = day["resid_rev_5"].corr(true.rank(pct=True), method="spearman")
    assert corr > 0.8, corr
    stock = day.drop(columns=["date", "absorption_ratio"])
    values = stock.to_numpy(dtype=float)
    assert np.nanmin(values) > 0 and np.nanmax(values) <= 1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
