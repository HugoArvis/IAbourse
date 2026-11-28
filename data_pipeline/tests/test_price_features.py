"""Tests of features/price_features.py on synthetic prices.

Run: python data_pipeline/tests/test_price_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.price_features import (  # noqa: E402
    MARKET_FEATURES,
    build,
    market_returns,
    raw_features,
)

DAYS = pd.bdate_range("2019-01-01", periods=320)
RNG = np.random.default_rng(0)


def company(cid, ret):
    """Prices from daily total returns; open 0.5% below the close."""
    close = 50 * np.cumprod(1 + ret)
    return pd.DataFrame(
        {
            "date": DAYS,
            "company_id": cid,
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": 1e6 * (1 + RNG.random(len(DAYS))),
            "ret": ret,
        }
    )


def random_panel(n=6):
    return pd.concat(
        [company(f"C{i}", RNG.normal(0, 0.01, len(DAYS))) for i in range(n)],
        ignore_index=True,
    )


def members(cids):
    return pd.DataFrame(
        {"company_id": list(cids), "start": DAYS[0], "end": pd.NaT}
    )


def raw(panel):
    p = panel.sort_values(["company_id", "date"]).reset_index(drop=True)
    market = market_returns(p, np.ones(len(p), dtype=bool))
    return p, raw_features(p, market)


def test_no_look_ahead():
    panel = random_panel()
    spells = members(panel["company_id"].unique())
    full = build(panel, spells, start=DAYS[0])
    for k in (260, 290, 319):
        cut = build(panel[panel["date"] <= DAYS[k]], spells, start=DAYS[0])
        a = full[full["date"] == DAYS[k]].reset_index(drop=True)
        b = cut[cut["date"] == DAYS[k]].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


def test_known_values_constant_growth():
    g = 0.001
    p, f = raw(company("A", np.full(len(DAYS), g)))
    last = f.iloc[-1]
    assert np.isclose(last["mom_12_1"], (1 + g) ** 231 - 1)
    assert np.isclose(last["mom_6_1"], (1 + g) ** 105 - 1)
    assert np.isclose(last["rev_21"], (1 + g) ** 21 - 1)
    assert np.isclose(last["vol_63"], 0, atol=1e-12)
    assert np.isclose(last["high_52w"], 0, atol=1e-12)  # at its high
    assert np.isclose(last["range_21"], 0.03)


def test_overnight_plus_intraday_is_total():
    p, f = raw(random_panel(1))
    total = np.log1p(p["ret"]).rolling(21).sum()
    both = f["overnight_21"] + f["intraday_21"]
    assert np.allclose(both.iloc[30:], total.iloc[30:])


def test_beta_one_when_stocks_move_together():
    ret = RNG.normal(0, 0.01, len(DAYS))
    panel = pd.concat([company("A", ret), company("B", ret)])
    p, f = raw(panel)
    assert np.allclose(f["beta_252"].dropna(), 1)
    assert np.allclose(f["ivol_63"].dropna(), 0, atol=1e-7)


def test_missing_days_rule():
    ret = RNG.normal(0, 0.01, len(DAYS))
    ret[-10:] = np.nan  # 10 of the last 21 days unknown (> 20%)
    ret[-80:-60] = np.nan  # spin-off-like hole, 20 days
    p, f = raw(company("A", ret))
    assert np.isnan(f["rev_21"].iloc[-1])
    assert np.isnan(f["vol_21"].iloc[-1])
    assert not np.isnan(f["vol_252"].iloc[-1])  # 30 of 252 missing


def test_ranks_and_market_features():
    panel = random_panel()
    out = build(panel, members(panel["company_id"].unique()), start=DAYS[0])
    stock = out.drop(columns=["date", "company_id", *MARKET_FEATURES])
    values = stock.to_numpy()
    assert np.nanmin(values) > 0 and np.nanmax(values) <= 1
    per_day = out.groupby("date")[MARKET_FEATURES].nunique(dropna=False)
    assert (per_day <= 1).all().all()


def test_membership_and_start():
    panel = random_panel(3)
    spells = members(["C0", "C1"])  # C2 never a member
    out = build(panel, spells, start=DAYS[100])
    assert set(out["company_id"]) == {"C0", "C1"}
    assert out["date"].min() == DAYS[100]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
