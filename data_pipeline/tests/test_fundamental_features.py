"""Tests of features/fundamental_features.py on synthetic XBRL facts.

Run: python data_pipeline/tests/test_fundamental_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.fundamental_features import (  # noqa: E402
    company_events,
    daily_features,
    known_at,
    quarterly_eps,
    sue,
    ttm,
)

T = pd.Timestamp


def fact(concept, start, end, val, filed, rank=0):
    return {
        "concept": concept,
        "rank": rank,
        "start": T(start) if start else pd.NaT,
        "end": T(end),
        "val": float(val),
        "filed": T(filed),
        "form": "10-Q",
    }


def facts(rows):
    return pd.DataFrame(rows)


def test_ttm_annual_plus_year_to_date():
    f = facts(
        [
            fact("revenue", "2020-01-01", "2020-12-31", 400, "2021-02-15"),
            fact("revenue", "2020-01-01", "2020-03-31", 100, "2020-04-30"),
            fact("revenue", "2021-01-01", "2021-03-31", 110, "2021-04-30"),
        ]
    )
    assert ttm(f, T("2020-12-31")) == 400
    assert ttm(f, T("2021-03-31")) == 400 + 110 - 100


def test_ttm_from_four_quarters():
    f = facts(
        [
            fact("revenue", s, e, v, "2021-05-01")
            for s, e, v in [
                ("2020-04-01", "2020-06-30", 10),
                ("2020-07-01", "2020-09-30", 20),
                ("2020-10-01", "2020-12-31", 30),
                ("2021-01-01", "2021-03-31", 40),
            ]
        ]
    )
    assert ttm(f, T("2021-03-31")) == 100


def test_point_in_time_and_corrections():
    f = facts(
        [
            fact("net_income", "2020-01-01", "2020-12-31", 400, "2021-02-15"),
            fact("net_income", "2020-01-01", "2020-12-31", 380, "2021-06-01"),
            fact(
                "net_income",
                "2020-01-01",
                "2020-12-31",
                999,
                "2021-02-15",
                rank=1,
            ),  # worse tag: ignored
        ]
    )
    before = known_at(f, T("2021-05-01"))
    after = known_at(f, T("2021-06-01"))
    assert before["val"].tolist() == [400]
    assert after["val"].tolist() == [380]
    assert len(known_at(f, T("2021-02-14"))) == 0


def test_quarterly_eps_and_sue():
    rows, eps = [], {}
    for year in range(2015, 2021):
        q = [1.0 + 0.1 * (year - 2015) + 0.01 * k for k in range(4)]
        if year == 2020:
            q[3] += 0.5  # surprise in the last quarter
        for k in range(3):  # Q1-Q3 reported, Q4 only through the year
            start = T(f"{year}-01-01") + pd.DateOffset(months=3 * k)
            end = start + pd.DateOffset(months=3) - pd.Timedelta(days=1)
            rows.append(fact("eps", start, end, q[k], end + pd.Timedelta(30)))
        rows.append(
            fact(
                "eps",
                f"{year}-01-01",
                f"{year}-09-30",
                sum(q[:3]),
                f"{year}-10-30",
            )
        )
        rows.append(
            fact(
                "eps",
                f"{year}-01-01",
                f"{year}-12-31",
                sum(q),
                f"{year + 1}-02-15",
            )
        )
        eps.update({T(f"{year}-12-31"): q[3]})
    series = quarterly_eps(facts(rows))
    assert len(series) == 24
    assert np.isclose(series[T("2020-12-31")], eps[T("2020-12-31")])
    diffs = series - series.shift(4)
    expected = diffs.iloc[-1] / diffs.iloc[-9:-1].std()
    assert np.isclose(sue(series), expected)
    assert sue(series) > 3


def test_events_and_split_adjusted_market_value():
    f = facts(
        [
            fact("net_income", "2020-01-01", "2020-12-31", 50, "2021-02-15"),
            fact("equity", None, "2020-12-31", 500, "2021-02-15"),
            fact("assets", None, "2020-12-31", 1000, "2021-02-15"),
            fact("shares", None, "2021-02-01", 100, "2021-02-15"),
        ]
    )
    events = company_events(f).assign(company_id="A")
    days = pd.bdate_range("2021-02-10", "2021-03-10")
    split_day = T("2021-03-01")
    price = np.where(days < split_day, 20.0, 10.0)  # 2:1 split
    panel = pd.DataFrame(
        {
            "date": days,
            "company_id": "A",
            "close_unadj": price,
            "splits": np.where(days == split_day, 2.0, 0.0),
        }
    )
    out = daily_features(panel, events).set_index("date")
    assert np.isnan(out.loc[T("2021-02-15"), "ep"])  # filing day itself
    assert np.isclose(out.loc[T("2021-02-16"), "ep"], 50 / 2000)
    assert np.isclose(out.loc[T("2021-03-05"), "ep"], 50 / 2000)
    assert np.isclose(out.loc[T("2021-03-05"), "bm"], 500 / 2000)
    assert out.loc[T("2021-02-16"), "days_since_report"] == 1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
