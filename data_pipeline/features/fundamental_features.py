"""Fundamental features from XBRL facts, known at the close of day t.

Rules (decided 2026-12-01):
  - source: SEC companyfacts (sources/xbrl.py), all CIKs of a company;
  - a value is usable from the trading day after its filing date (the
    SEC gives the day, not the time); a corrected value replaces the
    original only from the correction's filing date;
  - flows (revenue, income, cash flow) over the trailing 12 months;
    balance-sheet items at their latest date;
  - missing items (e.g. gross profit of banks) stay NaN;
  - features ranked among the members of the day, like the others.

Point in time: fundamentals change only on filing dates. At each filing
date f of a company, everything known at f is recomputed ("event");
each trading day t uses the last event with f < t.

Trailing 12 months (TTM) at the latest period end E:
  the annual value if E ends a fiscal year, otherwise
  last annual + year-to-date at E - year-to-date one year earlier,
  otherwise the sum of four quarters.
Quarterly EPS for the earnings surprise: reported quarters, and the
fourth quarter as annual minus nine months.

Market value = unadjusted close x shares outstanding (cover page of the
latest report, adjusted for splits since that date; the weighted
average diluted shares when the cover page looks like one share class
only).

Features:
  ep, bm, sp, cfp        earnings, book equity, sales, operating cash
                         flow / market value
  log_mcap               log market value (size)
  gp_assets              gross profit / assets (Novy-Marx 2013); gross
                         profit = revenue - cost of revenue if absent
  roe, roa               net income / equity (equity > 0), / assets
  op_margin              operating income / revenue
  accruals               (net income - operating cash flow) / assets
  leverage               liabilities / assets
  asset_growth           assets / assets one year earlier - 1
  sales_growth           revenue TTM / revenue TTM one year earlier - 1
  earnings_change        change of net income TTM over a year / assets
  share_issuance         split-adjusted shares / one year earlier - 1
  sue                    (EPS_q - EPS_q-4) / std of that difference over
                         the previous 8 quarters (at least 4)
  days_since_report      calendar days since the last filing

Output: cache/features_fundamental.parquet
Usage: python data_pipeline/features/fundamental_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.labels import START, member_mask  # noqa: E402
from sources.xbrl import company_ciks, company_facts  # noqa: E402

CACHE = ROOT / "cache"
FLOWS = [
    "revenue",
    "net_income",
    "gross_profit",
    "cost_of_revenue",
    "operating_income",
    "cfo",
]
INSTANTS = ["assets", "equity", "liabilities"]
STALE_DAYS = 400  # no filing for that long: fundamentals unknown
FEATURES = [
    "ep",
    "bm",
    "sp",
    "cfp",
    "log_mcap",
    "gp_assets",
    "roe",
    "roa",
    "op_margin",
    "accruals",
    "leverage",
    "asset_growth",
    "sales_growth",
    "earnings_change",
    "share_issuance",
    "sue",
    "days_since_report",
]
DAY = pd.Timedelta(days=1)
EPOCH = np.datetime64("1970-01-01", "D")
CONCEPTS = FLOWS + INSTANTS + ["eps", "shares", "shares_wavg"]
NO_START = -1  # balance-sheet items have no start date


def to_days(dates) -> np.ndarray:
    """Dates as int64 day numbers (NaT -> NO_START)."""
    d = pd.to_datetime(pd.Series(dates)).to_numpy().astype("datetime64[D]")
    out = (d - EPOCH).astype(np.int64)
    out[np.isnat(d)] = NO_START
    return out


def to_date(day) -> pd.Timestamp:
    return (
        pd.NaT
        if day is None or day == NO_START
        else (pd.Timestamp(EPOCH + np.timedelta64(int(day), "D")))
    )


class FactArrays:
    """Facts of one company as numpy arrays (pandas is too slow for the
    thousands of tiny selections made at every filing date).

    Rows are sorted best tag first, then latest filing first: the first
    row of a (concept, start, end) among those filed by f is the value
    known at f.
    """

    def __init__(self, facts: pd.DataFrame):
        f = facts[facts["concept"].isin(CONCEPTS)]
        f = f.sort_values(["rank", "filed"], ascending=[True, False])
        self.concept = f["concept"].map(CONCEPTS.index).to_numpy(np.int64)
        self.start = to_days(f["start"])
        self.end = to_days(f["end"])
        self.val = f["val"].to_numpy(np.float64)
        self.filed = to_days(f["filed"])
        start = np.where(self.start == NO_START, 0, self.start)
        self.key = self.concept * 10**10 + start * 10**5 + self.end

    def known(self, f: int) -> dict:
        """{concept: (start, end, val)} of the values known at day f."""
        idx = np.flatnonzero(self.filed <= f)
        _, first = np.unique(self.key[idx], return_index=True)
        sel = idx[first]
        out = {}
        for code, name in enumerate(CONCEPTS):
            m = sel[self.concept[sel] == code]
            out[name] = (self.start[m], self.end[m], self.val[m])
        return out


def known_at(facts: pd.DataFrame, f) -> pd.DataFrame:
    """Facts known at date f, one value per (concept, start, end)."""
    k = FactArrays(facts).known(int(to_days([f])[0]))
    rows = [
        pd.DataFrame({"concept": c, "start": s, "end": e, "val": v})
        for c, (s, e, v) in k.items()
        if len(v)
    ]
    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["concept", "start", "end", "val"])
    )


def ttm_days(s, e, v, end: int) -> float:
    """Trailing 12-month value of one concept for the period ending at
    day `end` (arrays of flows: start, end, value)."""
    d = e - s
    annual = (d >= 350) & (d <= 380)
    hit = annual & (np.abs(e - end) <= 10)
    if hit.any():
        return v[hit][0]
    last = annual & (e < end) & (e > end - 380)
    if last.any():
        cand = np.flatnonzero(last)
        i = cand[np.argmax(e[cand])]
        cur = np.flatnonzero(
            (np.abs(e - end) <= 10) & (np.abs(s - (e[i] + 1)) <= 10)
        )
        if len(cur):
            c = cur[0]
            prev = (np.abs(e - (e[c] - 365)) <= 15) & (
                np.abs(d - (e[c] - s[c])) <= 15
            )
            if prev.any():
                return v[i] + v[c] - v[prev][0]
    quarter = (d >= 80) & (d <= 100)
    total = 0.0
    for k in range(4):
        m = quarter & (np.abs(e - (end - 91 * k)) <= 15)
        if not m.any():
            return np.nan
        total += v[m][0]
    return total


def ttm(flows: pd.DataFrame, end) -> float:
    """ttm_days on a DataFrame (columns start, end, val)."""
    return ttm_days(
        to_days(flows["start"]),
        to_days(flows["end"]),
        flows["val"].to_numpy(np.float64),
        int(to_days([end])[0]),
    )


def quarterly_eps_days(s, e, v):
    """Quarterly EPS (ends, values sorted by end).

    Reported quarters, and Q4 as the annual EPS minus nine months.
    """
    d = e - s
    q = (d >= 80) & (d <= 100)
    ends, idx = np.unique(e[q], return_index=True)
    vals = v[q][idx]
    extra_e, extra_v = [], []
    nine = (d >= 260) & (d <= 290)
    for i in np.flatnonzero((d >= 350) & (d <= 380)):
        if len(ends) and (np.abs(ends - e[i]) <= 10).any():
            continue
        n = nine & (np.abs(e - (e[i] - 91)) <= 15) & (np.abs(s - s[i]) <= 10)
        if n.any():
            extra_e.append(e[i])
            extra_v.append(v[i] - v[n][0])
    ends = np.r_[ends, extra_e]
    vals = np.r_[vals, extra_v]
    order = np.argsort(ends, kind="stable")
    return ends[order], vals[order]


def quarterly_eps(eps: pd.DataFrame) -> pd.Series:
    """quarterly_eps_days on a DataFrame, as a Series indexed by end."""
    ends, vals = quarterly_eps_days(
        to_days(eps["start"]),
        to_days(eps["end"]),
        eps["val"].to_numpy(np.float64),
    )
    return pd.Series(vals, index=[to_date(x) for x in ends])


def sue_days(ends, vals) -> float:
    """Standardized unexpected earnings of the latest quarter."""
    if len(ends) < 2:
        return np.nan
    diff_e, diff_v = [], []
    for j in range(len(ends)):
        prior = np.flatnonzero(np.abs(ends - (ends[j] - 365)) <= 15)
        if len(prior):
            diff_e.append(ends[j])
            diff_v.append(vals[j] - vals[prior[0]])
    if not diff_e or diff_e[-1] != ends[-1]:
        return np.nan
    past = np.array(diff_v[:-1][-8:])
    if len(past) < 4 or past.std(ddof=1) == 0:
        return np.nan
    return diff_v[-1] / past.std(ddof=1)


def sue(eps_q: pd.Series) -> float:
    """sue_days on a Series of quarterly EPS indexed by period end."""
    return sue_days(to_days(eps_q.index), eps_q.to_numpy(np.float64))


def _instant(arrays, tol: int):
    """(value, day) of the latest balance-sheet value, and one year
    earlier (tolerance in days)."""
    _, e, v = arrays
    if not len(v):
        return np.nan, NO_START, np.nan, NO_START
    order = np.argsort(e, kind="stable")
    e, v = e[order], v[order]
    prev = np.flatnonzero(np.abs(e - (e[-1] - 365)) <= tol)
    if len(prev):
        return v[-1], e[-1], v[prev[-1]], e[prev[-1]]
    return v[-1], e[-1], np.nan, NO_START


def event_values(k: dict, f: int) -> dict:
    """Fundamentals known at filing day f (k = FactArrays.known(f))."""
    ni = k["net_income"]
    if not len(ni[2]):
        return {"report_date": f}
    end = int(ni[1].max())
    out = {"report_date": f, "period_end": end}
    for concept in FLOWS:
        s, e, v = k[concept]
        out[concept] = ttm_days(s, e, v, end) if len(v) else np.nan
        prev = np.flatnonzero(np.abs(e - (end - 365)) <= 15)
        out[concept + "_1y"] = (
            ttm_days(s, e, v, int(e[prev[0]])) if len(prev) else np.nan
        )
    for concept in INSTANTS:
        val, _, val_1y, _ = _instant(k[concept], 15)
        out[concept], out[concept + "_1y"] = val, val_1y
    sh, sh_day, sh1, sh1_day = _instant(k["shares"], 45)
    _, we, wv = k["shares_wavg"]
    if len(wv):
        order = np.argsort(we, kind="stable")
        we, wv = we[order], wv[order]
        ratio = sh / wv[-1] if wv[-1] else np.nan
        if not (0.6 <= ratio <= 1.6):  # missing or one share class only
            sh, sh_day = wv[-1], we[-1]
            prev = np.flatnonzero(np.abs(we - (we[-1] - 365)) <= 15)
            sh1, sh1_day = (
                (wv[prev[-1]], we[prev[-1]])
                if len(prev)
                else (np.nan, NO_START)
            )
    out.update(
        shares=sh, shares_date=sh_day, shares_1y=sh1, shares_1y_date=sh1_day
    )
    s, e, v = k["eps"]
    out["sue"] = sue_days(*quarterly_eps_days(s, e, v)) if len(v) else np.nan
    return out


def company_events(facts: pd.DataFrame) -> pd.DataFrame:
    """One row per filing date with the fundamentals known then."""
    arrays = FactArrays(facts)
    rows = [event_values(arrays.known(f), f) for f in np.unique(arrays.filed)]
    events = pd.DataFrame(rows)
    for col in ("report_date", "period_end", "shares_date", "shares_1y_date"):
        if col in events:
            events[col] = [
                to_date(x) if pd.notna(x) else pd.NaT for x in events[col]
            ]
    return events


def split_factor(p: pd.DataFrame) -> pd.Series:
    """Cumulative split ratio of each company up to each day."""
    ratio = p["splits"].where(p["splits"] > 0, 1.0).fillna(1.0)
    return np.exp(np.log(ratio).groupby(p["company_id"]).cumsum())


def daily_features(p: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Raw features for each panel row (p sorted by company, date)."""
    p = p.copy()
    p["date"] = p["date"].astype("datetime64[ns]")
    p["cum_split"] = split_factor(p)
    ev = events.dropna(subset=["report_date"]).copy()
    for col in ("report_date", "shares_date", "shares_1y_date"):
        ev[col] = pd.to_datetime(ev[col]).astype("datetime64[ns]")
    ev["available"] = ev["report_date"] + DAY  # usable after f
    ev = ev.sort_values("available")
    d = (
        pd.merge_asof(
            p.sort_values("date"),
            ev,
            left_on="date",
            right_on="available",
            by="company_id",
            direction="backward",
        )
        .sort_values(["company_id", "date"])
        .reset_index(drop=True)
    )

    def split_at(date_col):
        """Cumulative split factor of the company at another date."""
        q = d[["company_id", date_col]].rename(columns={date_col: "date"})
        q["row"] = np.arange(len(q))
        ref = p[["company_id", "date", "cum_split"]].sort_values("date")
        m = pd.merge_asof(
            q.dropna(subset=["date"]).sort_values("date"),
            ref,
            on="date",
            by="company_id",
            direction="backward",
        )
        out = pd.Series(np.nan, index=d.index)
        out[m["row"].to_numpy()] = m["cum_split"].to_numpy()
        return out.fillna(1.0)  # dates before the panel: no split known

    shares = d["shares"] * d["cum_split"] / split_at("shares_date")
    shares_1y = d["shares_1y"] * d["cum_split"] / split_at("shares_1y_date")
    mcap = (d["close_unadj"] * shares).where(lambda x: x > 0)
    assets = d["assets"].where(d["assets"] > 0)
    liabilities = d["liabilities"].fillna(d["assets"] - d["equity"])

    f = pd.DataFrame({"date": d["date"], "company_id": d["company_id"]})
    f["ep"] = d["net_income"] / mcap
    f["bm"] = d["equity"] / mcap
    f["sp"] = d["revenue"] / mcap
    f["cfp"] = d["cfo"] / mcap
    f["log_mcap"] = np.log(mcap)
    # Gross profit: reported, otherwise revenue - cost of revenue
    gross = d["gross_profit"].fillna(d["revenue"] - d["cost_of_revenue"])
    f["gp_assets"] = gross / assets
    f["roe"] = d["net_income"] / d["equity"].where(d["equity"] > 0)
    f["roa"] = d["net_income"] / assets
    f["op_margin"] = d["operating_income"] / d["revenue"].where(
        d["revenue"] > 0
    )
    f["accruals"] = (d["net_income"] - d["cfo"]) / assets
    f["leverage"] = liabilities / assets
    f["asset_growth"] = assets / d["assets_1y"].where(d["assets_1y"] > 0) - 1
    f["sales_growth"] = (
        d["revenue"] / d["revenue_1y"].where(d["revenue_1y"] > 0) - 1
    )
    f["earnings_change"] = (d["net_income"] - d["net_income_1y"]) / assets
    f["share_issuance"] = shares / shares_1y.where(shares_1y > 0) - 1
    f["sue"] = d["sue"]
    f["days_since_report"] = (d["date"] - d["report_date"]).dt.days
    stale = ~(f["days_since_report"] <= STALE_DAYS)  # also NaN reports
    f.loc[stale, FEATURES] = np.nan
    return f.replace([np.inf, -np.inf], np.nan)


def all_events(membership: pd.DataFrame, companies) -> pd.DataFrame:
    frames = []
    ciks = company_ciks(membership)
    for comp in companies:
        parts = [company_facts(c, fetch=False) for c in ciks.get(comp, [])]
        parts = [p for p in parts if len(p)]
        if parts:
            facts = pd.concat(parts, ignore_index=True)
            frames.append(company_events(facts).assign(company_id=comp))
    return pd.concat(frames, ignore_index=True)


def build(
    panel, membership, events, start=START, chunk: int = 100
) -> pd.DataFrame:
    """Ranked features of the member-days from `start`.

    Raw features are computed `chunk` companies at a time (float32) to
    keep memory low; ranks need every company of a day, so they come
    last.
    """
    p = panel[["date", "company_id", "close_unadj", "splits"]]
    p = p.sort_values(["company_id", "date"]).reset_index(drop=True)
    keep = member_mask(p, membership) & (p["date"] >= start).to_numpy()
    companies = p["company_id"].unique()
    parts = []
    for i in range(0, len(companies), chunk):
        group = set(companies[i : i + chunk])
        rows = p["company_id"].isin(group).to_numpy()
        raw = daily_features(
            p[rows].reset_index(drop=True),
            events[events["company_id"].isin(group)],
        )  # same order as p[rows]
        raw = raw[keep[rows]]
        parts.append(raw.astype({c: np.float32 for c in FEATURES}))
    raw = pd.concat(parts, ignore_index=True)
    out = raw[["date", "company_id"]].copy()
    for col in FEATURES:
        ranks = raw[col].groupby(out["date"]).rank(pct=True)
        out[col] = ranks.astype(np.float32)
    return out


def main():
    panel = pd.read_parquet(
        CACHE / "price_panel.parquet",
        columns=["date", "company_id", "close_unadj", "splits"],
    )
    membership = pd.read_parquet(CACHE / "sp500_membership.parquet")
    events = all_events(membership, panel["company_id"].unique())
    events.to_parquet(CACHE / "fundamental_events.parquet")
    features = build(panel, membership, events)
    features.to_parquet(CACHE / "features_fundamental.parquet")
    print(
        f"{len(features):,} member-days, "
        f"{features['company_id'].nunique()} companies, "
        f"{len(FEATURES)} features, {len(events):,} filing events"
    )
    missing = features[FEATURES].isna().mean()
    print("missing share per feature:")
    print(missing.round(4).to_string())


if __name__ == "__main__":
    main()
