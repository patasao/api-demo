"""Production grids: period x group, at weekly, monthly or yearly granularity.

Shared engine behind the by-segment and by-rate-plan tabs. The snapshot is chosen per
month of the stay date - a closed month reports its realised figure, the current and
future months report OTB at the selected as-of - so a bucket spanning both is correct.
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from dashboard.core import metrics, periods
from dashboard.ui import tables

MEASURES = {"revenue": "Revenue", "rooms": "Rooms Sold", "arr": "ARR"}
GRANULARITIES = {"weekly": "Weekly", "monthly": "Monthly", "yearly": "Yearly"}
COMPARE_ROWS = ["Value", "ST-LY", "Variance", "Mix (%)"]
VALUES = ["room_sold", "revenue_net"]

PARTIAL_NOTE = ("* The selected date falls inside this period, so this figure is "
                "partly on the books and not yet final.")


def label(period_start: date, granularity: str, fy_start_month: int = 1) -> str:
    if granularity == "monthly":
        return period_start.strftime("%b-%Y")
    if granularity == "weekly":
        return f"W/C {period_start.strftime('%d %b %Y')}"
    if fy_start_month == 1:
        return str(period_start.year)
    return f"FY{period_start.year}/{str(period_start.year + 1)[-2:]}"


def _horizon(as_of: date, fy_start_month: int, granularity: str) -> list[date]:
    # 12 months on purpose, though the ETL stores 13 (Transform._HORIZON). The extra month
    # is there to be compared against next month, not to be displayed - do not match them up.
    start = periods.fiscal_year_start(as_of, fy_start_month)
    end = (as_of + pd.DateOffset(months=12)).date()
    return periods.period_range(start, end, granularity, fy_start_month)


def _months_between(start: date, end: date) -> list[date]:
    out, cur = [], periods.month_start(start)
    while cur <= end:
        out.append(cur)
        cur = (cur + pd.DateOffset(months=1)).date()
    return out


def _daily_matrix(af: pd.DataFrame, as_of: date, months: list[date], by: str) -> pd.DataFrame:
    """Per (group, stay_date) rooms and revenue, each month read at its own snapshot."""
    if af is None or af.empty:
        return pd.DataFrame(columns=VALUES)
    parts = []
    for month in months:
        start, end = periods.month_bounds(month)
        snapshot = metrics.production_as_of(start, end, as_of)
        part = af[(af["as_of"] == pd.Timestamp(snapshot))
                  & af["stay_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
        if not part.empty:
            parts.append(part.groupby([by, "stay_date"])[VALUES].sum())
    if not parts:
        return pd.DataFrame(columns=VALUES)
    return pd.concat(parts).groupby(level=[0, 1]).sum()


def _bucket_sums(matrix: pd.DataFrame, groups: list, ranges: list[tuple]) -> pd.DataFrame:
    """Sum the daily matrix into one column per (start, end) range."""
    out = pd.DataFrame(0.0, index=groups, columns=range(len(ranges)))
    rooms = out.copy()
    if matrix.empty:
        return pd.concat({"rooms": rooms, "revenue": out}, axis=1)

    for i, (start, end) in enumerate(ranges):
        lo, hi = pd.Timestamp(min(start, end)), pd.Timestamp(max(start, end))
        dates = matrix.index.get_level_values(1)
        part = matrix[(dates >= lo) & (dates <= hi)]
        if part.empty:
            continue
        agg = part.groupby(level=0).sum()
        rooms[i] = agg["room_sold"].reindex(groups).fillna(0).values
        out[i] = agg["revenue_net"].reindex(groups).fillna(0).values
    return pd.concat({"rooms": rooms, "revenue": out}, axis=1)


def _groups(af: pd.DataFrame, by: str, index, measure: str, top_n) -> tuple[list, list]:
    if index is not None:
        return list(index), []
    if af is None or af.empty:
        return [], []
    key = "room_sold" if measure == "rooms" else "revenue_net"
    ranked = af.groupby(by)[key].sum().sort_values(ascending=False)
    names = list(ranked.index)
    if top_n is None or len(names) <= top_n:
        return names, []
    return names[:top_n], names[top_n:]


def build(af: pd.DataFrame, as_of: date, fy_start_month: int, granularity: str,
          by: str, measure: str, index=None, top_n=None, compare: bool = False) -> pd.DataFrame:
    buckets = _horizon(as_of, fy_start_month, granularity)
    ranges = [(b, periods.period_end(b, granularity)) for b in buckets]
    labels = [label(b, granularity, fy_start_month) for b in buckets]
    partial = [lb for (s, e), lb in zip(ranges, labels)
               if metrics.is_partial_period(s, e, as_of)]

    shown, collapsed = _groups(af, by, index, measure, top_n)
    all_groups = shown + collapsed
    if not all_groups:
        out = pd.DataFrame(0.0, index=["TOTAL"], columns=labels)
        out.attrs["partial"] = partial
        return out

    months = _months_between(ranges[0][0], ranges[-1][1])
    ty = _bucket_sums(_daily_matrix(af, as_of, months, by), all_groups, ranges)

    rev = ty["revenue"].set_axis(labels, axis=1)
    rms = ty["rooms"].set_axis(labels, axis=1)

    if compare:
        ly_as_of = periods.same_time_last_year(as_of)
        ly_ranges = [(periods.same_time_last_year(s), periods.same_time_last_year(e))
                     for s, e in ranges]
        ly_months = _months_between(min(r[0] for r in ly_ranges),
                                    max(r[1] for r in ly_ranges))
        ly = _bucket_sums(_daily_matrix(af, ly_as_of, ly_months, by), all_groups, ly_ranges)
        ly_rev = ly["revenue"].set_axis(labels, axis=1)
        ly_rms = ly["rooms"].set_axis(labels, axis=1)
    else:
        ly_rev = ly_rms = None

    rev, rms = _collapse(rev, shown, collapsed), _collapse(rms, shown, collapsed)
    if compare:
        ly_rev, ly_rms = _collapse(ly_rev, shown, collapsed), _collapse(ly_rms, shown, collapsed)
        out = _compare_frame(rev, rms, ly_rev, ly_rms, measure)
    else:
        out = _simple_frame(rev, rms, measure)
    out.attrs["partial"] = partial
    return out


def _collapse(frame: pd.DataFrame, shown: list, collapsed: list) -> pd.DataFrame:
    if not collapsed:
        return frame
    others = frame.loc[collapsed].sum()
    out = frame.loc[shown].copy()
    out.loc["Others"] = others
    return out


def _pick(rev: pd.DataFrame, rms: pd.DataFrame, measure: str) -> pd.DataFrame:
    if measure == "revenue":
        return rev
    if measure == "rooms":
        return rms
    return (rev / rms.where(rms != 0)).fillna(0)


def _ratio_series(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den != 0)).fillna(0)


def _simple_frame(rev, rms, measure) -> pd.DataFrame:
    out = _pick(rev, rms, measure).copy()
    out.loc["TOTAL"] = _ratio_series(rev.sum(), rms.sum()) if measure == "arr" else out.sum()
    return out


def _compare_frame(rev, rms, ly_rev, ly_rms, measure) -> pd.DataFrame:
    value, last = _pick(rev, rms, measure), _pick(ly_rev, ly_rms, measure)
    groups = list(value.index)
    idx = pd.MultiIndex.from_tuples(
        [(g, r) for g in groups for r in COMPARE_ROWS]
        + [("TOTAL", r) for r in COMPARE_ROWS]
    )
    out = pd.DataFrame(0.0, index=idx, columns=value.columns)
    share_of = rms if measure == "rooms" else rev
    denom = share_of.sum()

    for g in groups:
        out.loc[(g, "Value")] = value.loc[g]
        out.loc[(g, "ST-LY")] = last.loc[g]
        out.loc[(g, "Variance")] = value.loc[g] - last.loc[g]
        out.loc[(g, "Mix (%)")] = _ratio_series(share_of.loc[g], denom)

    if measure == "arr":
        tv, tl = _ratio_series(rev.sum(), rms.sum()), _ratio_series(ly_rev.sum(), ly_rms.sum())
    else:
        tv, tl = value.sum(), last.sum()
    out.loc[("TOTAL", "Value")] = tv
    out.loc[("TOTAL", "ST-LY")] = tl
    out.loc[("TOTAL", "Variance")] = tv - tl
    out.loc[("TOTAL", "Mix (%)")] = 1.0
    return out


def render(bundle, sel, by: str, title: str) -> None:
    if by == "rate_plan":
        tables.section(title, ("Rate plan codes appear exactly as they are held in "
                               "the property management system. There is no list of "
                               "display names for rate plans.",))
    else:
        tables.section(title)
        tables.warn_unmapped("market segments", bundle.unmapped_segments)

    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    granularity = c1.selectbox("Period", list(GRANULARITIES), index=1,
                               format_func=lambda g: GRANULARITIES[g], key=f"prod_{by}_gran")
    measure = c2.selectbox("Measure", list(MEASURES),
                           format_func=lambda m: MEASURES[m], key=f"prod_{by}_measure")
    compare = c3.toggle("Compare to ST-LY", key=f"prod_{by}_compare")
    top_n = None
    if by == "rate_plan":
        top_n = int(c4.number_input("Top N", min_value=1, max_value=200, value=20, step=5,
                                    key=f"prod_{by}_topn"))

    index = bundle.segments if by == "ms_dor" else None
    grid = build(bundle.actual_forecast, sel.as_of, bundle.fy_start_month, granularity,
                 by, measure, index=index, top_n=top_n, compare=compare)

    partial = grid.attrs.get("partial", [])
    display = grid.rename(columns={c: f"{c} *" for c in partial})
    kind = {"revenue": "money", "rooms": "int", "arr": "money"}[measure]
    if partial:
        st.caption(PARTIAL_NOTE)
    tables.show_html(display, formats={c: kind for c in display.columns})
