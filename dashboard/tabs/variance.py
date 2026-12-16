"""Variance tab: day-by-day grid for the selected month, then the same view by segment."""

from datetime import date, timedelta
from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.core import metrics, periods
from dashboard.ui import filters, tables

REV, RMS, OCC, ARR = "Room Revenue", "Rooms Sold", "Occupancy", "ARR"
AVAILABLE, DFS, ROOS, BUDGET = "Rooms Available", "DFS", "ROOS", "Budget"
FOUR = ["Today", "Pickup", "ST-LY", "YoY ∆"]

DAILY_COLUMNS = (
    [(g, c) for g in (REV, RMS, OCC, ARR) for c in FOUR]
    + [(g, c) for g in (AVAILABLE, DFS, ROOS) for c in ("Today", "ST-LY")]
)

SEGMENT_COLUMNS = (
    [(g, c) for g in (REV, RMS, ARR) for c in FOUR]
    + [(BUDGET, c) for c in (REV, "Room Sold", ARR)]
)

NOTES_DAILY = ("Rooms Sold excludes complimentary rooms and house-use rooms.",)

# The daily grid is split so the part read every day is not 23 columns wide.
MAIN_GROUPS = (REV, RMS, OCC, ARR)
CAPACITY_GROUPS = (AVAILABLE, DFS, ROOS)
NOTES_SEGMENT = ("Rooms Sold excludes complimentary rooms and house-use rooms.",)


def build_daily(af: pd.DataFrame, av: pd.DataFrame, as_of: date, month: date,
                segments: Optional[list] = None) -> pd.DataFrame:
    """One row per day of `month`, plus a Total row with ratios recomputed from the
    totals. Comp and house-use are left out: they are not sellable business."""
    start, end = periods.month_bounds(month)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    ly_start, ly_end = periods.same_time_last_year(start), periods.same_time_last_year(end)
    ly_as_of = periods.same_time_last_year(as_of)

    today = metrics.daily(af, as_of, start, end, segments=segments)
    prev = metrics.daily(af, as_of - timedelta(days=1), start, end, segments=segments)
    ly = metrics.daily(af, ly_as_of, min(ly_start, ly_end), max(ly_start, ly_end),
                       segments=segments)

    av_now = metrics.avail_daily(av, start, end)
    av_ly = metrics.avail_daily(av, min(ly_start, ly_end), max(ly_start, ly_end))

    ly_rev = metrics.align_from_last_year(ly["revenue"], days)
    ly_rooms = metrics.align_from_last_year(ly["rooms"], days)
    ly_avail = metrics.align_from_last_year(av_ly["rooms_available"], days)
    ly_dfs = metrics.align_from_last_year(av_ly["dfs"], days)
    ly_roos = metrics.align_from_last_year(av_ly["roos"], days)

    out = pd.DataFrame(index=days, columns=pd.MultiIndex.from_tuples(DAILY_COLUMNS), dtype=float)

    out[(REV, "Today")] = today["revenue"]
    out[(REV, "Pickup")] = today["revenue"] - prev["revenue"]
    out[(REV, "ST-LY")] = ly_rev
    out[(REV, "YoY ∆")] = out[(REV, "Today")] - out[(REV, "ST-LY")]

    out[(RMS, "Today")] = today["rooms"]
    out[(RMS, "Pickup")] = today["rooms"] - prev["rooms"]
    out[(RMS, "ST-LY")] = ly_rooms
    out[(RMS, "YoY ∆")] = out[(RMS, "Today")] - out[(RMS, "ST-LY")]

    out[(AVAILABLE, "Today")] = av_now["rooms_available"]
    out[(AVAILABLE, "ST-LY")] = ly_avail
    out[(DFS, "Today")] = av_now["dfs"]
    out[(DFS, "ST-LY")] = ly_dfs
    out[(ROOS, "Today")] = av_now["roos"]
    out[(ROOS, "ST-LY")] = ly_roos

    out[(OCC, "Today")] = _ratio(out[(RMS, "Today")], out[(AVAILABLE, "Today")])
    out[(OCC, "Pickup")] = _ratio(out[(RMS, "Pickup")], out[(AVAILABLE, "Today")])
    out[(OCC, "ST-LY")] = _ratio(out[(RMS, "ST-LY")], out[(AVAILABLE, "ST-LY")])
    out[(OCC, "YoY ∆")] = out[(OCC, "Today")] - out[(OCC, "ST-LY")]

    _fill_arr(out, today["revenue"], today["rooms"], prev["revenue"], prev["rooms"],
              ly_rev, ly_rooms)

    return _with_total(out, [REV, RMS, AVAILABLE, DFS, ROOS])


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den != 0)).fillna(0)


def _fill_arr(out, rev, rooms, prev_rev, prev_rooms, ly_rev, ly_rooms) -> None:
    out[(ARR, "Today")] = _ratio(rev, rooms)
    out[(ARR, "ST-LY")] = _ratio(ly_rev, ly_rooms)
    yesterday = _ratio(prev_rev, prev_rooms)
    out[(ARR, "Pickup")] = out[(ARR, "Today")] - yesterday
    out[(ARR, "YoY ∆")] = out[(ARR, "Today")] - out[(ARR, "ST-LY")]


def _arr_movement(rev_today, rev_pickup, rooms_today, rooms_pickup) -> float:
    """Today's ARR less yesterday's, yesterday being today net of the pickup."""
    return metrics.arr(rev_today, rooms_today) - metrics.arr(rev_today - rev_pickup,
                                                             rooms_today - rooms_pickup)


def _with_total(out: pd.DataFrame, additive: list) -> pd.DataFrame:
    """Sum the additive groups, then rebuild occupancy and ARR from those sums."""
    total = {}
    for group in additive:
        for col in out[group].columns:
            total[(group, col)] = out[(group, col)].sum()

    for col in FOUR:
        rooms = total.get((RMS, col), 0)
        rev = total.get((REV, col), 0)
        avail_col = "ST-LY" if col == "ST-LY" else "Today"
        avail = total.get((AVAILABLE, avail_col), 0)
        total[(OCC, col)] = metrics.occupancy(rooms, avail) if col != "YoY ∆" else None
        total[(ARR, col)] = metrics.arr(rev, rooms) if col != "YoY ∆" else None

    # ARR pickup is the change in ARR, not the ARR of the pickup (workbook Q37).
    total[(ARR, "Pickup")] = _arr_movement(
        total.get((REV, "Today"), 0), total.get((REV, "Pickup"), 0),
        total.get((RMS, "Today"), 0), total.get((RMS, "Pickup"), 0))
    total[(OCC, "YoY ∆")] = (total[(OCC, "Today")] or 0) - (total[(OCC, "ST-LY")] or 0)
    total[(ARR, "YoY ∆")] = (total[(ARR, "Today")] or 0) - (total[(ARR, "ST-LY")] or 0)

    row = pd.DataFrame([total], index=["Total"]).reindex(columns=out.columns)
    return pd.concat([out, row])


def build_segments(af: pd.DataFrame, bud: pd.DataFrame, as_of: date, day: date,
                   segments: list) -> pd.DataFrame:
    """The by-segment block for a single stay date within the selected month."""
    idx = list(segments)
    out = pd.DataFrame(index=idx, columns=pd.MultiIndex.from_tuples(SEGMENT_COLUMNS), dtype=float)

    now = metrics.by_group(af, as_of, day, day, by="ms_dor", index=idx)
    prev = metrics.by_group(af, as_of - timedelta(days=1), day, day, by="ms_dor", index=idx)
    ly_day = periods.same_time_last_year(day)
    ly = metrics.by_group(af, periods.same_time_last_year(as_of), ly_day, ly_day,
                          by="ms_dor", index=idx)

    out[(REV, "Today")] = now["revenue"]
    out[(REV, "Pickup")] = now["revenue"] - prev["revenue"]
    out[(REV, "ST-LY")] = ly["revenue"]
    out[(REV, "YoY ∆")] = out[(REV, "Today")] - out[(REV, "ST-LY")]

    out[(RMS, "Today")] = now["rooms"]
    out[(RMS, "Pickup")] = now["rooms"] - prev["rooms"]
    out[(RMS, "ST-LY")] = ly["rooms"]
    out[(RMS, "YoY ∆")] = out[(RMS, "Today")] - out[(RMS, "ST-LY")]

    out[(ARR, "Today")] = _ratio(now["revenue"], now["rooms"])
    out[(ARR, "ST-LY")] = _ratio(ly["revenue"], ly["rooms"])
    out[(ARR, "Pickup")] = out[(ARR, "Today")] - _ratio(prev["revenue"], prev["rooms"])
    out[(ARR, "YoY ∆")] = out[(ARR, "Today")] - out[(ARR, "ST-LY")]

    days = periods.days_in_month(day)
    for seg in idx:
        rev = metrics.budget_month(bud, day, "monthly_budget_accom", segment=seg) / days
        rooms = metrics.budget_month(bud, day, "monthly_budget_rns", segment=seg) / days
        out.loc[seg, (BUDGET, REV)] = rev
        out.loc[seg, (BUDGET, "Room Sold")] = rooms
        out.loc[seg, (BUDGET, "ARR")] = metrics.arr(rev, rooms)

    total = {}
    for group, col in SEGMENT_COLUMNS:
        if group == ARR or (group == BUDGET and col == "ARR"):
            continue
        total[(group, col)] = out[(group, col)].sum()
    for col in FOUR:
        total[(ARR, col)] = metrics.arr(total[(REV, col)], total[(RMS, col)])
    total[(ARR, "Pickup")] = _arr_movement(total[(REV, "Today")], total[(REV, "Pickup")],
                                           total[(RMS, "Today")], total[(RMS, "Pickup")])
    total[(ARR, "YoY ∆")] = total[(ARR, "Today")] - total[(ARR, "ST-LY")]
    total[(BUDGET, ARR)] = metrics.arr(total[(BUDGET, REV)],
                                       total[(BUDGET, "Room Sold")])

    row = pd.DataFrame([total], index=["Total"]).reindex(columns=out.columns)
    return pd.concat([out, row])


def split_daily(grid: pd.DataFrame, groups) -> pd.DataFrame:
    """One block of the daily grid, keeping every row including the Total."""
    return grid[[c for c in grid.columns if c[0] in groups]]


def _formats() -> dict:
    fmt = {}
    for col in FOUR:
        fmt[(REV, col)] = "money"
        fmt[(RMS, col)] = "int"
        fmt[(OCC, col)] = "pct"
        fmt[(ARR, col)] = "money"
    for group in (AVAILABLE, DFS, ROOS):
        for col in ("Today", "ST-LY"):
            fmt[(group, col)] = "int"
    return fmt


def _segment_formats() -> dict:
    fmt = {}
    for col in FOUR:
        fmt[(REV, col)] = "money"
        fmt[(RMS, col)] = "int"
        fmt[(ARR, col)] = "money"
    fmt[(BUDGET, REV)] = "money"
    fmt[(BUDGET, "Room Sold")] = "int"
    fmt[(BUDGET, "ARR")] = "money"
    return fmt


def render(bundle, sel) -> None:
    month = filters.month_picker("var_month")
    month_label = month.strftime("%B %Y")
    tables.warn_unmapped("market segments", bundle.unmapped_segments)
    variance_cols = [(g, "YoY ∆") for g in (REV, RMS, OCC, ARR)] + \
                    [(g, "Pickup") for g in (REV, RMS, OCC, ARR)]

    grid = build_daily(bundle.actual_forecast, bundle.availability, sel.as_of, month,
                       bundle.segments)

    tables.section(f"Daily Variance — {month_label}")
    tables.show_html(split_daily(grid, MAIN_GROUPS), formats=_formats(),
                     variance=variance_cols)
    tables.footnote(*NOTES_DAILY)

    st.divider()

    start, end = periods.month_bounds(month)
    days = [start + pd.Timedelta(days=i).to_pytimedelta() for i in range((end - start).days + 1)]
    default = sel.as_of if start <= sel.as_of <= end else start

    tables.section(f"Breakdown By Date — {month_label}")
    day = st.selectbox(
        "Date", days, index=days.index(default),
        format_func=lambda d: d.strftime("%d %b %Y"), key="var_seg_day",
    )
    block = build_segments(bundle.actual_forecast, bundle.monthly_budget,
                           sel.as_of, day, bundle.segments)
    tables.show_html(block, formats=_segment_formats(),
                     variance=[(g, c) for g in (REV, RMS, ARR)
                               for c in ("YoY ∆", "Pickup")])
    tables.footnote(*NOTES_SEGMENT)
