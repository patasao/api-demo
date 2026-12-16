"""Month-end forecasting from per-segment rooms-sold and ARR entries.

Works on the as-of month, matching the workbook where Forecaster!C5 is ReportConfig!A7.
The forecast is one column with four comparison groups beside it: MTD, Future OTB, and the
two combined, each against budget and same-time-last-year.
"""

from datetime import date, timedelta
from typing import Optional

from dateutil.relativedelta import relativedelta

import pandas as pd

from dashboard.core import metrics, periods

FORECAST, MTD, OTB, TOTAL = "Forecast", "MTD", "Future OTB", "Total MTD + Future OTB"
ROOMS, ARR, REV = "Rooms Sold", "ARR", "Room Revenue"
MEASURES = (ROOMS, ARR, REV)

FORECAST_COLS = ["Forecast", "F/C Mix", "∆Budget", "Bud Mix", "LY Total", "∆LY Total", "LY Mix"]
COMPARE_COLS = ["Current", "Mix", "Budget", "∆Budget", "ST-LY", "∆ST-LY", "ST-LY Mix"]

BUDGET_FIELD = {ROOMS: "monthly_budget_rns", REV: "monthly_budget_accom"}


def _columns() -> pd.MultiIndex:
    pairs = [(FORECAST, c) for c in FORECAST_COLS]
    for group in (MTD, OTB, TOTAL):
        pairs += [(group, c) for c in COMPARE_COLS]
    return pd.MultiIndex.from_tuples(pairs)


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def _pair(af, as_of, lo, hi, segment, segments=None):
    """`segments` keeps the reporting segments only, dropping COMP and HOUSEUSE."""
    t = metrics.totals(af, as_of, lo, hi, segment=segment, segments=segments)
    return float(t.rooms), float(t.revenue)


def elapsed_days(as_of: date, start: date, end: date) -> int:
    """Days of the month already behind the as-of: none ahead of it, all behind it."""
    if as_of < start:
        return 0
    if as_of >= end:
        return (end - start).days + 1
    return as_of.day


def build_segments(af: pd.DataFrame, bud: pd.DataFrame, as_of: date, segments: list,
                   entries: Optional[dict] = None,
                   month: Optional[date] = None) -> pd.DataFrame:
    """Segment x measure grid: the forecast beside MTD, future OTB and their total."""
    entries = entries or {}
    month = periods.month_start(month or as_of)
    start, end = periods.month_bounds(month)
    days = periods.days_in_month(month)
    elapsed = elapsed_days(as_of, start, end)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    stly_as_of = periods.same_time_last_year(as_of)

    index = pd.MultiIndex.from_tuples(
        [(s, m) for s in list(segments) + ["TOTAL"] for m in MEASURES])
    out = pd.DataFrame(0.0, index=index, columns=_columns())

    # One grouped pass per snapshot rather than a slice per segment - the per-segment form
    # costs ~50 scans of the booking table and made the tab visibly slow.
    mtd_hi = min(end, as_of)
    otb_lo = max(start, as_of + timedelta(days=1))
    stly_mtd_hi = periods.same_time_last_year(mtd_hi)
    idx = list(segments)
    g_mtd = (metrics.by_group(af, as_of, start, mtd_hi, by="ms_dor", index=idx)
             if mtd_hi >= start else None)
    g_otb = (metrics.by_group(af, as_of, otb_lo, end, by="ms_dor", index=idx)
             if otb_lo <= end else None)
    g_s_mtd = (metrics.by_group(af, stly_as_of, ly_start, stly_mtd_hi, by="ms_dor", index=idx)
               if mtd_hi >= start else None)
    g_s_otb = (metrics.by_group(af, stly_as_of, max(ly_start, stly_mtd_hi + timedelta(days=1)),
                                ly_end, by="ms_dor", index=idx)
               if otb_lo <= end else None)
    g_ly = metrics.by_group(af, ly_end, ly_start, ly_end, by="ms_dor", index=idx)

    def cell(frame, seg):
        if frame is None:
            return 0.0, 0.0
        return float(frame.loc[seg, "rooms"]), float(frame.loc[seg, "revenue"])

    acc = {}
    for seg in segments:
        entry = entries.get(seg, {})
        f_rooms = float(entry.get("rooms") or 0.0)
        f_arr = float(entry.get("arr") or 0.0)
        f_rev = f_rooms * f_arr

        mtd_r, mtd_rev = cell(g_mtd, seg)
        otb_r, otb_rev = cell(g_otb, seg)
        s_mtd_r, s_mtd_rev = cell(g_s_mtd, seg)
        s_otb_r, s_otb_rev = cell(g_s_otb, seg)
        ly_r, ly_rev = cell(g_ly, seg)

        bud_r = metrics.budget_month(bud, month, BUDGET_FIELD[ROOMS], segment=seg)
        bud_rev = metrics.budget_month(bud, month, BUDGET_FIELD[REV], segment=seg)

        acc[seg] = {
            "f": (f_rooms, f_rev), "ly": (ly_r, ly_rev),
            "bud": (bud_r, bud_rev),
            MTD: {"cur": (mtd_r, mtd_rev), "stly": (s_mtd_r, s_mtd_rev),
                  "bud": (bud_r * elapsed / days, bud_rev * elapsed / days)},
            OTB: {"cur": (otb_r, otb_rev), "stly": (s_otb_r, s_otb_rev),
                  "bud": (bud_r * (days - elapsed) / days,
                          bud_rev * (days - elapsed) / days)},
        }
        acc[seg][TOTAL] = {
            "cur": (mtd_r + otb_r, mtd_rev + otb_rev),
            "stly": (s_mtd_r + s_otb_r, s_mtd_rev + s_otb_rev),
            "bud": (bud_r, bud_rev),
        }

    totals = _totals(acc, segments)
    for seg in list(segments) + ["TOTAL"]:
        data = totals if seg == "TOTAL" else acc[seg]
        _fill_segment(out, seg, data, totals)
    return out


def _totals(acc: dict, segments: list) -> dict:
    def add(*paths):
        r = sum(_dig(acc[s], paths)[0] for s in segments)
        v = sum(_dig(acc[s], paths)[1] for s in segments)
        return r, v

    out = {"f": add("f"), "ly": add("ly"), "bud": add("bud")}
    for group in (MTD, OTB, TOTAL):
        out[group] = {key: add(group, key) for key in ("cur", "stly", "bud")}
    return out


def _dig(node: dict, path):
    for key in path:
        node = node[key]
    return node


def _fill_segment(out: pd.DataFrame, seg: str, data: dict, totals: dict) -> None:
    f_rooms, f_rev = data["f"]
    ly_rooms, ly_rev = data["ly"]
    bud_rooms, bud_rev = data["bud"]

    _set(out, seg, (FORECAST, "Forecast"), f_rooms, f_rev)
    _set(out, seg, (FORECAST, "∆Budget"), f_rooms - bud_rooms, f_rev - bud_rev)
    _set(out, seg, (FORECAST, "LY Total"), ly_rooms, ly_rev)
    _set(out, seg, (FORECAST, "∆LY Total"), f_rooms - ly_rooms, f_rev - ly_rev)
    # An ARR variance is two rates subtracted, not the rate of a difference.
    out.loc[(seg, ARR), (FORECAST, "∆Budget")] = (
        _ratio(f_rev, f_rooms) - _ratio(bud_rev, bud_rooms))
    out.loc[(seg, ARR), (FORECAST, "∆LY Total")] = (
        _ratio(f_rev, f_rooms) - _ratio(ly_rev, ly_rooms))
    _mix(out, seg, (FORECAST, "F/C Mix"), (f_rooms, f_rev), totals["f"])
    _mix(out, seg, (FORECAST, "Bud Mix"), (bud_rooms, bud_rev), totals["bud"])
    _mix(out, seg, (FORECAST, "LY Mix"), (ly_rooms, ly_rev), totals["ly"])

    for group in (MTD, OTB, TOTAL):
        cur, stly, bud = data[group]["cur"], data[group]["stly"], data[group]["bud"]
        _set(out, seg, (group, "Current"), *cur)
        _set(out, seg, (group, "Budget"), *bud)
        _set(out, seg, (group, "∆Budget"), cur[0] - bud[0], cur[1] - bud[1])
        _set(out, seg, (group, "ST-LY"), *stly)
        _set(out, seg, (group, "∆ST-LY"), cur[0] - stly[0], cur[1] - stly[1])
        _mix(out, seg, (group, "Mix"), cur, totals[group]["cur"])
        _mix(out, seg, (group, "ST-LY Mix"), stly, totals[group]["stly"])
        # An ARR variance is two rates subtracted, not the rate of a difference.
        out.loc[(seg, ARR), (group, "∆Budget")] = (
            _ratio(cur[1], cur[0]) - _ratio(bud[1], bud[0]))
        out.loc[(seg, ARR), (group, "∆ST-LY")] = (
            _ratio(cur[1], cur[0]) - _ratio(stly[1], stly[0]))


def _set(out, seg, col, rooms, revenue) -> None:
    out.loc[(seg, ROOMS), col] = rooms
    out.loc[(seg, REV), col] = revenue
    out.loc[(seg, ARR), col] = _ratio(revenue, rooms)


def _mix(out, seg, col, part, whole) -> None:
    out.loc[(seg, ROOMS), col] = _ratio(part[0], whole[0])
    out.loc[(seg, REV), col] = _ratio(part[1], whole[1])
    out.loc[(seg, ARR), col] = float("nan")


OVERVIEW_ORDER = [
    "Current Total Rooms Sold", "Total Rooms Available to Sell",
    "Forecasted Rooms to Sell", "Occ Forecasted for Remaining Days",
    "Current Occupancy", "Forecasted Month-End Occupancy",
    "Rooms Sold Forecast to Current Variance",
    "Last Year Total Occupancy", "Rooms Sold Forecast to LY Variance",
    "Budgeted Occupancy", "Rooms Sold Forecast to Budget Variance",

    "Forecasted ARR", "Current ARR", "ARR Forecast to Current Variance",
    "Last Year Total ARR", "ARR Forecast to LY Variance",
    "Budgeted ARR", "ARR Forecast to Budget Variance",
    "ARR Required at Forecasted Occ", "Forecast to ARR Req Variance",

    "Forecasted RevPAR", "Current RevPAR", "RevPAR Forecast to Current Variance",
    "Last Year Total RevPAR", "RevPAR Forecast to LY Variance",
    "Budgeted RevPAR", "RevPAR Forecast to Budget Variance",

    "Forecasted Room Revenue", "Current Room Revenue", "Room Revenue Forecast to Current Variance",
    "Last Year Total Room Revenue", "Room Revenue Forecast to LY Variance",
    "Budgeted Room Revenue", "Room Revenue Forecast to Budget Variance",
]

PERCENT_ROWS = {r for r in OVERVIEW_ORDER
                if "Occ" in r or r.startswith("Rooms Sold Forecast to")}
COUNT_ROWS = {"Current Total Rooms Sold", "Total Rooms Available to Sell",
              "Forecasted Rooms to Sell"}


def all_segments(entries: Optional[dict]) -> tuple:
    """The whole-hotel forecast: rooms add up, and the rate is weighted by them so that
    rate x rooms still equals the sum of each segment's own forecast."""
    entries = entries or {}
    rooms = sum(float(e.get("rooms") or 0.0) for e in entries.values())
    revenue = sum(float(e.get("rooms") or 0.0) * float(e.get("arr") or 0.0)
                  for e in entries.values())
    return rooms, revenue, (revenue / rooms if rooms else 0.0)


def period_bounds(as_of: date, months: int, start: Optional[date] = None) -> tuple:
    """From the first of the given month to the last day of the nth month after it."""
    start = periods.month_start(start or as_of)
    last = start + relativedelta(months=months - 1)
    return start, periods.month_end(last)


def build_overview(af: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame, as_of: date,
                   segments: list, entries: Optional[dict] = None,
                   cfg=None, month: Optional[date] = None) -> pd.DataFrame:
    """The Forecast Overview panel: occupancy, ARR, RevPAR and revenue, four ways."""
    month = periods.month_start(month or as_of)
    start, end = periods.month_bounds(month)
    block = build_segments(af, bud, as_of, segments, entries, month=month)
    return _overview(af, av, bud, as_of, start, end, segments,
                     block.loc[("TOTAL", ROOMS), (FORECAST, "Forecast")],
                     block.loc[("TOTAL", REV), (FORECAST, "Forecast")])


def build_overview_period(af: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame, as_of: date,
                          segments: list, entries_by_month: Optional[dict] = None,
                          months: int = 3,
                          start_month: Optional[date] = None) -> pd.DataFrame:
    """The same rows over several months.

    An entry is a whole-month figure, so a forecast month contributes its entry and
    nothing else. Every other month contributes what is on its books. Typically that
    reads as the closed months' actuals plus this month's forecast.
    """
    start, end = period_bounds(as_of, months, start_month)
    entries_by_month = entries_by_month or {}
    only = list(segments)

    f_rooms = f_rev = 0.0
    for i in range(months):
        m = periods.month_start(start + relativedelta(months=i))
        lo, hi = periods.month_bounds(m)
        entered_rooms, entered_rev, _ = all_segments(entries_by_month.get(m))
        if entered_rooms or entered_rev:
            # The entry already covers the whole month, part-done months included.
            f_rooms += entered_rooms
            f_rev += entered_rev
            continue
        actual_rooms, actual_rev = book_over(af, as_of, lo, hi, only)
        f_rooms += actual_rooms
        f_rev += actual_rev

    return _overview(af, av, bud, as_of, start, end, segments, f_rooms, f_rev)


def _overview(af: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame, as_of: date,
              start: date, end: date, segments: list,
              f_rooms: float, f_rev: float) -> pd.DataFrame:
    days = (end - start).days + 1
    elapsed = elapsed_days(as_of, start, end)
    ly_start = periods.last_year_month(start)
    ly_end = periods.month_end(periods.last_year_month(end))

    only = list(segments)
    cur_rooms, cur_rev = book_over(af, as_of, start, end, only)
    future_rooms, _ = (book_over(af, as_of, max(start, as_of + timedelta(days=1)), end,
                                 only)
                       if as_of < end else (0.0, 0.0))
    # Occ % = room_sold / (total_stock - dfs), as the schema note records.
    stock = metrics.rooms_available(av, start, end)
    ly_stock = metrics.rooms_available(av, ly_start, ly_end)
    ly_rooms, ly_rev = book_over(af, ly_end, ly_start, ly_end, only)

    months = [periods.month_start(start) + relativedelta(months=i)
              for i in range(_month_span(start, end))]
    bud_rooms = sum(metrics.budget_month(bud, m, "monthly_budget_rns", segment=s)
                    for m in months for s in segments)
    bud_rev = sum(metrics.budget_month(bud, m, "monthly_budget_accom", segment=s)
                  for m in months for s in segments)

    if _month_span(start, end) > 1:
        # Over several months, prorating by day of month is meaningless. Count the
        # stock from this month to the end of the span, less what is already booked.
        span_lo = max(start, periods.month_start(as_of))
        to_sell = (metrics.rooms_available(av, span_lo, end)
                   - book_over(af, as_of, span_lo, end, only)[0]) if span_lo <= end else 0.0
    else:
        to_sell = stock * (days - elapsed) / days - future_rooms
    # Nothing forecast yet means no rooms left to sell on the forecast, not a negative.
    left = max(0.0, f_rooms - cur_rooms) if f_rooms else 0.0

    f_occ, cur_occ = _ratio(f_rooms, stock), _ratio(cur_rooms, stock)
    ly_occ, bud_occ = _ratio(ly_rooms, ly_stock), _ratio(bud_rooms, stock)
    f_arr, cur_arr = _ratio(f_rev, f_rooms), _ratio(cur_rev, cur_rooms)
    ly_arr, bud_arr = _ratio(ly_rev, ly_rooms), _ratio(bud_rev, bud_rooms)
    f_revpar, cur_revpar = f_occ * f_arr, cur_occ * cur_arr
    ly_revpar, bud_revpar = ly_occ * ly_arr, bud_occ * bud_arr

    revenue_gap = f_rev - bud_rev
    required = 0.0 if revenue_gap > 0 or not left else abs(revenue_gap) / left

    values = {
        "Current Total Rooms Sold": cur_rooms,
        "Total Rooms Available to Sell": to_sell,
        "Forecasted Rooms to Sell": left,
        "Occ Forecasted for Remaining Days": _ratio(left, to_sell),
        "Current Occupancy": cur_occ,
        "Forecasted Month-End Occupancy": f_occ,
        "Rooms Sold Forecast to Current Variance": f_occ - cur_occ,
        "Last Year Total Occupancy": ly_occ,
        "Rooms Sold Forecast to LY Variance": f_occ - ly_occ,
        "Budgeted Occupancy": bud_occ,
        "Rooms Sold Forecast to Budget Variance": f_occ - bud_occ,

        "Forecasted ARR": f_arr,
        "Current ARR": cur_arr,
        "ARR Forecast to Current Variance": f_arr - cur_arr,
        "Last Year Total ARR": ly_arr,
        "ARR Forecast to LY Variance": f_arr - ly_arr,
        "Budgeted ARR": bud_arr,
        "ARR Forecast to Budget Variance": f_arr - bud_arr,
        "ARR Required at Forecasted Occ": required,
        "Forecast to ARR Req Variance": f_arr - required,

        "Forecasted RevPAR": f_revpar,
        "Current RevPAR": cur_revpar,
        "RevPAR Forecast to Current Variance": f_revpar - cur_revpar,
        "Last Year Total RevPAR": ly_revpar,
        "RevPAR Forecast to LY Variance": f_revpar - ly_revpar,
        "Budgeted RevPAR": bud_revpar,
        "RevPAR Forecast to Budget Variance": f_revpar - bud_revpar,

        "Forecasted Room Revenue": f_rev,
        "Current Room Revenue": cur_rev,
        "Room Revenue Forecast to Current Variance": f_rev - cur_rev,
        "Last Year Total Room Revenue": ly_rev,
        "Room Revenue Forecast to LY Variance": f_rev - ly_rev,
        "Budgeted Room Revenue": bud_rev,
        "Room Revenue Forecast to Budget Variance": f_rev - bud_rev,
    }
    return pd.DataFrame({"Value": [values[k] for k in OVERVIEW_ORDER]}, index=OVERVIEW_ORDER)


def months_in(start: date, end: date) -> list:
    """Every month start from one date to another, both ends included."""
    first = periods.month_start(start)
    return [periods.month_start(first + relativedelta(months=i))
            for i in range(_month_span(start, end))]


def book_over(af: pd.DataFrame, as_of: date, start: date, end: date,
              segments: list) -> tuple:
    """Rooms and revenue across a span, each month read where it is stored.

    A closed month lives only at its own month end, so reading a whole fiscal year at
    one snapshot loses every month before this one.
    """
    rooms = revenue = 0.0
    for month in months_in(start, end):
        lo, hi = periods.month_bounds(month)
        lo, hi = max(lo, start), min(hi, end)
        got = metrics.totals(af, metrics.production_as_of(lo, hi, as_of), lo, hi,
                             segments=list(segments))
        rooms += float(got.rooms)
        revenue += float(got.revenue)
    return rooms, revenue


def _month_span(start: date, end: date) -> int:
    delta = relativedelta(periods.month_start(end), periods.month_start(start))
    return delta.years * 12 + delta.months + 1


def build_pace(af: pd.DataFrame, bud: pd.DataFrame, as_of: date,
               month: Optional[date] = None, measure: str = "revenue",
               segments: Optional[list] = None) -> pd.DataFrame:
    """One measure by day of month: this year to date, last year in full, budget.

    Revenue and rooms accrue across the month; ARR is a rate, so its budget is flat.
    """
    month = periods.month_start(month or as_of)
    start, end = periods.month_bounds(month)
    days = periods.days_in_month(month)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    bud_rev = metrics.budget_month(bud, month, "monthly_budget_accom")
    bud_rooms = metrics.budget_month(bud, month, "monthly_budget_rns")

    def value(t):
        if measure == "rooms":
            return t.rooms
        if measure == "arr":
            return _ratio(t.revenue, t.rooms)
        return t.revenue

    rows = []
    for day in range(1, days + 1):
        snap = start + timedelta(days=day - 1)
        ty = (value(metrics.totals(af, snap, start, end, segments=segments))
              if snap <= as_of else float("nan"))
        ly = value(metrics.totals(af, periods.same_time_last_year(snap), ly_start, ly_end,
                                  segments=segments))
        if measure == "arr":
            budget = _ratio(bud_rev, bud_rooms)
        else:
            budget = (bud_rooms if measure == "rooms" else bud_rev) * day / days
        rows.append({"Day": day, "This Year": ty, "Last Year": ly, "Budget": budget})
    return pd.DataFrame(rows).set_index("Day")
