"""General Manager weekly figures: overview, daily segment book, pickup, F&B.

Rooms come from actual_forecast, so they have a forward book. F&B and the minor operating
departments come from the eod ledger, which records posted transactions only - their OTB
column stays blank rather than showing a misleading zero.
"""

from datetime import date, timedelta
from typing import Optional

import pandas as pd

from dateutil.relativedelta import relativedelta

from dashboard.core import metrics, periods

WEEK, MTD, OTB, TOTAL, BUDGET, VARIANCE = (
    "Last 7 Days", "MTD", "OTB", "Total", "Budget", "∆ Budget")
FORECAST, STLY, D_STLY, LY_TOTAL, D_LY = ("Forecast", "STLY", "∆ STLY",
                                          "LY Total", "∆ LY Total")
COLUMNS = [WEEK, MTD, OTB, TOTAL, FORECAST, BUDGET, VARIANCE,
           STLY, D_STLY, LY_TOTAL, D_LY]

FOOD = ["Food (Breakfast)", "Food (Lunch)", "Food (Dinner)"]
BEVERAGE = ["Beverage (Breakfast)", "Beverage (Lunch)", "Beverage (Dinner)"]
OTHER_FB = ["Room Service & Minibar", "Other F&B Revenue", "Rebate F&B Revenue",
            "Room Hire", "Package Profit & Others", "F&B Discount & Allowance"]
MOD_OTHER_MAJORS = ("Other Income", "Business Centre")

FB_ROWS = [("Food Revenue", FOOD, "Total Food Revenues"),
           ("Beverage Revenue", BEVERAGE, "Total Beverage Revenues"),
           ("Other F&B Revenue", OTHER_FB, None)]
SPA = ["Massage & Treatment", "Spa Package", "Spa Membership", "Spa Course",
       "Spa Retail & Merchandise", "Day Use & Hotel Access", "Class/Instructor",
       "Spa Food", "Spa Beverage", "Other Spa Revenue"]
MOD_ROWS = [("Laundry", ["Laundry"], "Laundry"),
            ("Limousine", ["Limousine"], "Limousine"),
            ("Car Park", ["Car Park"], "Car Park"),
            ("Spa Revenue", SPA, None)]

OVERVIEW_KEY_ROWS = ("Total F&B Revenue", "Total MOD Revenue")
OVERVIEW_SECTIONS = ("Rooms Revenue", "Food Revenue", "Laundry",
                     "Total Revenue")
OVERVIEW_BORDERS = ("Last 7 Days", "MTD", "Forecast", "Budget",
                    "STLY", "LY Total")

REPUTATION_FIELDS = [
    "Actual Rating", "Target Rating", "Actual Rank", "Target Rank",
    "Last Week Rank", "Last Month Rank", "No. Reviews MTD", "No. Reviews YTD",
    "(%) Positive Reviews", "(%) Neutral Reviews", "(%) Negative Reviews",
    "No. Reviews This Week", "No. Responses", "Response Rate (%)",
]


def week_range(as_of: date) -> tuple:
    return as_of - timedelta(days=6), as_of


def _eod_net(eod: pd.DataFrame, lo: date, hi: date, segments: list) -> float:
    if eod is None or eod.empty or hi < lo:
        return 0.0
    part = eod[eod["stay_date"].between(pd.Timestamp(lo), pd.Timestamp(hi))
               & eod["segment"].isin(segments)]
    return float(part["net"].sum()) if not part.empty else 0.0


OTHER_FB_MAJOR = ("Other F&B Revenues",)
# Spa Deposit is a major of its own: money taken, not money earned, so it stays out.
SPA_MAJOR = ("Spa Revenues",)
MOD_OTHER_MAJOR_BUDGET = ("Telephone Revenues", "Business Centre",
                          "Other Income")

# Lines the budget file gives no total row for, so the eod_segment config says which
# segments belong and their budgets are added up.
MAJOR_BUDGETS = {"Other F&B Revenue": OTHER_FB_MAJOR, "Spa Revenue": SPA_MAJOR}


def segments_under(eod_segments: pd.DataFrame, majors: tuple) -> list:
    """Every eod segment filed under these major segments, for budget lookups."""
    if eod_segments is None or eod_segments.empty:
        return []
    hit = eod_segments[eod_segments["major_segment"].isin(list(majors))]
    return sorted(hit["segment"].dropna().astype(str).unique())


def budget_for_majors(bud: pd.DataFrame, eod_segments: pd.DataFrame, month: date,
                      majors: tuple) -> float:
    """The budget file names single segments, not majors, so add up their rows."""
    return sum(float(metrics.budget_month(bud, month, "monthly_budget", segment=seg) or 0.0)
               for seg in segments_under(eod_segments, majors))


def _eod_major(eod: pd.DataFrame, lo: date, hi: date, majors: tuple) -> float:
    if eod is None or eod.empty or hi < lo:
        return 0.0
    part = eod[eod["stay_date"].between(pd.Timestamp(lo), pd.Timestamp(hi))
               & eod["major_segment"].isin(majors)]
    return float(part["net"].sum()) if not part.empty else 0.0


def overview(af: pd.DataFrame, eod: pd.DataFrame, bud: pd.DataFrame, as_of: date,
             segments: list, forecast: Optional[dict] = None,
             ledger_forecast: Optional[dict] = None,
             eod_segments: Optional[pd.DataFrame] = None,
             future_otb: Optional[dict] = None,
             dept_otb: Optional[dict] = None) -> pd.DataFrame:
    """Rooms, F&B and minor departments: the week, the month, the book and the forecast.

    Every column but Last 7 Days is a whole-month figure. Only rooms have a forward book,
    so OTB reads 0 for the ledger lines rather than inventing one.
    """
    forecast = forecast or {}
    ledger_forecast = ledger_forecast or {}
    future_otb = future_otb or {}
    dept_otb = dept_otb or {}
    month = periods.month_start(as_of)
    start, end = periods.month_bounds(as_of)
    w_lo, w_hi = week_range(as_of)
    mtd_hi = min(end, as_of)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    ly_mtd = periods.same_time_last_year(mtd_hi)
    stly_as_of = periods.same_time_last_year(as_of)

    rows = {}

    # The reporting segments only: comp and house-use are not sellable business.
    only = list(segments)
    wk = metrics.totals(af, as_of, w_lo, w_hi, segments=only)
    md = metrics.totals(af, as_of, start, mtd_hi, segments=only)
    fw = (metrics.totals(af, as_of, as_of + timedelta(days=1), end, segments=only)
          if as_of < end else metrics.Totals(0, 0))
    # Last year at the same point: the whole month on the books then, so it
    # compares like for like with Total (this year's MTD plus forward book).
    stly = metrics.totals(af, stly_as_of, ly_start, ly_end, segments=only)
    lyt = metrics.totals(af, ly_end, ly_start, ly_end, segments=only)

    bud_rev = sum(metrics.budget_month(bud, month, "monthly_budget_accom", segment=s)
                  for s in segments)
    bud_rooms = sum(metrics.budget_month(bud, month, "monthly_budget_rns", segment=s)
                    for s in segments)
    f_rev = float(forecast.get("revenue") or 0.0)
    f_rooms = float(forecast.get("rooms") or 0.0)

    rows["Rooms Revenue"] = _line(wk.revenue, md.revenue, fw.revenue, f_rev, bud_rev,
                                  stly.revenue, lyt.revenue)
    rows["Rooms Sold"] = _line(wk.rooms, md.rooms, fw.rooms, f_rooms, bud_rooms,
                               stly.rooms, lyt.rooms)
    rows["ARR"] = _arr_line(wk, md, fw, f_rev, f_rooms, bud_rev, bud_rooms, stly, lyt)

    for label, members, budget_key in FB_ROWS + MOD_ROWS:
        rows[label] = _ledger_row(eod, bud, month, w_lo, w_hi, start, mtd_hi,
                                  ly_start, ly_mtd, ly_end, members, budget_key,
                                  ledger_forecast.get(label),
                                  future_otb.get(label))
        if label in MAJOR_BUDGETS:
            rows[label][COLUMNS.index(BUDGET)] = budget_for_majors(
                bud, eod_segments, month, MAJOR_BUDGETS[label])
    rows["Total F&B Revenue"] = _sum_rows(rows, [r[0] for r in FB_ROWS])

    rows["Others/Miscellaneous"] = _major_row(
        eod, w_lo, w_hi, start, mtd_hi, ly_start, ly_mtd, ly_end,
        ledger_forecast.get("Miscellaneous/Others"))
    rows["Others/Miscellaneous"][COLUMNS.index(BUDGET)] = budget_for_majors(
        bud, eod_segments, month, MOD_OTHER_MAJOR_BUDGET)
    rows["Total MOD Revenue"] = _sum_rows(
        rows, [r[0] for r in MOD_ROWS] + ["Others/Miscellaneous"])

    # The reservation file books F&B and MOD ahead, but has no line split to
    # share out, so only the two department totals take it.
    for label, key in (("Total F&B Revenue", "F&B"), ("Total MOD Revenue", "MOD")):
        if key in dept_otb:
            _set_otb(rows[label], float(dept_otb[key] or 0.0))

    rows["Total Revenue"] = _sum_rows(
        rows, ["Rooms Revenue", "Total F&B Revenue", "Total MOD Revenue"])

    order = (["Rooms Revenue", "Rooms Sold", "ARR"]
             + [r[0] for r in FB_ROWS] + ["Total F&B Revenue"]
             + [r[0] for r in MOD_ROWS] + ["Others/Miscellaneous", "Total MOD Revenue"]
             + ["Total Revenue"])
    out = pd.DataFrame(rows, index=COLUMNS).T.loc[order]
    for column in COLUMNS:
        rooms = out.loc["Rooms Sold", column]
        out.loc["ARR", column] = metrics.arr(out.loc["Rooms Revenue", column], rooms)
    out[VARIANCE] = out[TOTAL] - out[BUDGET]
    out[D_STLY] = out[TOTAL] - out[STLY]
    out[D_LY] = out[TOTAL] - out[LY_TOTAL]
    return out


def _line(week, mtd, otb, forecast, budget, stly, ly_total) -> list:
    """Column order is fixed; the three variances are filled once the frame exists."""
    return [week, mtd, otb, mtd + otb, forecast, budget, 0.0, stly, 0.0, ly_total, 0.0]


def _arr_line(wk, md, fw, f_rev, f_rooms, bud_rev, bud_rooms, stly, lyt) -> list:
    """An average rate is never summed; each cell is its own revenue over its own rooms."""
    return _line(metrics.arr(wk.revenue, wk.rooms), metrics.arr(md.revenue, md.rooms),
                 metrics.arr(fw.revenue, fw.rooms), metrics.arr(f_rev, f_rooms),
                 metrics.arr(bud_rev, bud_rooms), metrics.arr(stly.revenue, stly.rooms),
                 metrics.arr(lyt.revenue, lyt.rooms))


def _major_row(eod, w_lo, w_hi, start, mtd_hi, ly_start, ly_mtd, ly_end,
               forecast) -> list:
    return _line(_eod_major(eod, w_lo, w_hi, MOD_OTHER_MAJORS),
                 _eod_major(eod, start, mtd_hi, MOD_OTHER_MAJORS), 0.0,
                 float(forecast or 0.0), 0.0,
                 _eod_major(eod, ly_start, ly_mtd, MOD_OTHER_MAJORS),
                 _eod_major(eod, ly_start, ly_end, MOD_OTHER_MAJORS))


def _ledger_row(eod, bud, month, w_lo, w_hi, start, mtd_hi, ly_start, ly_mtd, ly_end,
                members, budget_key, forecast, future=None) -> list:
    """The ledger posts transactions only, so its forward book is whatever was typed
    as Future OTB on the Pickup tab - zero when nothing was entered."""
    budget = (metrics.budget_month(bud, month, "monthly_budget", segment=budget_key)
              if budget_key else 0.0)
    return _line(_eod_net(eod, w_lo, w_hi, members),
                 _eod_net(eod, start, mtd_hi, members), float(future or 0.0),
                 float(forecast or 0.0), float(budget or 0.0),
                 _eod_net(eod, ly_start, ly_mtd, members),
                 _eod_net(eod, ly_start, ly_end, members))


def _set_otb(row: list, booked: float) -> None:
    """Replace a row's forward book, and re-make the total it feeds."""
    row[COLUMNS.index(OTB)] = booked
    row[COLUMNS.index(TOTAL)] = row[COLUMNS.index(MTD)] + booked


def _sum_rows(rows: dict, labels: list) -> list:
    out = []
    for i in range(len(COLUMNS)):
        keep = [rows[l][i] for l in labels if l in rows and pd.notna(rows[l][i])]
        out.append(sum(keep) if keep else 0.0)
    return out


WEEK_AVERAGE = "Week Average"


def _week_days(as_of: date) -> tuple:
    lo, hi = week_range(as_of)
    days = [lo + timedelta(days=i) for i in range(7)]
    return days, [d.strftime("%a %d %b") for d in days]


def _day_snapshot(day: date, as_of: date) -> date:
    """Which as-of row holds this stay date.

    A closed month is stored only at its own month end, so a day in last month has to
    be read there; reading it at today's as-of finds nothing and shows zero.
    """
    start, end = periods.month_bounds(day)
    return metrics.production_as_of(start, end, as_of)


def daily_segment_arr(af: pd.DataFrame, as_of: date, segments: list) -> pd.DataFrame:
    """Average rate per segment for each of the last seven stay dates.

    The week column is the week's revenue over the week's rooms, not the mean of the
    seven daily rates: that would weight a quiet day the same as a full one.
    """
    lo, hi = week_range(as_of)
    days, labels = _week_days(as_of)
    idx = list(segments)
    out = pd.DataFrame(0.0, index=idx + ["TOTAL"], columns=labels + [WEEK_AVERAGE])

    totals = pd.DataFrame(0.0, index=idx, columns=["rooms", "revenue"])
    for day, label in zip(days, labels):
        got = metrics.by_group(af, _day_snapshot(day, as_of), day, day,
                               by="ms_dor", index=idx)
        totals += got[["rooms", "revenue"]]
        for seg in idx:
            out.loc[seg, label] = metrics.arr(got.loc[seg, "revenue"],
                                             got.loc[seg, "rooms"])
        out.loc["TOTAL", label] = metrics.arr(got["revenue"].sum(), got["rooms"].sum())

    # Summed from the days above, so the average uses the same snapshot per day.
    for seg in idx:
        out.loc[seg, WEEK_AVERAGE] = metrics.arr(totals.loc[seg, "revenue"],
                                                 totals.loc[seg, "rooms"])
    out.loc["TOTAL", WEEK_AVERAGE] = metrics.arr(totals["revenue"].sum(),
                                                 totals["rooms"].sum())
    return out


def daily_segment_otb(af: pd.DataFrame, av: pd.DataFrame, as_of: date,
                      segments: list) -> pd.DataFrame:
    """Occupancy mix per segment for each of the last seven stay dates."""
    lo, hi = week_range(as_of)
    days = [lo + timedelta(days=i) for i in range(7)]
    labels = [d.strftime("%a %d %b") for d in days]
    out = pd.DataFrame(0.0, index=list(segments) + ["TOTAL"],
                       columns=labels + [WEEK_AVERAGE])

    week_avail = metrics.rooms_available(av, lo, hi)
    sold = pd.Series(0.0, index=list(segments))
    for day, label in zip(days, labels):
        available = metrics.rooms_available(av, day, day)
        got = metrics.by_group(af, _day_snapshot(day, as_of), day, day,
                               by="ms_dor", index=list(segments))
        sold += got["rooms"]
        for seg in segments:
            out.loc[seg, label] = metrics.occupancy(got.loc[seg, "rooms"], available)
        out.loc["TOTAL", label] = out.loc[list(segments), label].sum()

    for seg in segments:
        out.loc[seg, WEEK_AVERAGE] = metrics.occupancy(sold[seg], week_avail)
    out.loc["TOTAL", WEEK_AVERAGE] = out.loc[list(segments), WEEK_AVERAGE].sum()
    return out


THREE_MONTH_COLUMNS = ["Total OTB", "Budget", "Variance To Budget",
                       "Forecast", "Variance To Forecast"]
ROOM_REVENUE = "Room Revenue"
THREE_MONTH_MEASURES = [ROOM_REVENUE, "Rooms Sold", "ARR"]
MONTH_FORECAST_BORDERS = ("Total OTB", "Budget", "Forecast")


def three_month_forecast(af: pd.DataFrame, bud: pd.DataFrame, as_of: date,
                         segments: list, entries_by_month: Optional[dict] = None,
                         months: int = 3,
                         month: Optional[date] = None) -> pd.DataFrame:
    """Segment x measure rows, with the next few months as column groups.

    Each month shows the whole-month book at the as-of date against its budget and
    against the month-end forecast typed on the entry table.
    """
    entries_by_month = entries_by_month or {}
    start = periods.month_start(month or as_of)
    wanted = [periods.month_start(start + relativedelta(months=i)) for i in range(months)]
    labels = [m.strftime("%b-%Y") for m in wanted]

    columns = pd.MultiIndex.from_tuples(
        [(lb, c) for lb in labels for c in THREE_MONTH_COLUMNS])
    index = pd.MultiIndex.from_tuples(
        [(s, m) for s in list(segments) + ["TOTAL"] for m in THREE_MONTH_MEASURES])
    out = pd.DataFrame(0.0, index=index, columns=columns)

    for month, label in zip(wanted, labels):
        lo, hi = periods.month_bounds(month)
        book = metrics.by_group(af, as_of, lo, hi, by="ms_dor", index=list(segments))
        entries = entries_by_month.get(month, {})

        totals = {c: [0.0, 0.0] for c in THREE_MONTH_COLUMNS}
        for seg in segments:
            entry = entries.get(seg, {})
            f_rooms = float(entry.get("rooms") or 0.0)
            f_rev = f_rooms * float(entry.get("arr") or 0.0)
            values = {
                "Total OTB": (float(book.loc[seg, "revenue"]), float(book.loc[seg, "rooms"])),
                "Budget": (metrics.budget_month(bud, month, "monthly_budget_accom", segment=seg),
                           metrics.budget_month(bud, month, "monthly_budget_rns", segment=seg)),
                "Forecast": (f_rev, f_rooms),
            }
            values["Variance To Budget"] = _diff(values["Total OTB"], values["Budget"])
            values["Variance To Forecast"] = _diff(values["Total OTB"], values["Forecast"])
            for col, (rev, rooms) in values.items():
                out.loc[(seg, ROOM_REVENUE), (label, col)] = rev
                out.loc[(seg, "Rooms Sold"), (label, col)] = rooms
                out.loc[(seg, "ARR"), (label, col)] = metrics.arr(rev, rooms)
                totals[col][0] += rev
                totals[col][1] += rooms

        for col, (rev, rooms) in totals.items():
            out.loc[("TOTAL", ROOM_REVENUE), (label, col)] = rev
            out.loc[("TOTAL", "Rooms Sold"), (label, col)] = rooms
            out.loc[("TOTAL", "ARR"), (label, col)] = metrics.arr(rev, rooms)
    return out


def _diff(a: tuple, b: tuple) -> tuple:
    return a[0] - b[0], a[1] - b[1]


WEEK_MOVEMENTS = ["OTB", "Pickup", "CXL", "Net Pickup"]
WEEK_TOTAL = "Week Total"


def week_pickup_by_segment(af: pd.DataFrame, as_of: date, segments: list,
                           measure: str = "revenue_net") -> pd.DataFrame:
    """What each of the last seven days did to the whole book, per segment.

    OTB is the book standing at the close of that day; the three movement rows are the
    change from the day before. `measure` is revenue_net, room_sold or arr.
    """
    days, labels = _week_days(as_of)
    index = pd.MultiIndex.from_tuples(
        [(s, m) for s in list(segments) + ["TOTAL"] for m in WEEK_MOVEMENTS])
    out = pd.DataFrame(0.0, index=index, columns=labels + [WEEK_TOTAL])

    idx = list(segments)
    for day, label in zip(days, labels):
        # Both snapshots read the same month, so a week crossing a month end compares
        # September with September rather than reading last month's book as a wipe-out.
        lo, hi = periods.month_bounds(day)
        now = _book(af, day, lo, hi, idx)
        prev = _book(af, day - timedelta(days=1), lo, hi, idx)
        for seg in idx:
            here, before = _pick(now, seg, measure), _pick(prev, seg, measure)
            change = here - before
            out.loc[(seg, "OTB"), label] = here
            out.loc[(seg, "Pickup"), label] = max(change, 0.0)
            out.loc[(seg, "CXL"), label] = min(change, 0.0)
            out.loc[(seg, "Net Pickup"), label] = change
        # Added up, not netted: one segment gaining while another cancels must show
        # both, or a busy day looks quiet.
        out.loc[("TOTAL", "OTB"), label] = _pick(now, "TOTAL", measure)
        for row in ("Pickup", "CXL", "Net Pickup"):
            out.loc[("TOTAL", row), label] = sum(out.loc[(s, row), label] for s in idx)

    for seg in idx + ["TOTAL"]:
        # A running book is not additive, so its total column stays blank.
        out.loc[(seg, "OTB"), WEEK_TOTAL] = float("nan")
        for row in ("Pickup", "CXL", "Net Pickup"):
            out.loc[(seg, row), WEEK_TOTAL] = out.loc[(seg, row), labels].sum()
    return out


def _book(af: pd.DataFrame, snap: date, lo: date, hi: date,
          segments: list) -> pd.DataFrame:
    """The book at one snapshot for stay dates inside one month."""
    empty = pd.DataFrame(0.0, index=segments, columns=["rooms", "revenue"])
    if af is None or af.empty:
        return empty
    part = af[(af["as_of"] == pd.Timestamp(snap))
              & af["stay_date"].between(pd.Timestamp(lo), pd.Timestamp(hi))]
    if part.empty:
        return empty
    got = part.groupby("ms_dor")[["room_sold", "revenue_net"]].sum()
    got = got.rename(columns={"room_sold": "rooms", "revenue_net": "revenue"})
    return got.reindex(segments).fillna(0.0)


def _pick(book: pd.DataFrame, seg: str, measure: str) -> float:
    rooms = float(book["rooms"].sum() if seg == "TOTAL" else book.loc[seg, "rooms"])
    revenue = float(book["revenue"].sum() if seg == "TOTAL" else book.loc[seg, "revenue"])
    if measure == "room_sold":
        return rooms
    if measure == "arr":
        return metrics.arr(revenue, rooms)
    return revenue


CXL_PCT = "CXL (%) of Pickup"
MOVEMENTS = ["Cancellations", "Pickup", "Net Pickup", CXL_PCT]

# The four tables that follow the combined one, in reading order.
MTD_TABLES = [("Cancellations", "MTD Cancellations"),
              ("Pickup", "MTD Pickup"),
              (CXL_PCT, "MTD Cancellations (%) of Pickup"),
              ("Net Pickup", "MTD Net Pickup")]


def one_movement(weekly: pd.DataFrame, movement: str) -> pd.DataFrame:
    """One movement across every segment, so a week reads down a single column."""
    part = weekly.xs(movement, level=1)
    part.index.name = "Market Segment"
    return part


def weekly_pickup(af: pd.DataFrame, as_of: date, segments: list,
                  measure: str = "revenue_net") -> pd.DataFrame:
    """Cancellation and pickup movement grouped into weeks of the as-of month.

    One pivot of (as_of x stay_date) diffed along the as-of axis, rather than a slice per
    segment per day - the naive form is far too slow on a full year of snapshots.
    """
    start, end = periods.month_bounds(as_of)
    weeks, day = [], start
    while day <= end:
        weeks.append((day, min(day + timedelta(days=6), end)))
        day += timedelta(days=7)
    labels = [f"Week {i + 1}" for i in range(len(weeks))]

    index = pd.MultiIndex.from_tuples(
        [(s, m) for s in list(segments) + ["TOTAL"] for m in MOVEMENTS])
    out = pd.DataFrame(0.0, index=index, columns=labels + ["MTD"])

    live = [start + timedelta(days=i) for i in range((min(end, as_of) - start).days + 1)]
    if not live:
        return out
    wanted = [pd.Timestamp(start - timedelta(days=1))] + [pd.Timestamp(d) for d in live]

    if af is None or af.empty:
        return out
    part = af[af["stay_date"].between(pd.Timestamp(start), pd.Timestamp(end))
              & af["as_of"].isin(wanted)]
    if part.empty:
        return out

    pivot = part.pivot_table(index=["ms_dor", "stay_date"], columns="as_of",
                            values=measure, aggfunc="sum")
    pivot = pivot.reindex(columns=wanted).fillna(0)
    diff = pivot.diff(axis=1).iloc[:, 1:]
    cxl = diff.clip(upper=0).groupby(level=0).sum()
    pick = diff.clip(lower=0).groupby(level=0).sum()

    for seg in segments:
        c_row = cxl.loc[seg] if seg in cxl.index else None
        p_row = pick.loc[seg] if seg in pick.index else None
        for (lo, hi), label in zip(weeks, labels):
            days = [pd.Timestamp(d) for d in live if lo <= d <= hi]
            c = float(c_row[days].sum()) if c_row is not None and days else 0.0
            p = float(p_row[days].sum()) if p_row is not None and days else 0.0
            _write(out, seg, label, c, p)
        _write(out, seg, "MTD",
               out.loc[(seg, "Cancellations"), labels].sum(),
               out.loc[(seg, "Pickup"), labels].sum())

    for col in labels + ["MTD"]:
        c = sum(out.loc[(s, "Cancellations"), col] for s in segments)
        p = sum(out.loc[(s, "Pickup"), col] for s in segments)
        _write(out, "TOTAL", col, c, p)
    return out


def _write(out, seg, col, cxl, pick) -> None:
    out.loc[(seg, "Cancellations"), col] = cxl
    out.loc[(seg, "Pickup"), col] = pick
    out.loc[(seg, "Net Pickup"), col] = cxl + pick
    if pick:
        pct = abs(cxl / pick)
    elif cxl + pick:
        pct = abs(cxl / (cxl + pick))
    else:
        pct = 0.0
    out.loc[(seg, "CXL (%) of Pickup"), col] = pct


FB_FLASH_ROWS = [("Food Revenues", FOOD, "Total Food Revenues"),
                 ("Beverage Revenues", BEVERAGE, "Total Beverage Revenues"),
                 ("Other F&B Revenues", OTHER_FB, None)]
FB_COLUMNS = ["This Week", "MTD", "MTD Budget", "Variance to Budget",
              "ST-LY", "Variance to ST-LY"]
FB_WEEK_BORDERS = ("This Week", "MTD", "ST-LY")
FB_DAILY_BORDERS = ("This Week", "Daily Budget", "ST-LY")


FB_DAILY_ROWS = ["This Week", "Daily Budget", "Variance to Budget",
                 "ST-LY", "Variance to ST-LY"]


def fb_daily(eod: pd.DataFrame, bud: pd.DataFrame, as_of: date,
             eod_segments: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Each F&B line day by day, against that day's budget and the matching day last year.

    The budget is the month's figure split evenly across its days, which is the only
    daily budget the monthly file can give.
    """
    days, labels = _week_days(as_of)
    lines = [r[0] for r in FB_FLASH_ROWS] + ["Total F&B Revenue"]
    index = pd.MultiIndex.from_tuples([(l, r) for l in lines for r in FB_DAILY_ROWS])
    out = pd.DataFrame(0.0, index=index, columns=labels + [WEEK_TOTAL])

    for line, members, key in FB_FLASH_ROWS:
        for day, column in zip(days, labels):
            monthly = (metrics.budget_month(bud, periods.month_start(day),
                                            "monthly_budget", segment=key) if key
                       else budget_for_majors(bud, eod_segments,
                                              periods.month_start(day), OTHER_FB_MAJOR))
            budget = float(monthly or 0.0) / periods.days_in_month(day)
            actual = _eod_net(eod, day, day, members)
            ly_day = periods.same_time_last_year(day)
            stly = _eod_net(eod, ly_day, ly_day, members)
            out.loc[(line, "This Week"), column] = actual
            out.loc[(line, "Daily Budget"), column] = budget
            out.loc[(line, "Variance to Budget"), column] = actual - budget
            out.loc[(line, "ST-LY"), column] = stly
            out.loc[(line, "Variance to ST-LY"), column] = actual - stly

    parts = [r[0] for r in FB_FLASH_ROWS]
    for row in FB_DAILY_ROWS:
        out.loc[("Total F&B Revenue", row)] = sum(out.loc[(l, row)] for l in parts)
    for line in lines:
        for row in FB_DAILY_ROWS:
            out.loc[(line, row), WEEK_TOTAL] = out.loc[(line, row), labels].sum()
    return out


def fb_week(eod: pd.DataFrame, bud: pd.DataFrame, as_of: date,
            eod_segments: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """F&B for the last seven days and month to date, against budget and last year."""
    month = periods.month_start(as_of)
    start, end = periods.month_bounds(as_of)
    w_lo, w_hi = week_range(as_of)
    days, elapsed = periods.days_in_month(as_of), as_of.day
    ly_start = periods.last_year_month(month)
    ly_mtd = periods.same_time_last_year(min(end, as_of))

    rows = {}
    for label, members, key in FB_FLASH_ROWS:
        week = _eod_net(eod, w_lo, w_hi, members)
        mtd = _eod_net(eod, start, as_of, members)
        monthly = (metrics.budget_month(bud, month, "monthly_budget", segment=key)
                   if key else budget_for_majors(bud, eod_segments, month, OTHER_FB_MAJOR))
        budget = monthly * elapsed / days
        stly = _eod_net(eod, ly_start, ly_mtd, members)
        rows[label] = [week, mtd, budget, mtd - budget, stly, mtd - stly]

    out = pd.DataFrame(rows, index=FB_COLUMNS).T
    out.loc["Total F&B Revenue"] = out.sum()
    return out
