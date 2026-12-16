"""GMWeekly tab: the General Manager's weekly report."""

from datetime import date

import pandas as pd
import streamlit as st

from dashboard.core import gm, periods, reservations
from dashboard.data import loader
from dashboard.ui import filters, tables
from dashboard.tabs import forecaster, gm_email, pickup

TAB = "gm_weekly"

MEASURES = {"Room Revenue": "revenue_net", "Rooms Sold": "room_sold", "ARR": "arr"}


def future_otb(store, as_of: date, month: date) -> dict:
    """What the F&B lines still have to come: the month-end forecast less what the
    ledger has posted, the same figure the Pickup tab shows as Forecast OTB."""
    typed = pickup.fb_forecast_otb(store, as_of, month)
    return {row: typed.get(group, 0.0)
            for group, row in pickup.FB_FORECAST_LINES.items()}


def reservation_otb(sel) -> dict:
    """What the reservation file still has booked ahead for F&B and the minors.

    Read on the key the other tabs use, so this is served from the same cache.
    """
    bookings = loader.read_reservations(sel.group_id, sel.site_id,
                                        loader.reservation_years(sel.as_of))
    return {"F&B": reservations.forward_revenue(bookings, sel.as_of, "fnb_revenue"),
            "MOD": reservations.forward_revenue(bookings, sel.as_of, "mod_revenue")}


def reputation_table(store, as_of: date) -> pd.DataFrame:
    """One column per review site, read from what GMEmail saved."""
    out = pd.DataFrame("0", index=gm.REPUTATION_FIELDS, columns=gm_email.REVIEW_SITES)
    for site in gm_email.REVIEW_SITES:
        saved = gm_email.load_reputation(store, as_of, site)
        for field in gm.REPUTATION_FIELDS:
            value = str(saved.get(field, "") or "").strip()
            out.loc[field, site] = value or "0"
    return out


def reputation_is_empty(table: pd.DataFrame) -> bool:
    return bool((table == "0").all().all())


def rooms_forecast(entries: dict) -> dict:
    """The rooms entry table rolled up, as the overview wants it."""
    rooms = sum(float(e.get("rooms") or 0) for e in entries.values())
    revenue = sum(float(e.get("rooms") or 0) * float(e.get("arr") or 0)
                  for e in entries.values())
    return {"rooms": rooms, "revenue": revenue}


OVERVIEW_INT_ROWS = ["Rooms Sold"]
OVERVIEW_VARIANCE = [gm.VARIANCE, gm.D_STLY, gm.D_LY]


def render(bundle, sel) -> None:
    as_of = sel.as_of
    lo, hi = gm.week_range(as_of)
    month = periods.month_start(as_of)
    store = loader.load_inputs(bundle.site_id)

    tables.section(
        f"Manager's Weekly Report — week ending {as_of:%d %B %Y}",
        (f"Last 7 Days covers {lo:%d %b} to {hi:%d %b}. Every other column covers a "
         "full month. The room figures exclude complimentary rooms and house-use "
         "rooms.",
         "Please enter the month-end forecast figures on the GMEmail tab.",),
    )

    st.markdown("##### 1 · Overview / Current Month Forecast")
    entries = forecaster.load_entries(store, as_of, bundle.segments, month)
    overview = gm.overview(bundle.actual_forecast, bundle.eod, bundle.monthly_budget,
                           as_of, bundle.segments, forecast=rooms_forecast(entries),
                           ledger_forecast=forecaster.load_ledger(store, as_of, month),
                           eod_segments=bundle.eod_segments,
                           future_otb=future_otb(store, as_of, month),
                           dept_otb=reservation_otb(sel))
    tables.show_html(overview, formats={c: "money" for c in overview.columns},
                     variance=OVERVIEW_VARIANCE, int_rows=OVERVIEW_INT_ROWS,
                     key_rows=list(gm.OVERVIEW_KEY_ROWS),
                     border_rows=list(gm.OVERVIEW_SECTIONS),
                     border_before=list(gm.OVERVIEW_BORDERS),
                     total_rows=["Total Revenue"])

    st.divider()
    st.markdown("##### 2 · Monthly Rooms Forecast")
    chosen = filters.month_picker("gmw_fc_month", "Month/Year")
    by_month = forecaster.load_entries_by_month(store, as_of, bundle.segments,
                                               chosen, 1)
    grid = gm.three_month_forecast(bundle.actual_forecast, bundle.monthly_budget,
                                   as_of, bundle.segments, by_month,
                                   months=1, month=chosen)
    tables.show_html(grid, formats={c: "money" for c in grid.columns},
                     group_lines=True,
                     variance=[c for c in grid.columns if c[1].startswith("Variance")],
                     border_before=[c for c in grid.columns
                                    if c[1] in gm.MONTH_FORECAST_BORDERS])

    st.divider()
    st.markdown("##### 3.1 · Daily Occupancy Mix by Market Segment — last 7 days")
    daily = gm.daily_segment_otb(bundle.actual_forecast, bundle.availability,
                                 as_of, bundle.segments)
    tables.show_html(daily, formats={c: "pct" for c in daily.columns},
                     border_before=[daily.columns[0], gm.WEEK_AVERAGE])

    st.markdown("##### 3.2 · Daily ARR by Market Segment — last 7 days")
    arr = gm.daily_segment_arr(bundle.actual_forecast, as_of, bundle.segments)
    tables.show_html(arr, formats={c: "money" for c in arr.columns},
                     border_before=[arr.columns[0], gm.WEEK_AVERAGE])

    st.divider()
    st.markdown("##### 4 · Pickup & Cancellations for the last 7 days")
    choice = st.radio("Measure", list(MEASURES), horizontal=True, key="gmw_measure")
    measure = MEASURES[choice]

    st.markdown("###### Cumulative OTB & Pickup by Market Segment — last 7 days")
    week = gm.week_pickup_by_segment(bundle.actual_forecast, as_of, bundle.segments,
                                     measure=measure)
    kind = "int" if measure == "room_sold" else "money"
    tables.show_html(week, formats={c: kind for c in week.columns},
                     group_lines=True,
                     border_before=[week.columns[0], gm.WEEK_TOTAL],
                     signed_rows=[i for i in week.index if i[1] != "OTB"])

    weekly = gm.weekly_pickup(bundle.actual_forecast, as_of, bundle.segments,
                              measure=measure if measure != "arr" else "revenue_net")
    if measure == "arr":
        st.caption("Movement is shown as revenue, because an average rate cannot "
                   "have a pickup figure of its own.")
    money = kind if measure != "arr" else "money"

    st.markdown(f"###### MTD Pickup & Cancellations — {as_of:%b-%Y}")
    tables.show_html(weekly, formats={c: money for c in weekly.columns},
                     group_lines=True,
                     row_formats={i: "pct0" for i in weekly.index
                                  if i[1] == gm.CXL_PCT},
                     border_before=[weekly.columns[0], weekly.columns[-1]],
                     signed_rows=[i for i in weekly.index if i[1] != gm.CXL_PCT])

    st.divider()
    st.markdown("##### 5 · Food & Beverage Revenues for the last 7 days")
    daily_fb = gm.fb_daily(bundle.eod, bundle.monthly_budget, as_of,
                           bundle.eod_segments)
    tables.show_html(daily_fb, formats={c: "money" for c in daily_fb.columns},
                     group_lines=True,
                     border_before=[daily_fb.columns[0], gm.WEEK_TOTAL],
                     signed_rows=[i for i in daily_fb.index
                                  if i[1].startswith("Variance")])

    fb = gm.fb_week(bundle.eod, bundle.monthly_budget, as_of,
                    bundle.eod_segments)
    tables.show_html(fb, formats={c: "money" for c in fb.columns},
                     variance=["Variance to Budget", "Variance to ST-LY"],
                     border_before=list(gm.FB_WEEK_BORDERS))

    if gm_email.SHOW_REPUTATION:
        st.divider()
        st.markdown("##### 6 · Online Reputation")
        reputation = reputation_table(store, as_of)
        if reputation_is_empty(reputation):
            st.caption("No figures have been entered for Online Reputation. Please "
                       "enter them on the GMEmail tab.")
        tables.show_html(reputation, default=None, equal_cols=True)
