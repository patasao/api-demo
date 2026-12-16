"""GMEmail tab: the email-ready weekly summary, with a clipboard copy that keeps tables."""

from datetime import date
from html import escape as html_escape

import pandas as pd
import streamlit as st

from dashboard.core import (forecast, gm, gm_excel, gm_grids, periods,
                            reservations)
from dashboard.data import inputs, loader
from dashboard.tabs import forecaster
from dashboard.ui import tables, theme

TAB = "gm_email"
COMMENTARY = "commentary"
FORECASTS = "dept_forecast"

GRID_SECTION = "grid"
AOB = "10"
# Other Issues & AOB was section 5 before the grids landed between them.
AOB_WAS = "5"
DEPARTMENTS = ["Rooms", "F&B", "MOD", "Spa"]
OTB_COLUMN = "OTB"
OVERVIEW_BORDERS = ("MTD", "Budget")
# One line under the room lines, one under the two department lines.
OVERVIEW_ROW_BORDERS = ("Rooms Revenue", "F&B Revenue", "Total Revenue")
FORECAST_BORDERS = ("Forecast", "Budget")
WEEK_ROWS = ["This Week Pickup", "This Week CXLs", "Net Pickup"]
PICKUP_ORDER = WEEK_ROWS + ["MTD Pickup", "MTD Cancellations",
                            "MTD Net Pickup", "MTD CXL (%) of Pickup"]
PICKUP_BORDERS = ("This Week Pickup", "MTD Pickup")

# Which entry lines and which budget rows make up each department.
DEPT_LINES = {
    "F&B": ["Food Revenue", "Beverage Revenue", "Other F&B Revenue"],
    "MOD": ["Laundry", "Limousine", "Car Park", "Miscellaneous/Others"],
    "Spa": ["Spa Revenue"],
}
DEPT_BUDGET_ROWS = {
    "F&B": ["Total Food Revenues", "Total Beverage Revenues"],
}
# MOD and Spa have no single budget row, so they are added up from their major segments.
DEPT_BUDGET_MAJORS = {
    "F&B": ("Other F&B Revenues",),
    "MOD": ("Telephone Revenues", "Miscellaneous Revenues", "Business Centre",
            "Other Income"),
    "Spa": gm.SPA_MAJOR,
}

PREVIEW_NOTE = ("This is a preview only. To add your commentary, please download "
                "the template.")
DOWNLOAD_LABEL = "Download Template"
# A comment is read here and written in the workbook, so the box is flat.
COMMENT_BOX = ('<div style="border:1px solid #C6D0DC;border-radius:4px;'
               'background:#F7F9FB;padding:8px 10px;min-height:52px;'
               'font-family:Calibri,sans-serif;font-size:0.9rem;'
               'white-space:pre-wrap">{text}</div>')
XLSX_MIME = ("application/vnd.openxmlformats-officedocument"
             ".spreadsheetml.sheet")
# Online Reputation is parked, not removed: turn this on to show it again.
SHOW_REPUTATION = False

SECTION_REP = "reputation"
REVIEW_SITES = ["TripAdvisor", "Booking.com", "Ctrip"]

# The two grids sit side by side, each only as wide as its own columns. A column
# split sized them to the page instead, leaving a blank strip between them.
ENTRY_GAP = "medium"

NET_NOTE = ("Please enter net figures. These should exclude VAT, other taxes and "
            "service charge.")

# One width for all four accommodation columns. The grid only honours it when the
# element is sized by its content: a stretched one shares the spare width out again.
ENTRY_COL_WIDTH = 140


def _entry_section(store: pd.DataFrame, site_id: str, as_of: date, segments: list) -> None:
    """Both month-end forecasts: rooms by segment, and the lines the ledger cannot book.

    Storage keys stay under the forecaster tab so forecasts saved before this moved
    across are still read back.
    """
    month = periods.month_start(as_of)
    rooms = forecaster.load_entries(store, as_of, segments, month)
    ledger = forecaster.load_ledger(store, as_of, month)
    choices = [forecaster.month_label(m) for m in periods.month_options(month)]
    label = forecaster.month_label(month)

    rooms_frame = pd.DataFrame(
        [{forecaster.MONTH_COL: label, "Market Segment": s,
          "Rooms Sold": rooms[s]["rooms"], "ARR": rooms[s]["arr"]} for s in segments]
    ).set_index("Market Segment")
    ledger_frame = pd.DataFrame(
        [{forecaster.MONTH_COL: label, "Segment": line, "Month End Forecast": ledger[line]}
         for line in forecaster.LEDGER_LINES]
    ).set_index("Segment")

    st.caption("To change the month, double click the Month-Year cell.")
    st.caption(NET_NOTE)
    with st.form("gme_entry_form", width="stretch"):
        with st.container(horizontal=True, gap=ENTRY_GAP):
            with st.container(width="content"):
                st.markdown("**Accommodation**")
                edited_rooms = st.data_editor(
                    rooms_frame, width="content", key="gme_rooms_editor",
                    column_config={
                        "_index": st.column_config.Column(
                            alignment="left", width=ENTRY_COL_WIDTH),
                        forecaster.MONTH_COL: forecaster.month_column(
                            choices, width=ENTRY_COL_WIDTH),
                        "Rooms Sold": st.column_config.NumberColumn(
                            min_value=0.0, step=1.0, format="%.0f", alignment="left",
                            width=ENTRY_COL_WIDTH),
                        "ARR": st.column_config.NumberColumn(
                            min_value=0.0, step=1.0, format="%.2f", alignment="left",
                            width=ENTRY_COL_WIDTH),
                    })
            with st.container(width="content"):
                st.markdown("**Food, beverage and minor departments**")
                edited_ledger = st.data_editor(
                    ledger_frame, width="content", key="gme_ledger_editor",
                    column_config={
                        "_index": st.column_config.Column(alignment="left"),
                        forecaster.MONTH_COL: forecaster.month_column(choices),
                        "Month End Forecast": st.column_config.NumberColumn(
                            min_value=0.0, step=100.0, format="%.2f", alignment="left"),
                    })
        saved = st.form_submit_button("Save forecast", type="primary")
    # Set by the save below, then read on the rerun it asks for.
    if st.session_state.pop("gme_saved", False):
        st.success("Forecast saved.")
    st.caption(forecaster.stamp_text(forecaster.last_saved(store, as_of, month)))

    if not saved:
        return

    bad = _bad_months(edited_rooms, edited_ledger, choices)
    if bad:
        st.error("Month/Year must be one of the months offered in the list. "
                 f"The following were not saved: {', '.join(bad)}")
        return

    updated = store
    for seg in segments:
        target = forecaster._parse_month(edited_rooms.loc[seg, forecaster.MONTH_COL], month)
        for field, column in (("rooms", "Rooms Sold"), ("arr", "ARR")):
            updated = inputs.upsert(updated, as_of, forecaster.TAB, forecaster.SECTION,
                                    forecaster.entry_key(target, seg, field),
                                    float(edited_rooms.loc[seg, column] or 0))
    for line in forecaster.LEDGER_LINES:
        target = forecaster._parse_month(edited_ledger.loc[line, forecaster.MONTH_COL], month)
        updated = inputs.upsert(updated, as_of, forecaster.TAB, forecaster.LEDGER_SECTION,
                                forecaster.ledger_key(target, line),
                                float(edited_ledger.loc[line, "Month End Forecast"] or 0))

    # Stays up while another hotel's save holds the file, until this one lands
    with st.spinner("Saving..."):
        error = loader.save_inputs(site_id, updated)
    if error:
        st.error(f"Could not save: {error}")
        return
    st.session_state["gme_saved"] = True
    st.rerun()


def _bad_months(rooms_frame, ledger_frame, choices: list) -> list:
    """A month typed by hand is refused rather than silently written to the
    month the picker happened to be showing."""
    seen = []
    for frame in (rooms_frame, ledger_frame):
        for value in frame[forecaster.MONTH_COL]:
            if str(value) not in choices and str(value) not in seen:
                seen.append(str(value))
    return seen


def reputation_key(site: str, field: str) -> str:
    """One set of figures per review site, so the sites do not overwrite
    each other."""
    return f"{site}|{field}"


def load_reputation(store, as_of, site: str) -> dict:
    return {f: inputs.get(store, as_of, TAB, SECTION_REP,
                          reputation_key(site, f), default="")
            for f in gm.REPUTATION_FIELDS}


def _reputation(store, site_id: str, as_of) -> None:
    """No PMS source for any of this; it is typed in and saved per site."""
    half, _ = st.columns(2)
    source = half.selectbox("Review site", REVIEW_SITES, key="gme_rep_site")
    current = load_reputation(store, as_of, source)
    with st.form("gme_rep_form", width="content"):
        entered = {}
        cols = st.columns(3)
        for i, field in enumerate(gm.REPUTATION_FIELDS):
            entered[field] = cols[i % 3].text_input(
                field, value=current[field], key=f"gme_rep_{i}")
        saved = st.form_submit_button("Save reputation", type="primary")
    _stamp(store, as_of, SECTION_REP)
    if not saved:
        return
    updated = store
    for field, value in entered.items():
        updated = inputs.upsert(updated, as_of, TAB, SECTION_REP,
                                reputation_key(source, field), value)
    with st.spinner("Saving..."):
        error = loader.save_inputs(site_id, updated)
    st.error(f"Could not save: {error}") if error else st.success("Saved.")



def load_grid(store, as_of, grid) -> "pd.DataFrame":
    """One stored line per grid, holding the typed cells as JSON."""
    return gm_grids.from_json(
        inputs.get(store, as_of, TAB, GRID_SECTION, grid.key, default=""), grid)


def grid_table(store, as_of, grid) -> "pd.DataFrame":
    """One grid as a report table: worked-out columns filled, a Total line if it has one."""
    frame = gm_grids.compute(grid, load_grid(store, as_of, grid), as_of)
    return gm_grids.for_display(grid, gm_grids.with_total(grid, frame))


def build_overview_table(bundle, as_of: date, dept_otb: dict = None) -> pd.DataFrame:
    """Rooms, F&B, MOD and the total, month to date plus the forward book.

    `dept_otb` carries what the reservation file has booked ahead for F&B and MOD.
    """
    dept_otb = dept_otb or {}
    src = gm.overview(bundle.actual_forecast, bundle.eod, bundle.monthly_budget,
                      as_of, bundle.segments, eod_segments=bundle.eod_segments)
    rows = ["Rooms Revenue", "Rooms Sold", "ARR", "Total F&B Revenue",
            "Total MOD Revenue", "Total Revenue"]
    cols = [gm.MTD, gm.OTB, gm.TOTAL, gm.BUDGET, gm.VARIANCE]
    out = src.loc[[r for r in rows if r in src.index], cols].rename(
        columns={gm.OTB: OTB_COLUMN},
        index={"Total F&B Revenue": "F&B Revenue",
               "Total MOD Revenue": "MOD Revenue"})
    # The ledger books nothing forward, so the reservation file supplies it.
    for row, key in (("F&B Revenue", "F&B"), ("MOD Revenue", "MOD")):
        if row in out.index:
            out.loc[row, OTB_COLUMN] = float(dept_otb.get(key) or 0.0)
    totalled = [r for r in out.index if r != "ARR"]
    out.loc[totalled, gm.TOTAL] = (out.loc[totalled, gm.MTD]
                                   + out.loc[totalled, OTB_COLUMN])
    if "Total Revenue" in out.index:
        parts = [r for r in ("Rooms Revenue", "F&B Revenue", "MOD Revenue")
                 if r in out.index]
        for column in (gm.MTD, OTB_COLUMN, gm.TOTAL):
            out.loc["Total Revenue", column] = out.loc[parts, column].sum()
    # A rate is never a sum: it is the money over the rooms it was earned on.
    if {"ARR", "Rooms Revenue", "Rooms Sold"} <= set(out.index):
        for column in (OTB_COLUMN, gm.TOTAL):
            sold = out.loc["Rooms Sold", column]
            out.loc["ARR", column] = (out.loc["Rooms Revenue", column] / sold
                                      if sold else pd.NA)
    out[gm.VARIANCE] = out[gm.TOTAL] - out[gm.BUDGET]
    return out


def build_week_table(bundle, as_of: date) -> pd.DataFrame:
    """Daily occupancy and ARR for the last seven days, plus the week average."""
    lo, hi = gm.week_range(as_of)
    from dashboard.core import metrics
    rows = []
    for i in range(7):
        day = lo + pd.Timedelta(days=i).to_pytimedelta()
        available = metrics.rooms_available(bundle.availability, day, day)
        t = metrics.totals(bundle.actual_forecast, gm._day_snapshot(day, as_of), day, day,
                           segments=bundle.segments)
        rows.append({"Date": day.strftime("%a %d %b"),
                     "Occupancy (%)": metrics.occupancy(t.rooms, available),
                     "ARR": metrics.arr(t.revenue, t.rooms)})
    week_avail = metrics.rooms_available(bundle.availability, lo, hi)
    # Summed from the days above, so the average uses the same snapshot per day.
    sold = sum(metrics.totals(bundle.actual_forecast, gm._day_snapshot(d, as_of), d, d,
                              segments=bundle.segments).rooms
               for d in (lo + pd.Timedelta(days=i).to_pytimedelta() for i in range(7)))
    earned = sum(metrics.totals(bundle.actual_forecast, gm._day_snapshot(d, as_of), d, d,
                                segments=bundle.segments).revenue
                 for d in (lo + pd.Timedelta(days=i).to_pytimedelta() for i in range(7)))
    rows.append({"Date": "Week Average",
                 "Occupancy (%)": metrics.occupancy(sold, week_avail),
                 "ARR": metrics.arr(earned, sold)})
    return pd.DataFrame(rows).set_index("Date")


def build_pickup_table(bundle, as_of: date, week: bool = True) -> pd.DataFrame:
    """Month-to-date movement, with the last seven days' own movement beneath it."""
    weekly = gm.weekly_pickup(bundle.actual_forecast, as_of, bundle.segments)
    rooms = gm.weekly_pickup(bundle.actual_forecast, as_of, bundle.segments,
                             measure="room_sold")
    order = ["Pickup", "Cancellations", "Net Pickup", "CXL (%) of Pickup"]
    out = pd.DataFrame(
        {"Rooms Revenue": [weekly.loc[("TOTAL", m), "MTD"] for m in order],
         "Rooms Sold": [rooms.loc[("TOTAL", m), "MTD"] for m in order]},
        index=[f"MTD {m}" for m in order],
    )
    if not week:
        return out

    w_rev = gm.week_pickup_by_segment(bundle.actual_forecast, as_of, bundle.segments,
                                      measure="revenue_net")
    w_rms = gm.week_pickup_by_segment(bundle.actual_forecast, as_of, bundle.segments,
                                      measure="room_sold")
    for label, movement in zip(WEEK_ROWS, ["Pickup", "CXL", "Net Pickup"]):
        out.loc[label] = [w_rev.loc[("TOTAL", movement), gm.WEEK_TOTAL],
                          w_rms.loc[("TOTAL", movement), gm.WEEK_TOTAL]]
    # The week first, then the month, so the two blocks read apart.
    return out.loc[[r for r in PICKUP_ORDER if r in out.index]]


def department_forecast(rooms_forecast: float, rooms_budget: float, ledger: dict,
                        bud: pd.DataFrame, month: date,
                        eod_segments: pd.DataFrame = None) -> pd.DataFrame:
    """Rooms, F&B, MOD and Spa, all read from what was already entered or budgeted.

    Nothing is typed here: the forecast comes from the entry tables above and the budget
    from monthly_budget.csv, so the two can never disagree.
    """
    from dashboard.core import metrics

    values = {"Rooms": float(rooms_forecast or 0.0)}
    budgets = {"Rooms": float(rooms_budget or 0.0)}
    for dept, lines in DEPT_LINES.items():
        values[dept] = sum(float(ledger.get(l) or 0.0) for l in lines)
        budgets[dept] = sum(
            float(metrics.budget_month(bud, month, "monthly_budget", segment=row) or 0.0)
            for row in DEPT_BUDGET_ROWS.get(dept, []))
        budgets[dept] += gm.budget_for_majors(bud, eod_segments, month,
                                              DEPT_BUDGET_MAJORS.get(dept, ()))

    out = pd.DataFrame({"Forecast": [values[d] for d in DEPARTMENTS],
                        "Budget": [budgets[d] for d in DEPARTMENTS]},
                       index=DEPARTMENTS)
    out["Variance"] = out["Forecast"] - out["Budget"]
    out.loc["Total"] = out.sum()
    return out


def download_name(hotel: str, as_of: date) -> str:
    """The file the GM saves, named for the hotel and the week it covers."""
    return f"GM Weekly Report - {hotel} - {as_of:%Y-%m-%d}.xlsx"


@st.cache_data(ttl=600, show_spinner="Building the template ...")
def _workbook(title: str, overview, forecasts, week, pickup, as_of: date) -> bytes:
    """Cached: the template is 2 MB and the page rebuilds on every click."""
    return gm_excel.build_workbook(title, overview, forecasts, week, pickup, as_of)


def render(bundle, sel) -> None:
    as_of = sel.as_of
    month = periods.month_start(as_of)
    title = (f"GM's Weekly Report for {bundle.hotel_name} for Week Ending "
             f"{as_of:%d %B %Y}")
    tables.section("GM Email", ("Please complete the month-end forecast below. "
                                "Then download the template and write your "
                                "commentary in it.",))

    store = loader.load_inputs(bundle.site_id)

    # ---- the input block ----
    st.markdown("##### 1 · End Month Forecast Entry")
    _entry_section(store, bundle.site_id, as_of, bundle.segments)

    if SHOW_REPUTATION:
        st.markdown("##### 2 · Online Reputation")
        _reputation(store, bundle.site_id, as_of)

    # ---- the report itself, read only ----
    st.divider()

    entries = forecaster.load_entries(store, as_of, bundle.segments, month)
    ledger = forecaster.load_ledger(store, as_of, month)
    rooms_fc = sum(float(e.get("rooms") or 0) * float(e.get("arr") or 0)
                   for e in entries.values())

    from dashboard.core import metrics
    rooms_bud = sum(metrics.budget_month(bundle.monthly_budget, month,
                                         "monthly_budget_accom", segment=s)
                    for s in bundle.segments)

    fc = department_forecast(rooms_fc, rooms_bud, ledger, bundle.monthly_budget, month,
                             bundle.eod_segments)
    # sel.site_id, not bundle's: the Reservations tab reads on that key, so this
    # second caller is served from the cache rather than reading the file again.
    bookings = loader.read_reservations(sel.group_id, sel.site_id,
                                        loader.reservation_years(as_of))
    otb = {"F&B": reservations.forward_revenue(bookings, as_of, "fnb_revenue"),
           "MOD": reservations.forward_revenue(bookings, as_of, "mod_revenue")}
    overview = build_overview_table(bundle, as_of, otb)
    week = build_week_table(bundle, as_of)
    pick = build_pickup_table(bundle, as_of)

    st.markdown(f"**{PREVIEW_NOTE}**")
    try:
        data = _workbook(title, overview, fc, week, pick, as_of)
    except gm_excel.TemplateMissing as missing:
        st.warning(str(missing))
    else:
        st.download_button(DOWNLOAD_LABEL, data, type="primary",
                           file_name=download_name(bundle.hotel_name, as_of),
                           mime=XLSX_MIME)
    st.markdown(f"**{title}**")

    def commentary(key: str, heading: str, was: str = "") -> None:
        """What was saved, shown and not editable. New comments go in the workbook."""
        saved = inputs.get(store, as_of, TAB, COMMENTARY, key, default="")
        if not saved and was:
            saved = inputs.get(store, as_of, TAB, COMMENTARY, was, default="")
        st.caption(f"{heading} Commentary")
        st.markdown(COMMENT_BOX.format(text=html_escape(saved) or "&nbsp;"),
                    unsafe_allow_html=True)


    st.markdown("##### 1 · Top Line Overview")
    tables.show_html(overview, formats={c: "money" for c in overview.columns},
                     variance=[gm.VARIANCE], int_rows=["Rooms Sold"],
                     border_before=list(OVERVIEW_BORDERS),
                     border_rows=list(OVERVIEW_ROW_BORDERS),
                     key_rows=[], total_rows=["Total Revenue"])
    commentary("1", "Top Line Overview")

    st.markdown("##### 2 · Month-End Forecasts")
    st.caption("These figures are taken from the entry tables above and from the "
           "monthly budget file.")
    tables.show_html(fc, formats={c: "money" for c in fc.columns},
                     variance=["Variance"], border_before=list(FORECAST_BORDERS))
    commentary("2", "Month-End Forecasts")

    st.markdown("##### 3 · This Week's Performance")
    tables.show_html(week, formats={"Occupancy (%)": "pct", "ARR": "money"})
    commentary("3", "This Week's Performance")

    st.markdown("##### 4 · Pickup & Cancellations")
    tables.show_html(pick, formats={c: "money" for c in pick.columns},
                     row_formats={"MTD CXL (%) of Pickup": "pct0"},
                     # Every row, not a guess from the label: Cancellations matched
                     # neither word and so lost its red.
                     signed_rows=list(pick.index),
                     border_rows=list(PICKUP_BORDERS))
    commentary("4", "Pickup & Cancellations")

    for grid in gm_grids.GRIDS:
        st.markdown(f"##### {grid.number} · {grid.title}")
        if grid.note:
            st.caption(grid.note)
        tables.show_html(grid_table(store, as_of, grid), default=None,
                         wrap=True)

    st.markdown(f"##### {AOB} · Other Issues & AOB")
    commentary(AOB, "Other Issues & AOB", was=AOB_WAS)
