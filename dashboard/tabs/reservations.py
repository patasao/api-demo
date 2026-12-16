"""Reservations tab: what was booked today, what fell away, groups, and who books."""

import streamlit as st

from dashboard.core import periods
from dashboard.core import reservations as res
from dashboard.data import loader
from dashboard.ui import tables

TAB = "reservations"
NEW, CANCEL, GROUPS, COMPANY = (
    "Daily New Reservation", "Cancellations", "Group Status", "Company Details")
VIEWS = (NEW, CANCEL, GROUPS, COMPANY)

STATE_NOTE = ("Each row shows the value of the booking today, not its value on the "
              "day it was made.")
VALUE_NOTE = ("Reservation value is the net amount. It excludes VAT and other "
              "taxes.")
NOTES = (STATE_NOTE, VALUE_NOTE)
NOTE_HEAD = "Note:"
STATUS_KEY = "res_block_status"
BOOKING_STATUS_KEY = "res_booking_status"

VIEW_NOTES = {
    NEW: "Rooms booked on the selected date. This includes rooms added to a group "
         "on that date, which are shown with a group name. Cancelled bookings are "
         "excluded.",
    CANCEL: "Rooms cancelled on the selected date. Group rooms are included.",
    GROUPS: "All group blocks and the bookings taken from them, listed by arrival "
            "month.",
    COMPANY: "Active bookings, grouped by booking channel and travel agent. A "
             "booking that has both is listed as channel/agent and is counted once. "
             "A stay that crosses the end of a month is divided by night. For "
             "example, a stay from 28 November to 3 December counts 3 nights in "
             "November and 2 nights in December.",
}

MONTHS_SHOWN = 12


def load(sel):
    return loader.read_reservations(sel.group_id, sel.site_id,
                                    loader.reservation_years(sel.as_of))


def month_choices(as_of) -> list:
    """A rolling year: the as-of month and the eleven after it."""
    return periods.month_options(periods.month_start(as_of), MONTHS_SHOWN)


def notes_text() -> str:
    """The standing notes, numbered under one heading."""
    lines = [f"{i}. {note}" for i, note in enumerate(NOTES, 1)]
    return "  \n".join([NOTE_HEAD, *lines])


def _group_pickers(data, sel):
    """The month and the two statuses, side by side above the group table."""
    left, middle, right = st.columns(3)
    with left:
        months = month_choices(sel.as_of)
        month = st.selectbox("Arrival month", months,
                             index=months.index(periods.month_start(sel.as_of)),
                             format_func=lambda m: f"{m:%B %Y}", key="res_month")
    with middle:
        # Nothing picked means every status, so the list needs no "All" of its own.
        status = st.multiselect("Block status", res.block_statuses(data),
                                key=STATUS_KEY,
                                placeholder="All block statuses")
    with right:
        booking = st.multiselect("Booking status", res.booking_statuses(data),
                                 key=BOOKING_STATUS_KEY,
                                 placeholder="All booking statuses")
    return month, status, booking


def _preamble(view: str) -> None:
    """What this view holds, then the notes that hold for all of them."""
    st.caption(VIEW_NOTES[view])
    st.caption(notes_text())


def _draw_company(data, sel) -> None:
    table = res.company_months(data, sel.fy_start_month, sel.as_of)
    if table.empty:
        st.info("No data for this selection.")
        return
    st.caption(f"{len(table.index.get_level_values(0).unique()) - 1} companies, "
               "in name order, with a total at the bottom.")
    tables.show_html(table, default=0.0, int_rows=res.night_rows(table),
                     group_lines=True)


def _draw_rows(frame, note: str, total: bool = False) -> None:
    st.caption(note)
    shown = res.for_display(frame)
    tables.show_html(res.with_total(shown) if total else shown,
                     default=None, wrap=True, formats=res.COLUMN_FORMATS)


def render(bundle, sel) -> None:
    view = st.radio("View", VIEWS, key="res_view", horizontal=True)
    data = load(sel)
    month, status, booking = (_group_pickers(data, sel) if view == GROUPS
                              else (None, [], []))
    _preamble(view)

    if view == NEW:
        shown = res.new_on(data, sel.as_of)
        _draw_rows(shown, f"{len(shown)} booking(s) made on {sel.as_of:%d %B %Y}",
                   total=True)
    elif view == CANCEL:
        shown = res.cancelled_on(data, sel.as_of)
        _draw_rows(shown, f"{len(shown)} cancellation(s) on {sel.as_of:%d %B %Y}",
                   total=True)
    elif view == GROUPS:
        shown = res.with_booking_statuses(
            res.with_statuses(res.group_month(data, month), status), booking)
        _draw_rows(shown, f"{res.group_count(shown)} group(s) arriving in "
                          f"{month:%B %Y}")
    else:
        _draw_company(data, sel)
