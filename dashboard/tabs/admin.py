"""Admin tab: what the ETL pipeline did on its last run, and what it skipped or failed.
Reachable only with role=Admin in web_app_site_access.csv; the tab is hidden otherwise."""

import pandas as pd
import streamlit as st

from dashboard.core import access
from dashboard.core import viewer_log
from dashboard.data import loader
from dashboard.ui import tables
from services import etl_status

PROBLEM_STATUSES = (etl_status.SKIPPED, etl_status.WARNING, etl_status.ERROR)
ALL_STATUSES = (etl_status.OK,) + PROBLEM_STATUSES
STEPS = ("extract", "clean", "transform")

ACCESS_NOTES = ("This table shows one row for each person. The hotels and the role "
                "are read directly from the access file, and the dates are read from "
                f"the sign-in record ({viewer_log.FILE_NAME}). A person is marked as "
                f"Dormant when they have not signed in for "
                f"{viewer_log.DORMANT_DAYS} days or more.",)

ACCESS_DETAIL = "Who has access"
MANAGE_DETAIL = "Add, change or remove people"
HOTEL_HELP = ("Select ALL to grant access to every hotel, or select one or more "
              "hotel codes to grant access to those hotels only. One row is stored "
              "for each hotel code.")
MANAGE_NOTES = ("Select a person to view their hotels and their role. You may type "
                "in the box to search. No change is made until you press Save "
                "changes or Add. A save affects only the person shown on screen, so "
                "the access of other people cannot be altered by mistake. The change "
                "takes effect for everyone within one minute.",
                f"Hotel: {HOTEL_HELP}")
SAVED_FLAG = "admin_access_saved"
ROLE_KEY = "admin_role_"
HOTELS_KEY = "admin_hotels_"
ADD_PREFIX = "admin_add_"
ADD_EMAIL_KEY = f"{ADD_PREFIX}email"
EDIT_FORM = "admin_edit_form"
ADD_FORM = "admin_add_form"
SAVE_LABEL = "Save changes"
ADD_LABEL = "Add"
PIPELINE_DETAIL = "Stream by stream"

STATUS_ORDER = (viewer_log.ACTIVE, viewer_log.DORMANT,
                viewer_log.NEVER_SIGNED_IN, viewer_log.NO_ACCESS)

NOTES = ("This table shows the most recent run only, with one row for each data "
         "stream. Records are kept for 30 days. SKIPPED means the hotel has no data "
         "for that stream, which is normal for a hotel that does not use it.",)


def summarise(df: pd.DataFrame) -> dict:
    """Counts for the most recent run only, keyed by status."""
    out = {"last_run": None, **{s: 0 for s in ALL_STATUSES}}
    if df is None or df.empty or "run_id" not in df:
        return out
    latest = df["run_id"].max()
    counts = df[df["run_id"] == latest]["status"].value_counts()
    out["last_run"] = latest
    for status in ALL_STATUSES:
        out[status] = int(counts.get(status, 0))
    return out


def filter_rows(df: pd.DataFrame, hotels: list, steps: list, statuses: list) -> pd.DataFrame:
    """An empty list means no filter on that column."""
    if df is None or df.empty:
        return df
    out = df
    for column, wanted in (("site_id", hotels), ("step", steps), ("status", statuses)):
        if wanted:
            out = out[out[column].isin(list(wanted))]
    return out.reset_index(drop=True)


LATEST_KEYS = ["step", "group_id", "site_id", "stream"]


def latest_run(df: pd.DataFrame) -> pd.DataFrame:
    """Only the newest run. The counts above the table describe that run, so the
    table has to show the same one or the two disagree."""
    if df is None or df.empty or "run_id" not in df:
        return df
    return df[df["run_id"] == df["run_id"].max()].reset_index(drop=True)


def latest_per_stream(df: pd.DataFrame) -> pd.DataFrame:
    """Within one run, one row per step, group, site and stream: the newest of each."""
    if df is None or df.empty:
        return df
    keys = [c for c in LATEST_KEYS if c in df.columns]
    if not keys or "run_at" not in df.columns:
        return df
    order = df.sort_values("run_at")
    return order.groupby(keys, dropna=False, as_index=False).tail(1).reset_index(drop=True)


def hotel_options(df: pd.DataFrame) -> list:
    """Blank site_id means a whole-run row; it is not a hotel anyone can pick."""
    if df is None or df.empty or "site_id" not in df:
        return []
    return sorted(s for s in df["site_id"].unique() if s)


def filter_access(table: pd.DataFrame, emails: list, statuses: list) -> pd.DataFrame:
    """An empty list means no filter on that column."""
    if table is None or table.empty:
        return table
    out = table
    for column, wanted in (("Email", emails), ("Status", statuses)):
        if wanted:
            out = out[out[column].isin(list(wanted))]
    return out.reset_index(drop=True)


def access_review() -> pd.DataFrame:
    """Everyone on the access list, plus anyone who has tried, longest absence first."""
    return viewer_log.review(loader.read_sign_in_log(), loader.read_access_list(),
                             [site_id for _, site_id, _ in loader.sites()])


def _draw_access_review() -> None:
    tables.section("Viewer access", ACCESS_NOTES)
    table = access_review()
    if table.empty:
        st.info("No one has been added to the access list yet, so no one is able to "
                "sign in.")
        return
    counts = table["Status"].value_counts()
    for col, label in zip(st.columns(len(STATUS_ORDER)), STATUS_ORDER):
        col.metric(label, int(counts.get(label, 0)))
    shown = table.copy()
    shown["Days since"] = shown["Days since"].map(
        lambda v: "" if v is None or pd.isna(v) else str(int(v)))
    # The counts answer the daily question; the list is only read when someone is chasing
    # a name, so it stays folded away.
    with st.expander(ACCESS_DETAIL, expanded=False):
        left, right = st.columns(2)
        emails = left.multiselect("Email", sorted(shown["Email"]),
                                  key="admin_access_emails")
        statuses = right.multiselect(
            "Status", [s for s in STATUS_ORDER if s in set(shown["Status"])],
            key="admin_access_statuses")
        picked = filter_access(shown, emails, statuses)
        st.caption(f"{len(picked)} of {len(shown)} people")
        st.dataframe(picked, width="stretch", hide_index=True)


def known_sites() -> list:
    return [site_id for _, site_id, _ in loader.sites()]


def _forget_row_widgets() -> None:
    """Drop the per-row values, so a saved change does not come back as still pending."""
    stale = [k for k in list(st.session_state)
             if str(k).startswith((ROLE_KEY, HOTELS_KEY, ADD_PREFIX))]
    for key in stale:
        try:
            del st.session_state[key]
        except Exception:  # noqa: BLE001 - tidying state is never worth an error page
            pass


def _save_access(table, summary: str = "") -> None:
    """Checked once more against the whole list, then written. A bad list never goes up."""
    wrong = access.problems(table, known_sites())
    if wrong:
        for line in wrong:
            st.error(line)
        return
    problem = loader.save_access_list(table)
    if problem:
        st.error(f"Could not save: {problem}")
        return
    st.session_state[SAVED_FLAG] = summary
    _forget_row_widgets()
    st.rerun()


def _edit_person(stored, email) -> None:
    """One person's hotels and role, behind a form: nothing reloads until Save."""
    with st.form(EDIT_FORM):
        left, right = st.columns([3, 2])
        picked = left.multiselect(
            "Hotels", [access.ALL_SITES, *known_sites()],
            default=access.hotels_for(stored, email), help=HOTEL_HELP,
            key=f"{HOTELS_KEY}{email}")
        role = right.selectbox(
            "Role", access.ROLES, index=access.role_index(access.role_for(stored, email)),
            key=f"{ROLE_KEY}{email}")
        st.caption("Removing every hotel will take this person off the list. ALL "
                   "already covers every hotel, so selecting further hotels "
                   "alongside it has no effect.")
        saved = st.form_submit_button(SAVE_LABEL, type="primary")
    if not saved:
        return
    after = access.set_person(stored, email, picked, role)
    pending = access.change_summary(stored, after)
    if not pending:
        st.info("Nothing to change.")
        return
    _save_access(after, pending)


def _add_person(stored) -> None:
    """One new person, behind a form: the checks run on Add, not on every keystroke."""
    sites = known_sites()
    st.caption("Add somebody new")
    with st.form(ADD_FORM):
        left, middle, right = st.columns([3, 3, 2])
        email = left.text_input("Email", key=ADD_EMAIL_KEY, label_visibility="collapsed",
                                placeholder="name@example.com")
        picked = middle.multiselect("Hotels", [access.ALL_SITES, *sites],
                                    key=f"{ADD_PREFIX}site", label_visibility="collapsed",
                                    placeholder="Hotels", help=HOTEL_HELP)
        role = right.selectbox("Role", access.ROLES, key=f"{ADD_PREFIX}role",
                               label_visibility="collapsed")
        added = st.form_submit_button(ADD_LABEL)
    if not added:
        return
    # One message at a time: a known address is sent upstairs before anything else
    # about the row is worth saying.
    known = access.already_there(stored, email)
    if known:
        st.warning(known)
        return
    wrong = access.add_problems(stored, email, picked, role, sites)
    if wrong:
        for line in wrong:
            st.error(line)
        return
    after = access.add_row(stored, email, picked, role)
    _save_access(after, access.change_summary(stored, after))


def _draw_manage_access() -> None:
    """One person at a time, so a long list cannot be edited by accident."""
    tables.section("Manage Access", MANAGE_NOTES)
    if SAVED_FLAG in st.session_state:
        done = st.session_state.pop(SAVED_FLAG)
        st.success(f"Access list saved: {done}." if done else "Access list saved.")
    stored = access.for_upload(loader.read_access_list())
    with st.expander(MANAGE_DETAIL, expanded=False):
        emails = access.people(stored)
        if not emails:
            st.info("No one has been added to the list yet. Please add the first person "
                    "below.")
        else:
            email = st.selectbox("Person", emails, key="admin_access_person")
            _edit_person(stored, email)
        st.divider()
        _add_person(stored)


def render(bundle, sel) -> None:
    _draw_access_review()
    _draw_manage_access()

    df = loader.read_etl_status()
    summary = summarise(df)

    tables.section("Pipeline status", NOTES)
    if summary["last_run"] is None:
        st.info("No data pipeline status has been recorded yet.")
        return

    # The metrics count the latest run; the table below spans the whole 30-day window.
    st.caption(f"Most recent run: {summary['last_run']}. The counts below cover "
               "that run only.")
    cols = st.columns(len(ALL_STATUSES))
    for col, status in zip(cols, ALL_STATUSES):
        col.metric(status, summary[status])

    # The filters live with the table: a filter is no use while its table is hidden.
    with st.expander(PIPELINE_DETAIL, expanded=False):
        problems_only = st.checkbox("Problems only", value=True, key="admin_problems_only")

        left, middle, right = st.columns(3)
        hotels = left.multiselect("Hotel", hotel_options(df), key="admin_hotels")
        steps = middle.multiselect("Step", [s for s in STEPS if s in set(df["step"])],
                                   key="admin_steps")
        picked_statuses = right.multiselect("Status", list(ALL_STATUSES), key="admin_statuses")
        # A keyed multiselect ignores `default` after the first render, so the toggle is
        # applied here instead: it fills in only when no status has been picked by hand.
        statuses = (list(PROBLEM_STATUSES)
                    if (problems_only and not picked_statuses) else picked_statuses)

        newest = latest_per_stream(latest_run(df))
        shown = filter_rows(newest, hotels, steps, statuses).sort_values("run_at",
                                                                        ascending=False)
        st.caption(f"{len(shown)} of {len(newest)} streams in run "
                   f"{summary['last_run']}, from {len(df)} rows kept")
        st.dataframe(shown, width="stretch", hide_index=True)
