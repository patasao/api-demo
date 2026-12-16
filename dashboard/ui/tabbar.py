"""One section drawn at a time, so a change rebuilds one table set instead of ten."""

import traceback

import streamlit as st

from dashboard.ui import theme

# Dashboard and Group Status are parked until they have something to show.
BASE_SECTIONS = [
    "DOR Detail", "Variance", "Pickup", "Market Segments", "Cancellations",
    "Reservations", "Forecaster", "GMWeekly", "GMEmail",
]
ADMIN_SECTION = "Admin"
SECTION_KEY = "app_section"
SECTION_LABEL = "Report section"


def section_names(is_admin: bool) -> list:
    """A viewer is offered no Admin section, so there is nothing to pick."""
    return [*BASE_SECTIONS, ADMIN_SECTION] if is_admin else list(BASE_SECTIONS)


def pick(is_admin: bool) -> str:
    """A tab strip, drawn from a radio so one body is built instead of ten."""
    names = section_names(is_admin)
    st.markdown(theme.TAB_CSS, unsafe_allow_html=True)
    return st.radio(SECTION_LABEL, names, key=SECTION_KEY, horizontal=True,
                    label_visibility="collapsed") or names[0]


@st.fragment
def draw(name: str, renderer, bundle, sel) -> None:
    """One section's body. A widget in here reruns this fragment, not the whole page."""
    try:
        renderer(bundle, sel)
    except Exception as exc:  # noqa: BLE001 - shown in the section, never raised
        st.error(f"The {name} section could not be displayed. "
                 f"{type(exc).__name__}: {exc}")
        with st.expander("Details"):
            st.code(traceback.format_exc(), language=None)
