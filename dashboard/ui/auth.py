"""Demo access: no sign-in page. Every visitor is a demo admin who sees every hotel."""

import streamlit as st

from dashboard.core import access
from dashboard.ui import theme

DEMO_EMAIL = "demo.admin@example.com"

BADGE_KEY = "auth_badge"
ACCOUNT_LABEL = "Demo mode"

BADGE_CSS = f"""
<style>
  /* Streamlit stacks a container's items in a column, so align-items is the sideways axis */
  .st-key-{BADGE_KEY} {{
      display: flex;
      align-items: flex-end !important;
      justify-content: flex-start;
      gap: 0 !important;
      background-color: {theme.NEUTRAL_WHITE};
  }}
  .st-key-{BADGE_KEY} button {{ white-space: nowrap; }}
</style>
"""


def demo_principal(known_sites) -> access.Principal:
    """The one visitor the demo has: every hotel, and the Admin tab."""
    return access.Principal(DEMO_EMAIL, tuple(known_sites), True, True)


def gate(known_sites) -> access.Principal:
    """Kept under the production name, so app.py reads the same with or without sign-in."""
    return demo_principal(known_sites)


def signed_in_badge(who: access.Principal) -> None:
    """The top-right note that says this is a demo built on made-up data."""
    with st.container(key=BADGE_KEY):
        st.markdown(BADGE_CSS, unsafe_allow_html=True)
        with st.popover(ACCOUNT_LABEL):
            st.caption("Every hotel, booking and figure here is made up. "
                       "Saved changes are written to the local demo_data/ folder.")
