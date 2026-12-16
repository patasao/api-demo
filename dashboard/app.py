"""Daily Operations Report demo dashboard. Run with: streamlit run dashboard/app.py"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.data import loader  # noqa: E402
from dashboard.tabs import (  # noqa: E402
    admin, cancellations, dor_detail, forecaster, gm_email,
    gm_weekly, market_segments, pickup, reservations, variance,
)
from dashboard.ui import auth, filters, tabbar, theme  # noqa: E402

RENDERERS = {
    "DOR Detail": dor_detail.render,
    "Variance": variance.render,
    "Pickup": pickup.render,
    "Market Segments": market_segments.render,
    "Cancellations": cancellations.render,
    "Reservations": reservations.render,
    "Forecaster": forecaster.render,
    "GMWeekly": gm_weekly.render,
    "GMEmail": gm_email.render,
    "Admin": admin.render,
}


def load_bundle(sel):
    """The reads, with no bar of their own: the turning circle above covers the wait."""
    return loader.load(sel.group_id, sel.site_id, sel.fy_start_month, sel.as_of,
                       show_svc=sel.show_svc, show_vat=sel.show_vat)


def main() -> None:
    st.set_page_config(page_title="Fablestay Hotels — DOR Dashboard (Demo)", layout="wide",
                       initial_sidebar_state="collapsed")
    theme.apply()

    # The demo has no sign-in: every visitor is a demo admin.
    who = auth.gate([site_id for _, site_id, _ in loader.sites()])
    if who is None:
        return

    # The header needs the hotel name, which is only known after loading. Reserve the slot
    # first so it still renders above the filter row.
    top = st.container()
    sel = filters.render(who.site_ids)

    # One section, not ten: a tab strip builds every body on every change, which is
    # where the minute went.
    chosen = tabbar.pick(who.is_admin)

    # Under the tabs, where the reader is already looking, and still written before
    # anything slow: the whole wait is covered, not just the file read.
    banner = st.empty()
    banner.markdown(theme.loading_banner(), unsafe_allow_html=True)
    bundle = load_bundle(sel)
    banner.markdown(theme.building_banner(bundle.hotel_name), unsafe_allow_html=True)
    with top:
        head, badge = st.columns([6, 3], vertical_alignment="top")
        with head:
            theme.header(bundle.hotel_name)
        with badge:
            auth.signed_in_badge(who)
    newest = filters.latest_as_of(bundle.actual_forecast)
    if newest is not None and sel.as_of > newest:
        st.warning(
            f"No bookings have been loaded for {sel.as_of:%d %B %Y}. The data "
            f"available ends on {newest:%d %B %Y}, so the on-the-books figures "
            "below will show zero."
        )

    if bundle.cfg.is_fallback:
        st.warning(f"`{sel.site_id}` has not been found in the hotel list, so its "
                   "country and VAT rate are unknown.")
    elif bundle.cfg.is_vat_missing:
        st.warning(
            f"There is no VAT setting for {bundle.cfg.country}"
            f"{' (long stay)' if bundle.cfg.is_long_stay else ''}, so VAT is "
            "treated as zero. Please add the entry to "
            "demo_data/config/vat_config.csv."
        )

    tabbar.draw(chosen, RENDERERS[chosen], bundle, sel)
    banner.empty()


main()
