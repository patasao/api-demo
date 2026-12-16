"""The three header controls. No sidebar, per the report brief."""

from dataclasses import dataclass
from datetime import date
from typing import NamedTuple, Optional

import pandas as pd
import streamlit as st

import config
from dashboard.core import periods
from dashboard.data import loader


class SiteOption(NamedTuple):
    group_id: str
    site_id: str
    fy_start_month: int
    label: str


@dataclass
class Selection:
    group_id: str
    site_id: str
    fy_start_month: int
    site_label: str
    as_of: date
    month: date
    show_svc: bool = False
    show_vat: bool = True


def latest_as_of(af: Optional[pd.DataFrame]):
    """Newest snapshot the pipeline has actually produced."""
    if af is None or af.empty or "as_of" not in af:
        return None
    value = af["as_of"].max()
    return None if pd.isna(value) else value.date()


def default_as_of(this_month: date, configured: date, latest=None) -> date:
    """The newest snapshot the data holds, not today - 1.

    Before the daily refresh, today - 1 has no data at all. `configured` is only a
    fallback for when the data is unreadable.
    """
    if latest is None:
        return configured
    return max(month_floor(this_month), latest)


def as_of_choices(this_month: date, configured: date, latest=None) -> list:
    """Selectable as-of dates: month start to the newest snapshot the data holds."""
    end = latest if latest is not None else configured
    return periods.as_of_options(this_month, max(month_floor(this_month), end))


def month_floor(d: date) -> date:
    return date(d.year, d.month, 1)


def is_stale(latest, configured: date) -> bool:
    return latest is not None and latest < configured


def _site_options(all_hotel: pd.DataFrame, allowed=None) -> list[SiteOption]:
    """Configured sites, labelled with hotel_name from all_hotel where available.
    `allowed` of None means no restriction; a list keeps only those site_ids."""
    names = {}
    if all_hotel is not None and not all_hotel.empty and "site_id" in all_hotel:
        names = dict(zip(all_hotel["site_id"], all_hotel["hotel_name"]))
    permitted = None if allowed is None else {str(s).upper() for s in allowed}
    out = []
    for group_id, site_id, fy in loader.sites():
        if permitted is not None and str(site_id).upper() not in permitted:
            continue
        out.append(SiteOption(group_id, site_id, fy, str(names.get(site_id, site_id))))
    return sorted(out, key=lambda o: o.label.casefold())


def month_picker(key: str, label: str = "Selected Month") -> date:
    """Each tab that works on a month owns its own picker, so they move independently."""
    this_month = config.this_month.date()
    months = periods.month_options(this_month)
    chosen = st.selectbox(label, months, format_func=lambda d: d.strftime("%b-%Y"),
                          key=key)
    return chosen or this_month


def render(allowed_sites=None) -> Selection:
    this_month = config.this_month.date()
    as_of_default = config.as_of_date.date()

    options = _site_options(loader.load_configs()["all_hotel"], allowed_sites)

    c1, c2, c4 = st.columns([3, 2, 1.4])

    with c1:
        site = st.selectbox("Site", options, format_func=lambda o: o.label, key="flt_site")

    newest = loader.latest_as_of(site.group_id, site.site_id, loader.years_for(as_of_default))
    default = default_as_of(this_month, as_of_default, newest)
    as_ofs = as_of_choices(this_month, as_of_default, newest)
    index = as_ofs.index(default) if default in as_ofs else max(0, len(as_ofs) - 1)

    with c2:
        as_of = st.selectbox(
            "Selected As of Date", as_ofs, index=index,
            format_func=lambda d: d.strftime("%d %b %Y"), key="flt_as_of",
        )
        if newest is not None:
            st.caption(f"Data loaded to {newest:%d %b}")
    with c4:
        st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        show_svc = st.checkbox("Show SVC", value=False, key="flt_show_svc",
                               help="Adds service charge to revenue on every tab "
                                    "except DOR Detail, which always applies its "
                                    "own rate for each category.")
        show_vat = st.checkbox("Show VAT", value=True, key="flt_show_vat",
                               help="Includes the tax lines on the DOR Detail tab.")
    return Selection(
        group_id=site.group_id,
        site_id=site.site_id,
        fy_start_month=site.fy_start_month,
        site_label=site.label,
        as_of=as_of or as_of_default,
        month=this_month,
        show_svc=bool(show_svc),
        show_vat=bool(show_vat),
    )
