"""The whole app, run headless against demo_data/: every section, every hotel, no errors."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
from dashboard.data import loader
from dashboard.ui import filters, tabbar

APP = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")
SECTIONS = tabbar.section_names(is_admin=True)
SITES = [site_id for _, site_id, _ in config.sites]


def _run(section: str, site: str = "") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    if site:
        # The site box holds objects AppTest cannot set, so the choice goes in up front.
        names = dict(zip(loader.load_configs()["all_hotel"]["site_id"],
                         loader.load_configs()["all_hotel"]["hotel_name"]))
        group, site_id, fy = next(t for t in config.sites if t[1] == site)
        at.session_state["flt_site"] = filters.SiteOption(group, site_id, fy, names[site_id])
    at.run()
    at.radio(key=tabbar.SECTION_KEY).set_value(section)
    at.run()
    return at


def _problems(at: AppTest) -> list:
    return [e.value for e in at.exception] + [e.value for e in at.error]


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_draws_without_an_error(section):
    at = _run(section)
    assert _problems(at) == []


@pytest.mark.parametrize("site", SITES)
def test_every_hotel_loads_on_dor_detail(site):
    at = _run("DOR Detail", site)
    assert at.selectbox(key="flt_site").value.site_id == site
    assert _problems(at) == []


def test_there_is_no_sign_in_page():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not any("Sign in" in b.label for b in at.button)
    assert at.radio(key=tabbar.SECTION_KEY).value == SECTIONS[0]


def test_the_demo_hotels_are_offered():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    labels = [str(o) for o in at.selectbox(key="flt_site").options]
    assert any("Fablestay" in label for label in labels)
