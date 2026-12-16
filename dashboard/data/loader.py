"""Local CSV reads for the demo dashboard, cached so dropdown changes cost no disk reads.

The only module that touches demo_data/. Prepared frames are cached service-charge neutral;
the multiplier is applied afterwards, so the show_svc tick box never triggers a re-read.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

import config
from dashboard.core import access
from dashboard.core import reservations as res
from dashboard.core import site_config as sc
from dashboard.core import viewer_log
from dashboard.data import frames, inputs
from services import etl_status

TTL = 3600

CONFIG_NAMES = ("all_hotel", "market_segment", "eod_segment", "vat_config", "svc_config")

RES_KIND = "reservation"
# Wider than the other streams: the file is named by the year a booking was created,
# so one cancelled today may sit several years back.
RES_YEARS_BACK = 4

TRANS = config.paths["trans_dir"]
CONFIG_DIR = config.paths["config_dir"]
BUDGET_DIR = config.paths["budget_dir"]
INPUT_DIR = config.paths["input_dir"]
STATUS_DIR = config.paths["status_dir"]
ACCESS_NAME = "web_app_site_access.csv"
ACCESS_FILE = f"{CONFIG_DIR}/{ACCESS_NAME}"
LOG_FILE = f"{STATUS_DIR}/{viewer_log.FILE_NAME}"


def _read(path: str) -> pd.DataFrame:
    """One CSV from demo_data/. A missing file is an empty frame, as a missing year is normal."""
    file = Path(path)
    if not file.exists():
        return pd.DataFrame()
    return pd.read_csv(file)


@st.cache_data(ttl=TTL, show_spinner=False)
def read_csv(path: str) -> pd.DataFrame:
    """One cached CSV read. Unreadable files come back empty rather than raising."""
    try:
        return _read(path)
    except Exception as exc:  # noqa: BLE001 - a broken optional file must not kill the app
        st.warning(f"Could not read {path}: {exc}")
        return pd.DataFrame()


ACCESS_TTL = 60
INPUT_TTL = 60
ACCESS_ERROR = "access_list_error"


@st.cache_data(ttl=ACCESS_TTL, show_spinner=False)
def _access_list_cached() -> tuple:
    try:
        return _read(ACCESS_FILE), ""
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def read_access_list() -> pd.DataFrame:
    """Who is on the access list. The demo has no sign-in; the Admin tab still manages it."""
    table, problem = _access_list_cached()
    try:
        st.session_state[ACCESS_ERROR] = problem
    except Exception:  # noqa: BLE001 - no session outside a running app
        pass
    return table


def save_access_list(df: pd.DataFrame) -> Optional[str]:
    """Write the access list back. An error message on failure, None on success."""
    try:
        Path(CONFIG_DIR).mkdir(parents=True, exist_ok=True)
        Path(ACCESS_FILE).write_bytes(access.to_csv_bytes(df))
    except Exception as exc:  # noqa: BLE001 - reported to the admin, not raised
        return str(exc)
    forget_access_list()
    return None


def access_error() -> str:
    """The last read failure, for the page that has to explain itself."""
    try:
        return str(st.session_state.get(ACCESS_ERROR, "") or "")
    except Exception:  # noqa: BLE001
        return ""


def forget_access_list() -> None:
    """Drop the cached copy, so the next read is the file just written."""
    try:
        _access_list_cached.clear()
    except Exception:  # noqa: BLE001 - clearing a cache is never worth an error page
        pass


@st.cache_data(ttl=300, show_spinner=False)
def read_sign_in_log() -> pd.DataFrame:
    """The sample sign-in log shown on the Admin tab."""
    try:
        return viewer_log.normalise(_read(LOG_FILE))
    except Exception:  # noqa: BLE001
        return viewer_log.blank()


@st.cache_data(ttl=300, show_spinner=False)
def read_etl_status() -> pd.DataFrame:
    """The sample pipeline status file shown on the Admin tab."""
    path = f"{STATUS_DIR}/{etl_status.FILE_NAME}"
    try:
        raw = _read(path)
    except Exception as exc:  # noqa: BLE001 - a broken file must not kill the app
        st.warning(f"Could not read {path}: {exc}")
        raw = pd.DataFrame()
    return etl_status.normalise(raw)


@st.cache_data(ttl=TTL, show_spinner=False)
def read_many(paths: tuple) -> dict:
    """Several CSVs keyed by path; a missing file is an empty frame."""
    return {p: read_csv(p) for p in paths}


@st.cache_data(ttl=TTL, show_spinner=False)
def read_trans(group_id: str, site_id: str, kind: str, years: tuple[int, ...]) -> pd.DataFrame:
    """Concatenate one table across years, e.g. kind='actual forecast'."""
    paths = tuple(f"{TRANS}/{group_id}/{site_id}/{site_id} {kind} {year}.csv"
                  for year in years)
    got = read_many(paths)
    parts = [got[p] for p in paths if p in got and not got[p].empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


@st.cache_data(ttl=TTL, show_spinner=False)
def load_configs() -> dict:
    paths = tuple(f"{CONFIG_DIR}/{name}.csv" for name in CONFIG_NAMES)
    got = read_many(paths)
    return {name: got.get(path, pd.DataFrame())
            for name, path in zip(CONFIG_NAMES, paths)}


@st.cache_data(ttl=TTL, show_spinner=False)
def _prepared_af(group_id: str, site_id: str, years: tuple) -> pd.DataFrame:
    cfgs = load_configs()
    raw = read_trans(group_id, site_id, "actual forecast", years)
    return frames.prepare_actual_forecast(raw, cfgs["market_segment"], site_id)


@st.cache_data(ttl=TTL, show_spinner=False)
def _prepared_av(group_id: str, site_id: str, years: tuple) -> pd.DataFrame:
    return frames.prepare_availability(read_trans(group_id, site_id, "availability", years),
                                       site_id)


@st.cache_data(ttl=TTL, show_spinner=False)
def _prepared_eod(group_id: str, site_id: str, years: tuple) -> pd.DataFrame:
    cfgs = load_configs()
    return frames.prepare_eod(read_trans(group_id, site_id, "eod", years),
                              cfgs["eod_segment"], site_id)


@st.cache_data(ttl=TTL, show_spinner=False)
def _prepared_budget(site_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = (f"{BUDGET_DIR}/_monthly_budget.csv", f"{BUDGET_DIR}/_daily_budget.csv")
    got = read_many(paths)
    monthly = frames.prepare_monthly_budget(got.get(paths[0], pd.DataFrame()), site_id)
    daily = frames.prepare_daily_budget(got.get(paths[1], pd.DataFrame()), site_id)
    return monthly, daily


@st.cache_data(ttl=TTL, show_spinner=False)
def _diagnostics(group_id: str, site_id: str, years: tuple) -> tuple[list, list]:
    cfgs = load_configs()
    return (
        frames.unmapped_market_segments(read_trans(group_id, site_id, "actual forecast", years),
                                        cfgs["market_segment"], site_id),
        frames.unmapped_eod_codes(read_trans(group_id, site_id, "eod", years),
                                  cfgs["eod_segment"], site_id),
    )


@dataclass
class Bundle:
    """Everything a tab render needs, for one site."""

    site_id: str
    group_id: str
    fy_start_month: int
    cfg: sc.SiteConfig
    segments: list
    actual_forecast: pd.DataFrame
    availability: pd.DataFrame
    eod: pd.DataFrame
    monthly_budget: pd.DataFrame
    daily_budget: pd.DataFrame
    all_hotel: pd.DataFrame
    unmapped_segments: list
    unmapped_eod_codes: list
    non_segments: list
    # Optional so a hand-built Bundle in a test need not supply it.
    eod_segments: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def hotel_name(self) -> str:
        if self.all_hotel is None or self.all_hotel.empty or "site_id" not in self.all_hotel:
            return self.site_id
        hit = self.all_hotel[self.all_hotel["site_id"] == self.site_id]
        return str(hit["hotel_name"].iloc[0]) if not hit.empty else self.site_id


def _site_eod_segments(eod_segment: pd.DataFrame, site_id: str) -> pd.DataFrame:
    """The segment-to-major map for one site."""
    if eod_segment is None or eod_segment.empty or "site_id" not in eod_segment:
        return pd.DataFrame(columns=["major_segment", "segment"])
    out = eod_segment[eod_segment["site_id"] == site_id].copy()
    # A trailing space here broke every budget lookup that joins on the name.
    for column in ("segment", "major_segment"):
        if column in out:
            out[column] = out[column].astype(str).str.strip()
    return out


def years_for(as_of: date) -> tuple[int, ...]:
    """Last year for ST-LY, this year, and next year - the forward view runs 12 months
    ahead, so without next year the later months and their room stock read empty."""
    return (as_of.year - 1, as_of.year, as_of.year + 1)


LOAD_STEPS = ("Hotel settings", "Budget", "Bookings", "Availability",
              "End of day", "Data checks")


def _ticker(progress, total: int):
    """Counts the steps off for whoever is drawing the bar, and stays silent when
    nobody is watching."""
    done = 0

    def tick(label: str) -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total, label)

    return tick


def load(group_id: str, site_id: str, fy_start_month: int, as_of: date,
         *, show_svc: bool = False, show_vat: bool = True, progress=None) -> Bundle:
    """The reads happen one at a time so `progress` can report each one as it lands."""
    tick = _ticker(progress, len(LOAD_STEPS))
    cfgs = load_configs()
    cfg = sc.SiteConfig.build(site_id, cfgs["all_hotel"], cfgs["vat_config"],
                              cfgs["svc_config"], show_svc=show_svc, show_vat=show_vat)
    years = years_for(as_of)
    tick(LOAD_STEPS[0])
    monthly, daily = _prepared_budget(site_id)
    tick(LOAD_STEPS[1])
    booked = _prepared_af(group_id, site_id, years)
    tick(LOAD_STEPS[2])
    rooms = _prepared_av(group_id, site_id, years)
    tick(LOAD_STEPS[3])
    day_end = _prepared_eod(group_id, site_id, years)
    tick(LOAD_STEPS[4])
    unmapped_ms, unmapped_eod = _diagnostics(group_id, site_id, years)
    tick(LOAD_STEPS[5])

    return Bundle(
        site_id=site_id,
        group_id=group_id,
        fy_start_month=fy_start_month,
        cfg=cfg,
        segments=sc.segments(site_id, cfgs["market_segment"]),
        actual_forecast=frames.apply_svc(booked, cfg.svc_for_rev),
        availability=rooms,
        eod=day_end,
        monthly_budget=frames.apply_svc(monthly, cfg.svc_for_bg, "monthly_budget_accom"),
        daily_budget=frames.apply_svc(daily, cfg.svc_for_bg, "daily_budget_accom"),
        all_hotel=cfgs["all_hotel"],
        eod_segments=_site_eod_segments(cfgs["eod_segment"], site_id),
        unmapped_segments=unmapped_ms,
        unmapped_eod_codes=unmapped_eod,
        non_segments=sc.non_segment_labels(site_id, cfgs["market_segment"]),
    )


@st.cache_data(ttl=TTL, show_spinner=False)
def latest_as_of(group_id: str, site_id: str, years: tuple):
    """Newest as-of snapshot present in the booking data, or None."""
    af = _prepared_af(group_id, site_id, years)
    if af is None or af.empty:
        return None
    value = af["as_of"].max()
    return None if pd.isna(value) else value.date()


def reservation_years(as_of: date) -> tuple:
    """The year files the reservation views need, oldest first."""
    return tuple(range(as_of.year - RES_YEARS_BACK, as_of.year + 2))


@st.cache_data(ttl=TTL, show_spinner="Loading reservations ...")
def read_reservations(group_id: str, site_id: str, years: tuple) -> pd.DataFrame:
    """Latest-state bookings and blocks. Read when the Reservations tab draws, not
    on every page load, because the other nine tabs never touch it."""
    return res.prepare(read_trans(group_id, site_id, RES_KIND, years))


INPUT_FILE = f"{INPUT_DIR}/{inputs.ALL_FILE}"


@st.cache_data(ttl=INPUT_TTL, show_spinner=False)
def _shared_inputs() -> Optional[pd.DataFrame]:
    """Every hotel's typed-in forecasts; empty until the first save, None if unreadable."""
    try:
        file = Path(INPUT_FILE)
        if not file.exists():
            return inputs.normalise_all(None)
        return inputs.all_from_csv_bytes(file.read_bytes())
    except Exception:  # noqa: BLE001 - an unreadable file shows as empty, not an error page
        return None


def load_inputs(site_id: str) -> pd.DataFrame:
    """Cached briefly, and dropped on save, so typing never re-reads the file."""
    shared = _shared_inputs()
    if shared is None:
        return inputs.normalise(None)
    return inputs.site_rows(shared, site_id)


def forget_inputs() -> None:
    """Drop the cached copy, so the next read is the file just written."""
    try:
        _shared_inputs.clear()
    except Exception:  # noqa: BLE001 - clearing a cache is never worth an error page
        pass


def save_inputs(site_id: str, df: pd.DataFrame) -> Optional[str]:
    """Writes one hotel's rows into the shared file; other hotels' rows are kept as they are."""
    try:
        file = Path(INPUT_FILE)
        current = (inputs.all_from_csv_bytes(file.read_bytes()) if file.exists()
                   else inputs.normalise_all(None))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(inputs.all_to_csv_bytes(inputs.merge_site(current, site_id, df)))
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    forget_inputs()
    return None


def sites() -> list[tuple[str, str, int]]:
    """(group_id, site_id, fiscal_year_start_month) from config."""
    return [tuple(t) for t in config.sites]
