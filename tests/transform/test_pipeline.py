"""api_transform_data.py: PMSTransform wiring, status rows, empty streams, saves and small helpers."""

from datetime import datetime
import pandas as pd
import pytest
import io
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import datetime as dt
import numpy as np

import config
from process import api_transform_data as td
from process.api_transform_data import PMSTransform
from services import etl_status
from process.api_transform_data import Transform


# ---- glapi_wiring ----
# PMSTransform takes cleaned frames from outside, so main.py cleans exactly once.

GROUPS = [("FSLAKE", "FSLAKE", 1), ("FSH", "FSRIVER", 4)]


@pytest.fixture
def no_storage_wiring(monkeypatch):
    """PMSTransform.__init__ builds a file store; stub it out."""
    monkeypatch.setattr(td, "LocalStore", lambda *args, **kwargs: object())
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


@pytest.mark.usefixtures('no_storage_wiring')
def test_given_cleaned_df_it_never_constructs_clean(monkeypatch):
    def explode(*_a, **_k):
        raise AssertionError("Clean must not run when cleaned_df is supplied")

    monkeypatch.setattr(td, "Clean", explode)
    frames = {"FSH_FSRIVER_rooms": pd.DataFrame([{"x": 1}])}

    api = PMSTransform(GROUPS, cleaned_df=frames)

    assert api.cleaned_df is frames
    assert api.group_ids == GROUPS


@pytest.mark.usefixtures('no_storage_wiring')
def test_without_cleaned_df_it_cleans_and_drops_skipped_hotels(monkeypatch):
    class FakeClean:
        def __init__(self, group_ids):
            self.group_ids = group_ids
            self.skipped_sites = [("FSLAKE", "FSLAKE")]

        def all(self):
            return {"FSH_FSRIVER_rooms": pd.DataFrame()}

    monkeypatch.setattr(td, "Clean", FakeClean)

    api = PMSTransform(GROUPS)

    assert api.group_ids == [("FSH", "FSRIVER", 4)]
    assert "FSH_FSRIVER_rooms" in api.cleaned_df


@pytest.mark.usefixtures('no_storage_wiring')
def test_an_empty_cleaned_df_dict_is_still_honoured(monkeypatch):
    """{} is a legitimate value and must not fall through to cleaning."""
    def explode(*_a, **_k):
        raise AssertionError("Clean must not run when cleaned_df is supplied")

    monkeypatch.setattr(td, "Clean", explode)

    api = PMSTransform(GROUPS, cleaned_df={})

    assert api.cleaned_df == {}


@pytest.mark.usefixtures('no_storage_wiring')
def test_an_empty_group_list_stays_empty(monkeypatch):
    """Every hotel skipped means main.py passes []; falling back to every site against an
    empty cleaned_df would raise KeyError on every single one."""
    def explode(*_a, **_k):
        raise AssertionError("Clean must not run when cleaned_df is supplied")

    monkeypatch.setattr(td, "Clean", explode)

    api = PMSTransform([], cleaned_df={})

    assert api.group_ids == []


@pytest.mark.usefixtures('no_storage_wiring')
def test_omitting_group_ids_still_falls_back_to_the_config(monkeypatch):
    monkeypatch.setattr(td, "Clean", lambda *_a, **_k: None)

    api = PMSTransform(cleaned_df={})

    assert api.group_ids == config.pms['sites']


# ---- transform_status_rows ----
# Every transform ERROR row must name the hotel it came from, and a partly-done
# hotel must say how much was done. An unattributed row hides behind the Admin filters.

GROUP_STATUS, SITE_STATUS = "FSLAKE", "FSLAKE"


@pytest.fixture
def clean_buffer_status():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


def _glapi_status(years=(2026,), eod_ok=lambda year: True):
    """A PMSTransform with every unit of work stubbed, so only the status wiring is under test."""
    g = object.__new__(PMSTransform)
    g.sp = type("SP", (), {"drive_id": "d"})()
    g.group_ids = [(GROUP_STATUS, SITE_STATUS, 1)]
    g.years = list(years)
    g.cleaned_df = {}          # __init__ is skipped here, and transform releases per site
    g.maintenance = lambda group_id, site_id: "anf_roos"
    g.rooms = lambda group_id, site_id: 10
    g.fintrans = lambda group_id, site_id, year: ("eod", "a_rev")
    g.blockdays = lambda group_id, site_id, year: "f_block"
    g.roompicks = lambda group_id, site_id, f_block, year: ("rmsold", "sleepers", "f_rev")
    g.process_availability = lambda *a: True
    g.process_eod = lambda group_id, site_id, eod, year: eod_ok(year)
    g.process_actual_forecast = lambda *a: True
    g.process_reservation = lambda *a: True
    return g


def _rows(status):
    return [r for r in etl_status.rows() if r["status"] == status]


@pytest.mark.usefixtures('clean_buffer_status')
def test_a_clean_run_records_one_ok_row():
    assert _glapi_status().transform() is True

    oks = _rows(etl_status.OK)
    assert len(oks) == 1
    assert (oks[0]["group_id"], oks[0]["site_id"], oks[0]["step"]) == (GROUP_STATUS, SITE_STATUS, "transform")


@pytest.mark.usefixtures('clean_buffer_status')
def test_a_partly_done_hotel_says_how_many_years_failed():
    g = _glapi_status(years=(2025, 2026), eod_ok=lambda year: year != 2025)

    assert g.transform() is False

    skips = _rows(etl_status.SKIPPED)
    assert len(skips) == 1
    assert skips[0]["message"] == "1 of 2 years failed"


@pytest.mark.usefixtures('clean_buffer_status')
def test_a_failure_before_the_year_loop_still_records_an_attributed_error():
    """maintenance and rooms run before any year, so an exception there used to skip
    the record() below it entirely."""
    g = _glapi_status()

    def boom(group_id, site_id):
        raise RuntimeError("rooms unreadable")

    g.rooms = boom

    assert g.transform() is False

    errors = _rows(etl_status.ERROR)
    assert len(errors) == 1
    assert (errors[0]["group_id"], errors[0]["site_id"]) == (GROUP_STATUS, SITE_STATUS)
    assert errors[0]["step"] == "transform"


@pytest.mark.usefixtures('clean_buffer_status')
def test_an_unhandled_exception_row_names_the_hotel():
    """Anything escaping _process_site is logged by the futures loop, which must carry
    the same scope rather than writing a blank group and site."""
    g = _glapi_status()
    g.years = None  # `for year in None` raises outside every try in _process_site

    assert g.transform() is False

    errors = _rows(etl_status.ERROR)
    assert errors
    assert (errors[0]["group_id"], errors[0]["site_id"]) == (GROUP_STATUS, SITE_STATUS)
    assert errors[0]["step"] == "transform"


@pytest.mark.usefixtures('clean_buffer_status')
def test_the_status_message_never_carries_a_whole_traceback():
    g = _glapi_status()

    def boom(group_id, site_id, year):
        raise RuntimeError("fintrans blew up")

    g.fintrans = boom

    g.transform()

    errors = _rows(etl_status.ERROR)
    assert len(errors) == 1
    assert "Traceback" not in errors[0]["message"]
    assert len(errors[0]["message"]) <= etl_status.MAX_MESSAGE


# ---- transform_empty_streams ----
# A property with no group blocks or maintenance windows still transforms.

GROUP_EMPTY, SITE_EMPTY = "FSLAKE", "FSLAKE"
YEAR_EMPTY = config.this_year.year


def _glapi_empty(frames):
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames
    return g


def test_empty_blockdays_gives_an_empty_f_block_with_the_right_columns():
    g = _glapi_empty({f"{GROUP_EMPTY}_{SITE_EMPTY}_blockdays": pd.DataFrame(),
                f"{GROUP_EMPTY}_{SITE_EMPTY}_allotments": pd.DataFrame(),
                f"{GROUP_EMPTY}_{SITE_EMPTY}_statuscodes": pd.DataFrame()})

    f_block = g.blockdays(GROUP_EMPTY, SITE_EMPTY, YEAR_EMPTY)

    assert f_block.empty
    assert list(f_block.columns) == ["site_id", "year", "as_of", "stay_date", "market_segment",
                                     "rate_plan", "media_source", "allotment_ref",
                                     "room_sold", "revenue_net", "fnb_net", "mod_net"]


def test_empty_allotments_alone_also_short_circuits():
    g = _glapi_empty({f"{GROUP_EMPTY}_{SITE_EMPTY}_blockdays": pd.DataFrame([{"Id": 1}]),
                f"{GROUP_EMPTY}_{SITE_EMPTY}_allotments": pd.DataFrame(),
                f"{GROUP_EMPTY}_{SITE_EMPTY}_statuscodes": pd.DataFrame()})

    assert g.blockdays(GROUP_EMPTY, SITE_EMPTY, YEAR_EMPTY).empty


def test_an_empty_f_block_concatenates_without_raising():
    """f_block is only ever consumed by pd.concat, at lines 461 and 495."""
    rmsold = pd.DataFrame([{
        "site_id": SITE_EMPTY, "year": YEAR_EMPTY, "as_of": pd.Timestamp("2026-08-01"),
        "stay_date": pd.Timestamp("2026-09-01"), "market_segment": "GRP",
        "rate_plan": "RACK", "media_source": "WEB", "allotment_ref": None,
        "room_sold": 3, "revenue_net": 300.0,
    }])

    out = pd.concat([rmsold, td.empty_f_block()], ignore_index=True)

    assert len(out) == 1
    assert out["room_sold"].iloc[0] == 3


def test_empty_maintenance_gives_an_empty_anf_roos():
    g = _glapi_empty({f"{GROUP_EMPTY}_{SITE_EMPTY}_maintenance": pd.DataFrame()})

    anf_roos = g.maintenance(GROUP_EMPTY, SITE_EMPTY)

    assert anf_roos.empty
    assert list(anf_roos.columns) == ["site_id", "year", "stay_date"]


def test_an_empty_anf_roos_merges_without_a_dtype_error():
    """The real failure mode: object vs datetime64 on the merge key."""
    anf_avai = pd.DataFrame([{
        "site_id": SITE_EMPTY, "year": YEAR_EMPTY, "stay_date": pd.Timestamp("2026-09-01"),
        "room_sold": 10,
    }])

    out = anf_avai.merge(td.empty_anf_roos(), on=["site_id", "year", "stay_date"], how="left")

    assert len(out) == 1
    assert out["room_sold"].iloc[0] == 10


# ---- cleaned_df_release ----
# A standalone run cleans every hotel up front, so cleaned_df holds every site's
# raw frames for the whole transform. Each site's share has to go once it is done.

STREAMS = ("fintrans", "statuscodes", "roompicks", "blockdays",
           "allotments", "rooms", "maintenance")


@pytest.fixture
def clean_buffer_release():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


def _frames(*sites):
    return {f"{g}_{s}_{stream}": f"{g}_{s} {stream} frame"
            for g, s in sites for stream in STREAMS}


def _glapi_release(sites, cleaned_df, eod_ok=lambda year: True):
    """Every unit of work stubbed, so only the release of cleaned_df is under test."""
    g = object.__new__(PMSTransform)
    g.sp = type("SP", (), {"drive_id": "d"})()
    g.group_ids = [(group, site, 1) for group, site in sites]
    g.years = [2026]
    g.cleaned_df = cleaned_df
    g.maintenance = lambda group_id, site_id: "anf_roos"
    g.rooms = lambda group_id, site_id: 10
    g.fintrans = lambda group_id, site_id, year: ("eod", "a_rev")
    g.blockdays = lambda group_id, site_id, year: "f_block"
    g.roompicks = lambda group_id, site_id, f_block, year: ("rmsold", "sleepers", "f_rev")
    g.process_availability = lambda *a: True
    g.process_eod = lambda group_id, site_id, eod, year: eod_ok(year)
    g.process_actual_forecast = lambda *a: True
    g.process_reservation = lambda *a: True
    return g


@pytest.mark.usefixtures('clean_buffer_release')
def test_a_finished_site_leaves_no_frames_behind():
    cleaned = _frames(("FSLAKE", "FSLAKE"))
    g = _glapi_release([("FSLAKE", "FSLAKE")], cleaned)

    assert g.transform() is True

    assert cleaned == {}


@pytest.mark.usefixtures('clean_buffer_release')
def test_releasing_one_site_leaves_the_other_hotels_alone():
    """Sites run in parallel threads - one finishing must not strip a running one."""
    cleaned = _frames(("FSH", "FSRIVER"), ("FSH", "FSOLDTWN"))
    g = _glapi_release([("FSH", "FSRIVER")], cleaned)

    g.transform()

    assert sorted(cleaned) == sorted(f"FSH_FSOLDTWN_{stream}" for stream in STREAMS)


@pytest.mark.usefixtures('clean_buffer_release')
def test_a_failed_site_still_gives_its_frames_back():
    """The frames are dead weight either way, and a failing hotel is the worst
    moment to be holding an extra site's data."""
    cleaned = _frames(("FSLAKE", "FSLAKE"))
    g = _glapi_release([("FSLAKE", "FSLAKE")], cleaned, eod_ok=lambda year: False)

    assert g.transform() is False

    assert cleaned == {}


@pytest.mark.usefixtures('clean_buffer_release')
def test_a_site_with_no_frames_does_not_raise():
    """A site skipped by Clean never gets an entry - transform must not KeyError."""
    g = _glapi_release([("FSLAKE", "FSLAKE")], {})

    assert g.transform() is True


# ---- save_failures ----
# A lost save must fail its year; reporting success over a missing file hides it.

GROUP_TOKEN, SITE_TOKEN, YEAR_TOKEN = "FSH", "FSMILL", 2026


# --- 2. a lost save fails its year ---

def _api_with_upload(fails: bool):
    api = object.__new__(PMSTransform)

    class Sp:
        def upload_bytes(self, data, destination_path, file_name):
            if fails:
                raise OSError("disk full")
            return {"id": "ok"}

    api.sp = Sp()
    return api


def _frame() -> pd.DataFrame:
    return pd.DataFrame([{"year": YEAR_TOKEN, "site_id": SITE_TOKEN, "room_sold": 3}])


def test_a_successful_save_reports_true():
    assert _api_with_upload(fails=False)._save_grouped_csv(
        _frame(), "availability", GROUP_TOKEN, SITE_TOKEN, YEAR_TOKEN) is True


def test_a_failed_save_reports_false():
    """It used to log and return None, so the year still counted as a success."""
    assert _api_with_upload(fails=True)._save_grouped_csv(
        _frame(), "availability", GROUP_TOKEN, SITE_TOKEN, YEAR_TOKEN) is False


def test_a_year_with_nothing_to_save_is_not_a_failure():
    api = _api_with_upload(fails=False)
    assert api._save_grouped_csv(_frame(), "availability", GROUP_TOKEN, SITE_TOKEN, 1999) is True


def test_process_availability_fails_the_year_when_the_save_is_lost(monkeypatch):
    api = object.__new__(PMSTransform)
    monkeypatch.setattr(PMSTransform, "_save_grouped_csv", lambda *a, **k: False)

    result = api.process_actual_forecast(
        GROUP_TOKEN, SITE_TOKEN,
        pd.DataFrame([{"site_id": SITE_TOKEN, "year": YEAR_TOKEN, "as_of": "2026-06-01",
                       "stay_date": "2026-06-10", "market_segment": "FIT",
                       "rate_plan": "RACK", "room_sold": 2}]),
        pd.DataFrame(columns=["site_id", "year", "as_of", "stay_date",
                              "market_segment", "rate_plan", "revenue_net"]),
        pd.DataFrame(columns=["site_id", "year", "as_of", "stay_date",
                              "market_segment", "rate_plan", "revenue_net"]),
        YEAR_TOKEN)

    assert result is False


# ---- rooms_total_stock ----
# total_stock must be one number. Properties do not spell the bedroom group code alike -
# FSVALLEY says BEDROOM, others say BEDROOMS - and a no-match squeeze() yields NaN, not zero.

GROUP_STOCK, SITE_STOCK = "FSV", "FSVALLEY"


def _glapi_stock(rows: list) -> PMSTransform:
    api = object.__new__(PMSTransform)
    api.cleaned_df = {f"{GROUP_STOCK}_{SITE_STOCK}_rooms": pd.DataFrame(rows)}
    return api


def _row(site: str, code: str, stock: int) -> dict:
    return {"data.Details.SiteId": site, "data.Details.GroupCode": code,
            "total_stock": stock}


def test_the_plural_spelling_is_counted():
    assert _glapi_stock([_row(SITE_STOCK, "BEDROOMS", 76)]).rooms(GROUP_STOCK, SITE_STOCK) == 76


def test_the_singular_spelling_is_counted():
    """FSVALLEY's real data: BEDROOM, not BEDROOMS. This is the reported failure."""
    assert _glapi_stock([_row(SITE_STOCK, "BEDROOM", 76),
                   _row(SITE_STOCK, "FUNCTIONS", 10)]).rooms(GROUP_STOCK, SITE_STOCK) == 76


def test_non_bedroom_group_codes_are_excluded():
    api = _glapi_stock([_row(SITE_STOCK, "BEDROOM", 76), _row(SITE_STOCK, "FUNCTIONS", 10)])
    assert api.rooms(GROUP_STOCK, SITE_STOCK) == 76


def test_both_spellings_present_are_summed():
    """Clean groups by (site, code), so the two room sets are disjoint."""
    api = _glapi_stock([_row(SITE_STOCK, "BEDROOM", 70), _row(SITE_STOCK, "BEDROOMS", 6)])
    assert api.rooms(GROUP_STOCK, SITE_STOCK) == 76


def test_another_site_in_the_same_file_is_not_counted():
    """Transform filtered on group code only, while Clean groups by site and code."""
    api = _glapi_stock([_row(SITE_STOCK, "BEDROOM", 76), _row("FSRIVER", "BEDROOMS", 200)])
    assert api.rooms(GROUP_STOCK, SITE_STOCK) == 76


def test_the_result_is_a_plain_int():
    """A Series here becomes an index-aligned column of mostly NaN, then IntCastingNaNError."""
    value = _glapi_stock([_row(SITE_STOCK, "BEDROOM", 76)]).rooms(GROUP_STOCK, SITE_STOCK)
    assert isinstance(value, int)


def test_no_bedroom_row_fails_with_the_codes_it_did_find():
    """The old code produced IntCastingNaNError deep in pandas, naming nothing useful."""
    api = _glapi_stock([_row(SITE_STOCK, "FUNCTIONS", 10), _row(SITE_STOCK, "CARPARK", 4)])

    with pytest.raises(ValueError) as excinfo:
        api.rooms(GROUP_STOCK, SITE_STOCK)

    message = str(excinfo.value)
    assert SITE_STOCK in message
    assert "FUNCTIONS" in message and "CARPARK" in message


def test_an_empty_rooms_frame_fails_clearly():
    api = _glapi_stock([])
    api.cleaned_df[f"{GROUP_STOCK}_{SITE_STOCK}_rooms"] = pd.DataFrame(
        columns=["data.Details.SiteId", "data.Details.GroupCode", "total_stock"])

    with pytest.raises(ValueError, match=SITE_STOCK):
        api.rooms(GROUP_STOCK, SITE_STOCK)


def test_the_bedroom_codes_are_a_named_constant():
    """A new spelling should be a one-line config change, not a code hunt."""
    assert "BEDROOM" in td.BEDROOM_GROUP_CODES
    assert "BEDROOMS" in td.BEDROOM_GROUP_CODES


# ---- format_date ----

def fmt(values):
    return Transform._format_date(pd.Series(values))


def test_a_column_mixing_naive_and_utc_strings_parses():
    """FSRIVER's data.Details.AttributableDate holds 1.78M naive values and 734 with a Z
    suffix. Mixed offsets made to_datetime return object dtype, so .dt raised
    'Can only use .dt accessor with datetimelike values' and killed the site transform."""
    out = fmt(["2022-12-01T00:00:00", "2023-02-02T00:00:00Z"])

    assert str(out.dtype) == "datetime64[ns]"
    assert list(out.astype(str)) == ["2022-12-01", "2023-02-02"], "the Z row keeps its own date"


def test_utc_strings_keep_their_wall_clock_time():
    """eventTime/Time/time are all UTC. Stripping the tz must not shift the clock,
    or the 'hour >= 4' business-day rollover in roompicks/blockdays moves."""
    out = fmt(["2026-08-17T10:00:00Z", "2026-08-17T10:00:00+00:00"])

    assert list(out.astype(str)) == ["2026-08-17 10:00:00"] * 2


def test_naive_strings_are_unchanged():
    out = fmt(["2026-08-17T10:00:00", "2026-08-17T00:00:00"])

    assert list(out.astype(str)) == ["2026-08-17 10:00:00", "2026-08-17 00:00:00"]


def test_already_parsed_and_date_inputs_do_not_shift():
    """_format_date is re-applied to values it already produced (system_date, as_of)."""
    assert list(fmt(pd.to_datetime(["2026-08-17 10:00:00"])).astype(str)) == ["2026-08-17 10:00:00"]
    assert list(fmt([dt.date(2026, 8, 17)]).astype(str)) == ["2026-08-17"]


def test_unparseable_values_still_coerce_to_nat():
    out = fmt(["2026-08-17T10:00:00Z", "not a date", None])

    assert out.isna().tolist() == [False, True, True]


# ---- transform_priority ----

def _from_arrow(values):
    """Round-trip through Arrow so the dtype matches what read_parquet hands the transform."""
    return pa.table({"s": pa.array(values, type=pa.bool_())}).to_pandas()["s"]


def test_priority_handles_a_partially_null_bool_column():
    """A single null makes to_pandas() return object dtype, and ~None raised
    'bad operand type for unary ~: NoneType', killing the whole site transform."""
    s = _from_arrow([True, False, None])
    assert s.dtype == object, "guard: test is meaningless if Arrow returns a bool dtype here"

    assert Transform._sent_priority(s).tolist() == [0, 1, 1]


def test_priority_on_an_all_non_null_column_is_unchanged():
    s = _from_arrow([True, False])
    assert s.dtype == bool

    assert Transform._sent_priority(s).tolist() == [0, 1]


def test_priority_on_an_all_null_column_treats_every_row_as_not_sent():
    s = _from_arrow([None, None])

    assert Transform._sent_priority(s).tolist() == [1, 1]


# ---- expand_daily ----
# One date_range per row was 3.4M objects on FSQUAY, 13 minutes, and the peak that
# killed the runner. Every case here checks _expand_daily against that old loop.

def _reference(df, column, starts, ends, inclusive):
    """The loop that was replaced, verbatim, so the pin is against real old behaviour."""
    out = df.copy()
    starts = pd.Series(starts).reset_index(drop=True)
    ends = pd.Series(ends).reset_index(drop=True)
    if inclusive == "both":
        spans = [pd.date_range(s, e, freq='D') if pd.notna(s) and pd.notna(e) and s <= e else []
                 for s, e in zip(starts, ends)]
    else:
        spans = [pd.date_range(start=s, end=e, freq='D', inclusive='left') if s < e else []
                 for s, e in zip(starts, ends)]
    out[column] = spans
    return out.explode(column).dropna(subset=[column]).reset_index(drop=True)


def _both_agree(df, starts, ends, inclusive):
    starts, ends = pd.to_datetime(pd.Series(starts)), pd.to_datetime(pd.Series(ends))
    fast = Transform._expand_daily(df, "day", starts, ends, inclusive)
    slow = _reference(df, "day", starts, ends, inclusive)

    assert len(fast) == len(slow), f"{len(fast)} rows vs {len(slow)} from the old loop"
    assert list(pd.to_datetime(fast["day"])) == list(pd.to_datetime(slow["day"]))
    for col in df.columns:
        assert list(fast[col]) == list(slow[col]), f"{col} did not follow its row"
    return fast


@pytest.fixture
def frame():
    return pd.DataFrame({"ref": ["a", "b", "c"], "amount": [1.5, 2.5, 3.5]})


def test_inclusive_both_keeps_the_end_day(frame):
    out = _both_agree(frame,
                      ["2026-01-01", "2026-03-10", "2026-06-01"],
                      ["2026-01-03", "2026-03-10", "2026-06-30"],
                      "both")

    assert len(out) == 3 + 1 + 30


def test_inclusive_left_drops_the_end_day(frame):
    """A stay from the 1st to the 4th is three nights, not four."""
    out = _both_agree(frame,
                      ["2026-01-01", "2026-03-10", "2026-06-01"],
                      ["2026-01-04", "2026-03-11", "2026-06-08"],
                      "left")

    assert len(out) == 3 + 1 + 7


def test_a_backwards_span_produces_nothing(frame):
    _both_agree(frame, ["2026-05-10", "2026-01-01", "2026-01-01"],
                ["2026-05-01", "2026-01-02", "2026-01-02"], "both")


def test_a_zero_length_span_is_one_day_inclusive_and_none_exclusive(frame):
    same = ["2026-02-02", "2026-02-02", "2026-02-02"]

    assert len(_both_agree(frame, same, same, "both")) == 3
    assert len(_both_agree(frame, same, same, "left")) == 0


def test_missing_dates_drop_their_row(frame):
    """as_of_max is NaT for a booking with no next update until the fillna lands."""
    _both_agree(frame, [pd.NaT, "2026-01-01", "2026-01-01"],
                ["2026-01-03", pd.NaT, "2026-01-03"], "both")


def test_every_row_empty_gives_an_empty_frame_not_a_crash(frame):
    out = _both_agree(frame, ["2026-05-10"] * 3, ["2026-05-01"] * 3, "both")

    assert out.empty
    assert list(out.columns) == ["ref", "amount", "day"]


def test_a_year_long_span_matches_the_old_loop(frame):
    out = _both_agree(frame, ["2026-01-01"] * 3, ["2026-12-31"] * 3, "both")

    assert len(out) == 365 * 3


def test_the_day_column_is_a_real_datetime_not_objects(frame):
    """Every consumer re-applies _format_date, but an object column of Timestamps is
    what made .dt raise on an empty year. Building the right dtype removes the trap."""
    out = Transform._expand_daily(frame, "day",
                                  pd.to_datetime(["2026-01-01"] * 3),
                                  pd.to_datetime(["2026-01-02"] * 3), "both")

    assert out["day"].dtype == np.dtype("datetime64[ns]")


def test_an_empty_input_frame_survives(frame):
    empty = frame.iloc[:0]
    out = Transform._expand_daily(empty, "day",
                                  pd.Series([], dtype="datetime64[ns]"),
                                  pd.Series([], dtype="datetime64[ns]"), "both")

    assert out.empty and "day" in out.columns


def test_the_source_frame_is_not_modified(frame):
    before = frame.copy()
    Transform._expand_daily(frame, "day",
                            pd.to_datetime(["2026-01-01"] * 3),
                            pd.to_datetime(["2026-01-05"] * 3), "both")

    pd.testing.assert_frame_equal(frame, before)


# ---- site_workers ----

def test_site_pool_does_not_scale_with_site_count():
    """Every site in flight at once committed 26 GB in one process on a 16 GB box, and
    FSCLIFF 2025 died on a 97.7 MiB allocation. See log 2026-09-07 20:24:41."""
    assert Transform._site_workers(25) == Transform.SITE_WORKERS
    assert Transform._site_workers(25) < 25


def test_site_pool_never_exceeds_the_number_of_sites():
    assert Transform._site_workers(2) == 2


def test_site_pool_stays_usable_with_no_sites():
    """max_workers=0 raises ValueError, so an empty site list must still ask for one."""
    assert Transform._site_workers(0) == 1
