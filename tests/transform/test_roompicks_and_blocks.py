"""api_transform_data.py: roompicks, blockdays, actuals and the as_of date windows."""

import json
from datetime import datetime
import pandas as pd
import pytest

import config
from process.api_transform_data import PMSTransform, Transform, empty_anf_roos, empty_f_block
from process.api_transform_data import PMSTransform
from process.api_transform_data import PMSTransform, empty_anf_roos, empty_f_block
from process.api_transform_data import Transform
from process.api_transform_data import (PMSTransform, Transform, empty_anf_roos, empty_f_block)


# ---- roompicks_horizon ----
# Pins what roompicks and its consumers produce today, so the horizon can be moved
# earlier without changing a single output row. Every number here is observed, not chosen.

SITE_RP_HORIZON, GROUP_RP_HORIZON = "FSRIVER", "FSH"
# Frozen, not config.this_year: a live as_of_date grew every count below by two rows a day.
# The fixture data is built relative to YEAR, so both move together.
FROZEN_AS_OF = datetime(2026, 8, 30)
YEAR_RP_HORIZON = FROZEN_AS_OF.year

pytestmark = pytest.mark.filterwarnings("ignore:The behavior of DataFrame concatenation")


def _booking(entity: str, created: str, arrival: str, departure: str, amount: float) -> dict:
    return {
        "time": f"{created}T10:00:00Z",
        "data.SiteId": SITE_RP_HORIZON,
        "data.EntityId": entity,
        "data.Reference": f"BR-{entity}",
        "data.RoomPick.RoomBlockRef": "None",
        "data.RoomPick.BookingType": "Bedroom",
        "data.RoomPick.StatusCode": "OK",
        "data.RoomPick.MediaSource": "WEB",
        "data.RoomPick.RateLines": [{
            "From": arrival, "To": departure, "RatePlanCode": "RACK",
            "MarketSegment": "FIT", "Guests": {"Adults": 2},
            "Revenue": [{"RevenueTypeLongDescription": "Accommodation",
                         "AmountBeforeTax": amount}],
        }],
    }


def _frames_rp_horizon() -> dict:
    """Three shapes the horizon treats differently: inside it, far beyond it, and behind it."""
    roompicks = pd.DataFrame([
        _booking("E1", f"{YEAR_RP_HORIZON - 1}-06-15", f"{YEAR_RP_HORIZON}-06-01", f"{YEAR_RP_HORIZON}-06-04", 300.0),
        _booking("E2", f"{YEAR_RP_HORIZON - 1}-06-15", f"{YEAR_RP_HORIZON + 2}-03-01", f"{YEAR_RP_HORIZON + 2}-03-03", 200.0),
        _booking("E3", f"{YEAR_RP_HORIZON - 1}-06-15", f"{YEAR_RP_HORIZON}-01-05", f"{YEAR_RP_HORIZON}-01-07", 150.0),
        _booking("E4", f"{YEAR_RP_HORIZON - 1}-06-15", f"{YEAR_RP_HORIZON + 1}-10-01", f"{YEAR_RP_HORIZON + 1}-10-03", 250.0),
    ])
    statuscodes = pd.DataFrame([{"data.Details.Code": "OK", "data.Details.StatusCodeId": 104}])
    return {f"{GROUP_RP_HORIZON}_{SITE_RP_HORIZON}_roompicks": roompicks,
            f"{GROUP_RP_HORIZON}_{SITE_RP_HORIZON}_statuscodes": statuscodes}


@pytest.fixture(scope="module")
def outputs():
    """roompicks plus everything downstream, with the saves captured instead of uploaded."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "as_of_date", FROZEN_AS_OF)
        patch.setattr(config, "this_month", datetime(YEAR_RP_HORIZON, FROZEN_AS_OF.month, 1))
        patch.setattr(config, "this_year", datetime(YEAR_RP_HORIZON, 1, 1))

        api = object.__new__(PMSTransform)
        api.cleaned_df = _frames_rp_horizon()
        saved = {}

        def _capture(df, report_name, group_id, site_id, year):
            saved.setdefault(report_name, []).append(df.copy())
            return True

        api._save_grouped_csv = _capture

        anf_rmsold, a_sleepers, f_rev = api.roompicks(GROUP_RP_HORIZON, SITE_RP_HORIZON, empty_f_block(), YEAR_RP_HORIZON)
        a_rev = pd.DataFrame(columns=["site_id", "year", "as_of", "stay_date",
                                      "market_segment", "rate_plan", "revenue_net"])
        api.process_actual_forecast(GROUP_RP_HORIZON, SITE_RP_HORIZON, anf_rmsold.copy(), a_rev, f_rev.copy(), YEAR_RP_HORIZON)
        api.process_availability(GROUP_RP_HORIZON, SITE_RP_HORIZON, anf_rmsold.copy(), empty_anf_roos(),
                                 80, a_sleepers.copy(), YEAR_RP_HORIZON)
        return {"anf_rmsold": anf_rmsold, "a_sleepers": a_sleepers, "f_rev": f_rev,
                "saved": saved}


def _forecast(outputs) -> pd.DataFrame:
    frames = outputs["saved"]["actual forecast"]
    return pd.concat(frames, ignore_index=True)


# --- roompicks builds only what survives ---

def test_roompicks_builds_fewer_rows_than_it_used_to(outputs):
    """1573 before the clip, 1089 after - a third of the work never happens. It cannot go
    lower: availability reads the same frame through the end of next year."""
    assert len(outputs["anf_rmsold"]) == 1089


def test_a_booking_past_every_window_is_never_built(outputs):
    """E2 stays two years out - beyond the forecast horizon AND beyond availability's
    year+1, so no consumer could ever have used its rows."""
    built = outputs["anf_rmsold"]
    assert not (built["book_ref"] == "BR-E2").any()

    saved_years = set(pd.to_datetime(_forecast(outputs)["stay_date"]).dt.year)
    assert YEAR_RP_HORIZON + 2 not in saved_years


def test_a_stay_behind_the_snapshot_month_is_never_built(outputs):
    """The other half of the clip: E3 stays in January, so it stops appearing in
    February's snapshot onwards rather than being built and filtered."""
    built = outputs["anf_rmsold"]
    january = built[built["book_ref"] == "BR-E3"]
    assert len(january) and (january["as_of"].dt.month == 1).all()


# --- what actually reaches the saved file ---

def test_the_saved_forecast_row_count(outputs):
    assert len(_forecast(outputs)) == 605


def test_the_saved_forecast_totals(outputs):
    saved = _forecast(outputs)
    assert saved["room_sold"].sum() == 605
    assert round(saved["revenue_net"].sum(), 2) == 46275.0


def test_the_saved_as_of_and_stay_date_pairs(outputs):
    """The strongest check: the exact set of snapshot/stay combinations that survive."""
    saved = _forecast(outputs)
    pairs = set(zip(saved["as_of"].astype(str), saved["stay_date"].astype(str)))
    assert len(pairs) == 605
    assert (f"{YEAR_RP_HORIZON}-01-01", f"{YEAR_RP_HORIZON}-06-01") in pairs


def test_no_saved_stay_date_precedes_its_snapshot_month(outputs):
    """One half of the horizon: a stay before the as_of month is not reported."""
    saved = _forecast(outputs)
    month_start = pd.to_datetime(saved["as_of"]).dt.to_period("M").dt.to_timestamp()
    assert (pd.to_datetime(saved["stay_date"]) >= month_start).all()


def test_no_saved_stay_date_is_beyond_the_horizon(outputs):
    """The other half: nothing past the window. Read off _HORIZON rather than repeating
    the month count, so moving the window cannot leave this test asserting the old one."""
    saved = _forecast(outputs)
    month_start = pd.to_datetime(saved["as_of"]).dt.to_period("M").dt.to_timestamp()
    horizon = month_start + Transform._HORIZON
    assert (pd.to_datetime(saved["stay_date"]) < horizon).all()


# --- availability reads the same frame with a WIDER window ---

def _availability(outputs) -> pd.DataFrame:
    return pd.concat(outputs["saved"]["availability"], ignore_index=True)


def test_availability_totals_are_unchanged(outputs):
    """The check that caught a first attempt: clipping to the forecast horizon alone
    dropped these from 14 rooms to 10."""
    avail = _availability(outputs)
    assert len(avail) == 1460
    assert avail["room_sold"].sum() == 14


def test_a_next_year_stay_is_still_built_for_availability(outputs):
    """E4 stays 14 months out: past the forecast horizon, inside availability's window.
    The clip has to keep it, which is why it takes the wider of the two."""
    built = outputs["anf_rmsold"]
    assert (built["book_ref"] == "BR-E4").any()


# ---- roompicks_year_passes ----
# roompicks under year-chunked backfill: each pass covers its own year, together they
# cover exactly what one all-years pass would have - which is what makes the split safe.

SITE_RP_PASSES, GROUP_RP_PASSES = "FSRIVER", "FSH"
YEARS = list(range(2022, config.this_year.year + 1))

# this fixture passes an empty f_block, which trips pandas' empty-concat dtype deprecation

# A booking created in 2022 and never touched again: as_of runs from its system_date to the
# end of its departure month, ~1400 days. This single row is the shape that exploded memory.
CREATED = "2022-06-15"
ARRIVAL, DEPARTURE = f"{config.this_year.year}-03-01", f"{config.this_year.year}-03-03"

F_BLOCK_COLS = ['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan',
                'media_source', 'entity_id', 'book_ref', 'allotment_ref',
                'room_sold', 'revenue_net']


def _frames_rp_passes():
    roompicks = pd.DataFrame([{
        "time": f"{CREATED}T10:00:00Z",
        "data.SiteId": SITE_RP_PASSES,
        "data.EntityId": "E1",
        "data.Reference": "BR1",
        # a null RoomBlockRef reaches the transform as the string "None" - the sanitiser
        # stringifies every non-numeric null, and rmsold's groupby would drop a real NaN
        "data.RoomPick.RoomBlockRef": "None",
        "data.RoomPick.BookingType": "Bedroom",
        "data.RoomPick.StatusCode": "OK",
        "data.RoomPick.MediaSource": "WEB",
        "data.RoomPick.RateLines": [{
            "From": ARRIVAL, "To": DEPARTURE, "RatePlanCode": "RACK",
            "MarketSegment": "FIT", "Guests": {"Adults": 2},
            "Revenue": [{"RevenueTypeLongDescription": "Accommodation",
                         "AmountBeforeTax": 200.0}],
        }],
    }])
    statuscodes = pd.DataFrame([{"data.Details.Code": "OK", "data.Details.StatusCodeId": 104}])
    return {f"{GROUP_RP_PASSES}_{SITE_RP_PASSES}_roompicks": roompicks,
            f"{GROUP_RP_PASSES}_{SITE_RP_PASSES}_statuscodes": statuscodes}


def _run_rp_passes(year):
    g = object.__new__(PMSTransform)
    g.cleaned_df = _frames_rp_passes()
    anf_rmsold, _, _ = g.roompicks(GROUP_RP_PASSES, SITE_RP_PASSES, pd.DataFrame(columns=F_BLOCK_COLS), year)
    return anf_rmsold


@pytest.fixture(scope="module")
def per_year():
    return {y: _run_rp_passes(y) for y in YEARS}


def test_each_pass_emits_only_its_own_year(per_year):
    for year, out in per_year.items():
        assert set(pd.to_datetime(out['as_of']).dt.year.unique()) <= {year}, f"{year} leaked"


def test_the_passes_together_cover_the_reportable_as_of_span(per_year):
    """No gap between passes: a lost day is revenue and rooms missing from the report. The
    span starts 13 months before the stay, so 2025-03-01 for a 2026-03-01 stay, not April."""
    covered = pd.to_datetime(pd.concat([o['as_of'] for o in per_year.values()])).unique()
    expected = pd.date_range(f"{config.this_year.year - 1}-03-01",
                             f"{config.this_year.year}-03-31", freq='D')

    assert sorted(covered) == sorted(expected)


def test_no_as_of_day_is_produced_by_two_passes(per_year):
    """Overlap would double-count rooms when the yearly CSVs are read together."""
    seen = pd.concat([o[['as_of', 'stay_date']] for o in per_year.values()])

    assert not seen.duplicated().any()


def test_a_pass_that_cannot_reach_the_stay_materialises_nothing(per_year):
    """The memory fix, sharpened. 2023's pass held 365 as_of days x 2 nights; none could
    reach a 2026 stay through the horizon or availability's year+1, so none are built."""
    assert len(per_year[2023]) == 0
    # 306 as_of days (2025-03-01 to 2025-12-31) x 2 nights. It was 550 at twelve months.
    assert len(per_year[config.this_year.year - 1]) == 612


# ---- blockdays ----

ALLOT = "GA0001"
CURRENT_BLOCKDAYS = config.this_year.year


def _frames_blockdays(revenues):
    """Minimal blockdays/allotments/statuscodes for one future-dated block."""
    blockdays = pd.DataFrame([
        # a live block day, and a deleted one whose Id never appears live -> ForDate unrecoverable
        {"EventType": "BlockDayUpdated", "Id": 1, "Time": "2026-08-10T10:00:00Z",
         "AllotmentRef": ALLOT, "SiteId": "FSRIVER", "ForDate": "2026-09-01",
         "RemainingRooms": 5, "Revenues": revenues},
        {"EventType": "BlockDayDeleted", "Id": 99, "Time": "2026-08-10T11:00:00Z",
         "AllotmentRef": ALLOT, "SiteId": "FSRIVER", "ForDate": None,
         "RemainingRooms": 0, "Revenues": None},
    ])
    allotments = pd.DataFrame([
        {"SiteId": "FSRIVER", "AllotmentRef": ALLOT, "Status": 1, "PackageCode": "RACK",
         "SourceCode": "GRP", "MediaCode": "WEB", "Time": "2026-08-10T09:00:00Z"},
    ])
    statuscodes = pd.DataFrame([
        {"data.Details.StatusCodeId": 1, "data.Details.Code": "OK",
         "data.Details.AffectsAvailability": True},
    ])
    return {"FSH_FSRIVER_blockdays": blockdays,
            "FSH_FSRIVER_allotments": allotments,
            "FSH_FSRIVER_statuscodes": statuscodes}


def _run_blockdays(revenues, year=CURRENT_BLOCKDAYS):
    g = object.__new__(PMSTransform)
    g.cleaned_df = _frames_blockdays(revenues)
    return g.blockdays("FSH", "FSRIVER", year)


JSON_REVENUES = '[{"RevenueType": "Accommodation", "Nett": 60.0}, {"RevenueType": "Food", "Nett": 40.0}]'
# what str(ndarray) produces: newline between elements, no comma - 16614 of FSRIVER's rows look like this
NUMPY_REVENUES = "[{'RevenueType': 'Accommodation', 'Nett': 60.0}\n {'RevenueType': 'Food', 'Nett': 40.0}]"


@pytest.mark.parametrize("year", [2022, CURRENT_BLOCKDAYS])
def test_a_deleted_block_day_with_no_recoverable_fordate_does_not_break_the_run(year):
    """484 of FSRIVER's deleted block days lose their payload; 24 have no ForDate to recover.
    Left in, they reached an object-dtype groupby max: agg function failed
    [how->max,dtype->object] - so this must hold on every year a backfill walks."""
    out = _run_blockdays(JSON_REVENUES, year)

    assert out["stay_date"].notna().all(), "no undated block day may survive"


def test_a_block_day_only_lands_in_the_year_its_as_of_falls_in():
    """Each backfill pass writes one year, so a 2026 block must contribute nothing to 2022."""
    assert not _run_blockdays(JSON_REVENUES, CURRENT_BLOCKDAYS).empty
    assert _run_blockdays(JSON_REVENUES, 2022).empty


def test_revenues_written_as_a_numpy_repr_are_parsed():
    """Backfill stringified the ndarray Arrow returns, so 16614 of 21646 Revenues values are
    newline-separated numpy reprs: json.loads raises and literal_eval hits SyntaxError."""
    out = _run_blockdays(NUMPY_REVENUES)

    assert not out.empty
    assert (out["revenue_net"] == 60.0).all(), "only the Accommodation element counts, per as_of row"


@pytest.mark.parametrize("source", ["None", None])
def test_a_block_with_no_market_segment_gets_the_pms_label(source):
    """market_segment.csv maps the PMS label; a bare None would fall out of the DOR."""
    g = object.__new__(PMSTransform)
    g.cleaned_df = _frames_blockdays(JSON_REVENUES)
    g.cleaned_df["FSH_FSRIVER_allotments"]["SourceCode"] = source
    out = g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)
    assert not out.empty
    assert (out["market_segment"] == "[No Market Segment]").all()


def test_a_block_day_carries_food_and_other_revenue_apart_from_accommodation():
    revenues = json.dumps([
        {"RevenueGroupType": "Accommodation", "RevenueType": "Accommodation", "Nett": 60.0},
        {"RevenueGroupType": "FoodAndDrink", "RevenueType": "Food and Drink", "Nett": 40.0},
        {"RevenueGroupType": "Other", "RevenueType": "Other", "Nett": 5.0}])
    out = _run_blockdays(revenues)
    assert set(out["revenue_net"]) == {60.0}
    assert set(out["fnb_net"]) == {40.0}
    assert set(out["mod_net"]) == {5.0}


def test_numpy_and_json_revenues_agree():
    assert _run_blockdays(NUMPY_REVENUES)["revenue_net"].sum() == _run_blockdays(JSON_REVENUES)["revenue_net"].sum()


def test_block_rows_stay_within_the_as_of_horizon():
    out = _run_blockdays(JSON_REVENUES)

    assert (out["as_of"] <= config.as_of_date).all()
    assert (out["stay_date"] > out["as_of"]).all()


def test_unreadable_revenue_is_reported_not_silently_dropped(caplog):
    """Returning [] on a parse failure is how the numpy-repr bug stayed invisible:
    f_block came back empty instead of erroring."""
    import logging
    with caplog.at_level(logging.WARNING):
        _run_blockdays("[{not parseable at all")

    assert any("could not be parsed" in r.message for r in caplog.records)


def test_stringified_nulls_are_not_counted_as_parse_failures(caplog):
    """The 484 deleted rows carry the literal string 'None'; warning on those every run is noise."""
    import logging
    with caplog.at_level(logging.WARNING):
        _run_blockdays("None")

    assert not any("could not be parsed" in r.message for r in caplog.records)


def test_room_sold_is_an_integer_even_when_remainingrooms_arrives_as_float():
    """A year written with an all-null RemainingRooms reads back as double, so the merged
    column is float - a room count must stay 5, not 5.0."""
    g = object.__new__(PMSTransform)
    frames = _frames_blockdays(JSON_REVENUES)
    frames["FSH_FSRIVER_blockdays"]["RemainingRooms"] = (
        frames["FSH_FSRIVER_blockdays"]["RemainingRooms"].astype("float64")
    )
    g.cleaned_df = frames

    out = g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)

    assert pd.api.types.is_integer_dtype(out["room_sold"]), out["room_sold"].dtype
    assert out["room_sold"].iloc[0] == 5


def test_room_sold_is_an_integer_when_remainingrooms_arrives_as_int():
    out = _run_blockdays(JSON_REVENUES)

    assert pd.api.types.is_integer_dtype(out["room_sold"]), out["room_sold"].dtype


def test_a_block_day_priced_without_accommodation_still_holds_its_rooms():
    """A tour package priced all on Food has no Accommodation line, and dropping the
    block day lost its rooms from every as_of until the package was repriced."""
    out = _run_blockdays('[{"RevenueType": "Food", "Nett": 40.0}]')

    assert not out.empty
    assert (out["room_sold"] == 5).all()
    assert (out["revenue_net"] == 0).all()


def test_an_unpriced_placeholder_holds_no_rooms():
    """Id 0 restates the block's rooms with Revenues []. It is no block day; counting it
    added phantom rooms on every night of the block."""
    frames = _frames_blockdays('[{"RevenueType": "Food", "Nett": 40.0}]')
    frames["FSH_FSRIVER_blockdays"].loc[0, "Id"] = 0
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames

    assert g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS).empty


def test_two_accommodation_lines_count_the_rooms_once():
    """A repricing can carry a negative Accommodation line beside the price."""
    out = _run_blockdays('[{"RevenueType": "Accommodation", "Nett": 60.0}, '
               '{"RevenueType": "Accommodation", "Nett": -10.0}]')

    assert (out["room_sold"] == 5).all()
    assert (out["revenue_net"] == 50.0).all()


def test_a_cancelled_block_is_off_the_books_on_its_cancel_day():
    """The PMS drops a block the day it is cancelled, as room picks already do here."""
    g = object.__new__(PMSTransform)
    frames = _frames_blockdays(JSON_REVENUES)
    cancel = {**frames["FSH_FSRIVER_allotments"].iloc[0].to_dict(),
              "Status": 102, "Time": "2026-08-12T13:19:00Z"}
    frames["FSH_FSRIVER_allotments"] = pd.concat(
        [frames["FSH_FSRIVER_allotments"], pd.DataFrame([cancel])], ignore_index=True)
    g.cleaned_df = frames

    out = g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)

    assert _rooms_on(out, "2026-08-11") == 5
    assert _rooms_on(out, "2026-08-12") == 0


def _with_statuses(*changes) -> pd.DataFrame:
    """The block's allotment re-saved with each (Time, Status) in turn."""
    g = object.__new__(PMSTransform)
    frames = _frames_blockdays(JSON_REVENUES)
    base = frames["FSH_FSRIVER_allotments"].iloc[0].to_dict()
    frames["FSH_FSRIVER_allotments"] = pd.DataFrame(
        [{**base, "Time": t, "Status": s} for t, s in changes])
    g.cleaned_df = frames
    return g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)


def test_a_block_saved_first_with_a_non_counting_status_counts_once_it_turns_valid():
    """Saved as 9001 then moved to a counting status, the block read as cancelled for
    good: 22 rooms missing from every forecast night it held."""
    out = _with_statuses(("2026-08-10T09:00:00Z", 9001), ("2026-08-14T10:00:00Z", 1))

    assert _rooms_on(out, "2026-08-13") == 0
    assert _rooms_on(out, "2026-08-14") == 5
    assert _rooms_on(out, "2026-08-31") == 5


def test_a_block_holds_no_rooms_while_its_status_does_not_count():
    out = _with_statuses(("2026-08-10T09:00:00Z", 1), ("2026-08-14T10:00:00Z", 9001),
                         ("2026-08-20T10:00:00Z", 1))

    assert _rooms_on(out, "2026-08-13") == 5
    assert _rooms_on(out, "2026-08-14") == 0
    assert _rooms_on(out, "2026-08-19") == 0
    assert _rooms_on(out, "2026-08-20") == 5


# ── a re-push closes the block days it leaves out ─────────────────────────────

FOR_DATE = "2026-09-01"


def _batch(day: str, ids: list, at: str = "10:00:00", rooms: int = 5) -> list:
    """One push: every Id restated in the same envelope, which is what _Time marks."""
    stamp = f"{day}T{at}Z"
    return [{"EventType": "BlockDayUpdated", "Id": i, "Time": stamp, "_Time": stamp,
             "AllotmentRef": ALLOT, "SiteId": "FSRIVER", "ForDate": FOR_DATE,
             "RemainingRooms": rooms, "Revenues": JSON_REVENUES} for i in ids]


def _run_batches(*batches) -> pd.DataFrame:
    frames = _frames_blockdays(JSON_REVENUES)
    frames["FSH_FSRIVER_blockdays"] = pd.DataFrame([row for batch in batches for row in batch])
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames
    return g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)


def _rooms_on(out: pd.DataFrame, as_of: str) -> int:
    return int(out.loc[out["as_of"] == as_of, "room_sold"].sum())


BLOCK = [1, 2, 3, 4, 5, 6, 7, 8]   # GB300489's eight room types, 5 rooms each


def test_a_repush_ends_the_block_days_it_omits():
    """FSRIVER block day 8530 was dropped from GB300489 without a BlockDayDeleted, so its
    2 rooms rode as_of all the way to the stay date. The 2025-09-01 re-push is the proof."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-13") == 40, "all eight still open the day before"
    assert _rooms_on(out, "2026-08-14") == 35, "the omitted block day ends at the re-push"
    assert _rooms_on(out, "2026-08-17") == 35


def test_a_pickup_that_lowers_every_line_it_sends_closes_nothing():
    """A pickup sends only the lines it took rooms from. The line it left alone is still in
    the PMS block, even when the pickup touched 4 of the 5 lines."""
    out = _run_batches(_sized("2026-08-11", {1: 9, 2: 1, 3: 4, 4: 5, 5: 5}),
                       _sized("2026-08-14", {1: 0, 2: 0, 3: 3, 4: 2}))

    assert _rooms_on(out, "2026-08-17") == 3 + 2 + 5


def test_a_repush_that_repeats_a_line_unchanged_still_closes_the_one_it_omits():
    out = _run_batches(_sized("2026-08-11", {1: 9, 2: 1, 3: 4, 4: 5, 5: 5}),
                       _sized("2026-08-14", {1: 0, 2: 1, 3: 3, 4: 2}))

    assert _rooms_on(out, "2026-08-17") == 1 + 3 + 2


def test_a_block_day_updated_after_the_repush_was_never_closed():
    """A re-push can restate only the lines it changed: a driver room left out, then set to 0
    weeks later, held its room in the PMS all along."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", BLOCK[:-1]),
                       _batch("2026-08-25", BLOCK[-1:], rooms=0))

    assert _rooms_on(out, "2026-08-14") == 40
    assert _rooms_on(out, "2026-08-24") == 40
    assert _rooms_on(out, "2026-08-25") == 35


def test_a_repush_does_not_close_a_free_line_it_had_nothing_to_reprice():
    """A tour's driver room is priced below zero (meals only); re-pricing the rest of the
    block leaves it out, and the PMS keeps it."""
    driver = [{**row, "Revenues": '[{"RevenueType": "Accommodation", "Nett": -25.42}]'}
              for row in _batch("2026-08-10", BLOCK[-1:], rooms=1)]
    out = _run_batches(_batch("2026-08-10", BLOCK[:-1]) + driver,
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-17") == 36


def test_a_single_block_day_update_is_not_a_repush():
    """A pickup touches one room type. Reading that as a restatement would close the rest."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", [1]))

    assert _rooms_on(out, "2026-08-17") == 40


def test_a_partial_edit_is_not_a_repush():
    """GB300626 got 2 of its 3 block days four seconds after the batch that carried all
    three - the same edit still going, not a restatement that drops the third."""
    out = _run_batches(_batch("2026-08-10", [1, 2, 3]),
                       _batch("2026-08-14", [1, 2]))

    assert _rooms_on(out, "2026-08-17") == 15


def test_updates_spread_across_a_day_do_not_add_up_to_a_repush():
    """GB300489 got four separate small batches on 2025-11-12; unioned to a day they look
    like a restatement of most of the block, batch by batch they are ordinary updates."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       *[_batch("2026-08-14", [i], at=f"1{i}:00:00") for i in BLOCK[:-1]])

    assert _rooms_on(out, "2026-08-17") == 40


def test_a_block_day_added_by_the_repush_does_not_dilute_it():
    """The 2025-09-01 push carried a new Id (10464) alongside the seven it restated."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", BLOCK[:-1] + [99]))

    assert _rooms_on(out, "2026-08-17") == 40, "8 closed, 99 opened - still eight block days"


def test_a_block_day_the_repush_restates_is_untouched():
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-10") == 40
    assert (out["stay_date"] > out["as_of"]).all()


def test_a_block_day_the_same_day_puts_back_is_not_closed():
    """GB300606 left 10089 out of its 12:56 batch and had it back at 12:59 with its 5 rooms.
    Closing it there ends the block day on the day of its own last update - it disappears."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-14", BLOCK[:-1], at="12:56:00"),
                       _batch("2026-08-14", [BLOCK[-1]], at="12:59:00"))

    assert _rooms_on(out, "2026-08-17") == 40


def test_the_placeholder_id_is_not_treated_as_a_block_day():
    """Id 0 is shared, not one block day - counting it would dilute the restatement share."""
    out = _run_batches([*_batch("2026-08-10", BLOCK), *_batch("2026-08-10", [0], at="09:00:00")],
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-17") == 35 + 5, "the omitted block day still ends; Id 0 rides on"


def test_blockdays_without_a_batch_column_still_run():
    """_Time is a source field; a frame built without it must not break the transform."""
    frames = _frames_blockdays(JSON_REVENUES)
    rows = [row for batch in (_batch("2026-08-10", BLOCK), _batch("2026-08-14", BLOCK[:-1]))
            for row in batch]
    frames["FSH_FSRIVER_blockdays"] = pd.DataFrame(rows).drop(columns=["_Time"])
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames

    out = g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)

    assert _rooms_on(out, "2026-08-14") == 35, "Time falls back to the batch key"


# ── a closure lands where the block first left the block day out ──────────────


def test_a_closure_backdates_to_the_batch_that_first_left_the_block_day_out():
    """GB300489's F_DBQ line was folded into C_DOUBLE on 2025-05-22 - one batch carrying
    one Id - and only the 2025-09-01 re-push proved it gone. Closing at the re-push
    double-counted its 2 rooms and 251.66 a night for the 102 days between."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-12", [1]),
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-11") == 40, "all eight still open the day before"
    assert _rooms_on(out, "2026-08-12") == 35, "closed where the block first left it out"
    assert _rooms_on(out, "2026-08-14") == 35


def test_a_closure_is_not_backdated_onto_the_block_day_s_own_last_day():
    """The omitting batch is the same edit still going, so closing there would end the block
    day on the day of its own last update - Step 8's as_of span collapses and it vanishes."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-10", [1], at="11:00:00"),
                       _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-13") == 40
    assert _rooms_on(out, "2026-08-14") == 35, "falls back to the re-push"


def test_a_closure_backdates_only_past_the_block_day_s_own_last_batch():
    """A batch that restated the block day is proof it was alive, so nothing before it counts."""
    out = _run_batches(_batch("2026-08-10", BLOCK),
                       _batch("2026-08-11", [1]),
                       _batch("2026-08-12", BLOCK),
                       _batch("2026-08-16", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-15") == 40, "2026-08-11 is before its last batch"
    assert _rooms_on(out, "2026-08-16") == 35


# ── a recode restates only the live lines ─────────────────────────────────────

GA1_LIVE = {1: 9, 4: 27, 7: 6, 10: 6, 22: 17, 25: 9, 28: 15}   # FSPARK GB300001, 89 rooms
GA1_DEAD = {13: 1, 16: 6, 19: 1}                              # folded into siblings 2025-05-22


def _sized(day: str, sizes: dict, at: str = "10:00:00", renamed: bool = False) -> list:
    """Room types keep their codes unless `renamed`, as GB300001's DBL became B_DBL."""
    return [{**row, "RoomType.RoomTypeCode": f"{'NEW' if renamed else 'OLD'}{i}"}
            for i, n in sizes.items() for row in _batch(day, [i], at=at, rooms=n)]


def test_a_recode_that_skips_dead_lines_ends_them():
    """FSPARK GB300001: 2026-02-06 restated 7 of 10 lines - under the 80% line share, but
    those 7 held 89 of 97 rooms. Left open, the dead 8 rooms showed 97 against the PMS's 89."""
    out = _run_batches(_sized("2026-08-11", {**GA1_LIVE, **GA1_DEAD}),
                       _sized("2026-08-13", {4: 27}),
                       _sized("2026-08-20", GA1_LIVE, renamed=True))

    assert _rooms_on(out, "2026-08-12") == 97
    assert _rooms_on(out, "2026-08-13") == 89, "closed where the block first left them out"
    assert _rooms_on(out, "2026-08-25") == 89


def test_a_recode_does_not_end_a_line_published_again_later():
    """A line the block restates afterwards was alive all along."""
    out = _run_batches(_sized("2026-08-11", {**GA1_LIVE, **GA1_DEAD}),
                       _sized("2026-08-20", GA1_LIVE, renamed=True),
                       _sized("2026-08-25", {13: 1}))

    assert _rooms_on(out, "2026-08-22") == 89 + 1, "13 stays open; 16 and 19 still end"


def test_a_same_day_edit_holding_most_rooms_is_not_a_recode():
    """GB300626-shaped: most of the block again seconds later is the same edit still going."""
    out = _run_batches(_sized("2026-08-11", {**GA1_LIVE, **GA1_DEAD}),
                       _sized("2026-08-11", GA1_LIVE, at="10:00:04", renamed=True))

    assert _rooms_on(out, "2026-08-25") == 97


def test_a_minority_of_lines_holding_most_rooms_is_not_a_recode():
    """A big room type edited alone is a pickup, however many rooms it holds."""
    out = _run_batches(_sized("2026-08-11", {1: 40, 2: 1, 3: 1, 4: 1}),
                       _sized("2026-08-13", {1: 40}, renamed=True))

    assert _rooms_on(out, "2026-08-25") == 43


def test_an_edit_that_renames_nothing_is_not_a_recode():
    """FSRIVER GB300391: 3 of 4 lines restated when the block was cut, no rename. The fourth
    may still be live, so only the 80% line share can close it."""
    out = _run_batches(_sized("2026-08-11", {1: 10, 2: 10, 3: 4, 4: 4}),
                       _sized("2026-08-13", {1: 6, 2: 6, 3: 4}))

    assert _rooms_on(out, "2026-08-25") == 20


GA102_LIVE = {1: 25, 2: 20, 3: 9, 4: 6, 5: 4, 6: 3, 7: 3, 8: 2, 9: 2, 10: 2, 11: 1}   # 77
GA102_DEAD = {12: 2, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1}                            # 7


def test_a_recode_spread_over_single_line_edits_ends_the_lines_it_left_behind():
    """A recode renamed 11 lines one batch each, 6 never spoke again, and a later re-push
    restated the 11 unrenamed. The 6 rode on as 7 phantom rooms a night."""
    renames = [_sized("2026-08-13", {i: n}, at=f"10:{i:02d}:00", renamed=True)
               for i, n in GA102_LIVE.items()]
    out = _run_batches(_sized("2026-08-11", {**GA102_LIVE, **GA102_DEAD}),
                       *renames,
                       _sized("2026-08-20", GA102_LIVE, renamed=True))

    assert _rooms_on(out, "2026-08-12") == 84
    assert _rooms_on(out, "2026-08-13") == 77, "closed where the block first left them out"
    assert _rooms_on(out, "2026-08-25") == 77


# ── a sweep that lost a delete still ends the block day ───────────────────────


def _line(day: str, ids: list, rt: str = "C_DOUBLE", adults: int = 2,
          at: str = "10:00:00", rooms: int = 5) -> list:
    """One room type's block days, one Id per night of the block."""
    stamp = f"{day}T{at}Z"
    return [{"EventType": "BlockDayUpdated", "Id": i, "Time": stamp, "_Time": stamp,
             "AllotmentRef": ALLOT, "SiteId": "FSRIVER", "ForDate": f"2026-09-0{n + 1}",
             "RemainingRooms": rooms, "Revenues": JSON_REVENUES,
             "RoomType.RoomTypeCode": rt, "RoomType.NumberOfAdults": adults}
            for n, i in enumerate(ids)]


def _deletes(day: str, ids: list, at: str = "11:00:00") -> list:
    """A delete carries no payload at all - not even the ForDate it ended."""
    stamp = f"{day}T{at}Z"
    return [{"EventType": "BlockDayDeleted", "Id": i, "Time": stamp, "_Time": stamp,
             "AllotmentRef": ALLOT, "SiteId": "FSRIVER", "ForDate": None,
             "RemainingRooms": None, "Revenues": None,
             "RoomType.RoomTypeCode": None, "RoomType.NumberOfAdults": None} for i in ids]


NIGHTS = [1, 2, 3, 4]


def test_a_sweep_that_lost_a_delete_still_ends_the_block_day():
    """GB300426's line ran 7731-7734; the 2024-08-24 sweep delivered 7732-7734 and lost
    7731, so its 10 rooms and 325.00 rode as_of to the stay date 19 months later."""
    out = _run_batches(_line("2026-08-10", NIGHTS),
                       _deletes("2026-08-14", NIGHTS[1:]))

    assert _rooms_on(out, "2026-08-13") == 20, "all four nights open the day before"
    assert _rooms_on(out, "2026-08-14") == 0, "the lost delete ends with its siblings"


def test_a_block_day_updated_after_the_sweep_is_left_alone():
    """Being restated after the sweep is proof it outlived it, whatever the siblings did."""
    out = _run_batches(_line("2026-08-10", NIGHTS),
                       _deletes("2026-08-14", NIGHTS[1:]),
                       _line("2026-08-16", [1]))

    assert _rooms_on(out, "2026-08-17") == 5


def test_another_room_type_s_sweep_does_not_end_a_line():
    """Two lines are deleted in the same sweep often enough - each only ends its own."""
    out = _run_batches([*_line("2026-08-10", NIGHTS),
                        *_line("2026-08-10", [11, 12, 13, 14], rt="A_SINGLE", adults=1)],
                       _deletes("2026-08-14", [11, 12, 13, 14]))

    assert _rooms_on(out, "2026-08-17") == 20, "only A_SINGLE went"


def test_a_fully_delivered_sweep_invents_no_closures():
    out = _run_batches(_line("2026-08-10", NIGHTS), _deletes("2026-08-14", NIGHTS))

    assert _rooms_on(out, "2026-08-13") == 20
    assert _rooms_on(out, "2026-08-14") == 0


def test_blockdays_without_the_room_type_columns_still_run():
    """RoomType is a source field the older raw years were written without."""
    out = _run_batches(_batch("2026-08-10", BLOCK), _batch("2026-08-14", BLOCK[:-1]))

    assert _rooms_on(out, "2026-08-14") == 35


def test_a_block_day_with_no_known_rooms_gets_no_stand_in():
    """RemainingRooms reads back NaN for a year written all-null, and NaN is truthy."""
    frames = _frames_blockdays(JSON_REVENUES)
    rows = [r for batch in (_line("2026-08-10", NIGHTS), _deletes("2026-08-14", NIGHTS[1:]))
            for r in batch]
    bd = pd.DataFrame(rows)
    bd.loc[bd["Id"] == 1, "RemainingRooms"] = None
    frames["FSH_FSRIVER_blockdays"] = bd
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames

    out = g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS)

    assert out.loc[out["as_of"] == "2026-08-17", "room_sold"].sum() == 0, "no rooms to end"


def test_missing_allotments_returns_an_empty_block_not_an_error():
    frames = _frames_blockdays(JSON_REVENUES)
    frames["FSH_FSRIVER_allotments"] = pd.DataFrame()
    g = object.__new__(PMSTransform)
    g.cleaned_df = frames

    assert g.blockdays("FSH", "FSRIVER", CURRENT_BLOCKDAYS).empty


# ---- actual_last_state ----
# Actuals read each pick's last known state for a night, not the snapshot dated on it.
# 2026/08/02 FSRIVER FS337291/1 extended a night at check-out on the 3rd and went uncounted.

SITE_LAST_STATE, GROUP_LAST_STATE = "FSRIVER", "FSH"
YEAR_LAST_STATE = 2026
AS_OF_LAST_STATE = datetime(2026, 8, 5)

RMS_COLS = ["site_id", "year", "as_of", "stay_date", "market_segment", "rate_plan",
            "media_source", "entity_id", "book_ref", "allotment_ref", "room_sold"]


def _row(as_of, stay, entity, segment="DIRECTNC", rooms=1, book_ref="BR1") -> dict:
    return {"site_id": SITE_LAST_STATE, "year": YEAR_LAST_STATE, "as_of": pd.Timestamp(as_of),
            "stay_date": pd.Timestamp(stay), "market_segment": segment,
            "rate_plan": "RACK", "media_source": "WEB", "entity_id": entity,
            "book_ref": book_ref, "allotment_ref": None, "room_sold": rooms}


@pytest.fixture
def availability(monkeypatch):
    """process_availability over a hand-built anf_rmsold, saves captured."""
    monkeypatch.setattr(config, "as_of_date", AS_OF_LAST_STATE)
    monkeypatch.setattr(config, "this_year", datetime(YEAR_LAST_STATE, 1, 1))

    def _go(rows, sleepers=None):
        api = object.__new__(PMSTransform)
        grabbed = {}
        api._save_grouped_csv = lambda df, n, g, s, y: (grabbed.setdefault(n, df.copy()), True)[1]
        api.sp = None
        slp = sleepers if sleepers is not None else pd.DataFrame(
            columns=["site_id", "year", "stay_date", "sleepers"])
        api.process_availability(GROUP_LAST_STATE, SITE_LAST_STATE, pd.DataFrame(rows, columns=RMS_COLS),
                                 empty_anf_roos(), 100, slp, YEAR_LAST_STATE)
        out = grabbed["availability"].drop_duplicates(subset=["site_id", "year", "stay_date"])
        out["stay_date"] = pd.to_datetime(out["stay_date"])
        return out.set_index("stay_date")

    return _go


def _sold(av, day) -> int:
    r = av.loc[pd.Timestamp(day)]
    return int(r.room_sold + r.comp + r.house_use)


# --- the defect ---

def test_a_night_recorded_after_it_happened_is_counted(availability):
    """The night of the 2nd only appears in snapshots from the 3rd onward. It was slept in."""
    av = availability([_row("2026-08-03", "2026-08-02", "E1"),
                       _row("2026-08-04", "2026-08-02", "E1")])

    assert _sold(av, "2026-08-02") == 1


def test_the_snapshot_dated_on_the_night_is_no_longer_required(availability):
    av = availability([_row("2026-08-02", "2026-08-02", "E1")])

    assert _sold(av, "2026-08-02") == 1


# --- the flip side of the same rule ---

def test_a_night_dropped_by_a_later_correction_is_not_counted(availability):
    """E1 held the 2nd on the day, then the booking was shortened. Its last state for
    that night is the 3rd's snapshot, which no longer mentions it."""
    av = availability([_row("2026-08-02", "2026-08-02", "E1"),
                       _row("2026-08-03", "2026-08-01", "E1")])

    assert _sold(av, "2026-08-02") == 1, "the 2nd is still E1's last word on that night"
    assert _sold(av, "2026-08-01") == 1


# --- what must not change ---

def test_one_pick_is_one_room_however_many_snapshots_mention_it(availability):
    av = availability([_row("2026-08-01", "2026-08-01", "E1"),
                       _row("2026-08-02", "2026-08-01", "E1"),
                       _row("2026-08-03", "2026-08-01", "E1")])

    assert _sold(av, "2026-08-01") == 1


def test_separate_picks_on_one_night_all_count(availability):
    av = availability([_row("2026-08-03", "2026-08-02", "E1"),
                       _row("2026-08-02", "2026-08-02", "E2"),
                       _row("2026-08-05", "2026-08-02", "E3")])

    assert _sold(av, "2026-08-02") == 3


def test_a_block_room_never_becomes_an_actual(availability):
    """f_block rows carry no entity_id. Blocks are forecast only, by decision."""
    block = _row("2026-08-01", "2026-08-02", None, segment="TOURSNC", rooms=5)
    block["book_ref"] = None
    block["allotment_ref"] = "GB300758"

    av = availability([block, _row("2026-08-03", "2026-08-02", "E1")])

    assert _sold(av, "2026-08-02") == 1, "only the pick, not the 5 held block rooms"


def test_comp_and_house_use_stay_in_their_own_columns(availability):
    av = availability([_row("2026-08-03", "2026-08-02", "E1", segment="COMP"),
                       _row("2026-08-03", "2026-08-02", "E2", segment="HOUSEUSE"),
                       _row("2026-08-03", "2026-08-02", "E3")])
    r = av.loc[pd.Timestamp("2026-08-02")]

    assert (int(r.room_sold), int(r.comp), int(r.house_use)) == (1, 1, 1)


def test_site_specific_comp_and_house_use_codes_are_recognised(availability):
    av = availability([_row("2026-08-03", "2026-08-02", "E1", segment="COMPLIMENTAR"),
                       _row("2026-08-03", "2026-08-02", "E2", segment="HOUSE"),
                       _row("2026-08-03", "2026-08-02", "E3")])
    r = av.loc[pd.Timestamp("2026-08-02")]

    assert (int(r.room_sold), int(r.comp), int(r.house_use)) == (1, 1, 1)


def test_a_future_night_is_still_taken_from_the_latest_snapshot(availability):
    """Forecast is unchanged: it reads as_of == config.as_of_date, here 2026-08-05."""
    av = availability([_row(AS_OF_LAST_STATE, "2026-08-20", "E1"),
                       _row("2026-08-04", "2026-08-20", "E2")])

    assert _sold(av, "2026-08-20") == 1, "only the newest snapshot feeds the forecast"


def test_a_night_beyond_as_of_is_not_treated_as_an_actual(availability):
    """Guards the boundary: 2026-08-06 is after as_of, so it is forecast, not actual."""
    av = availability([_row("2026-08-04", "2026-08-06", "E1")])

    assert _sold(av, "2026-08-06") == 0, "not in the as_of == as_of_date forecast snapshot"


# ---- actual_forecast_dates ----
# as_of must reach the horizon window as a real datetime. A year the hotel had no data
# gives an object-dtype column, and fillna(0) turns any NaT into the int 0 - both kill .dt.

GROUP_ANF, SITE_ANF, YEAR_ANF = "FSH", "FSPARK", 2022
KEYS = ["site_id", "year", "as_of", "stay_date", "market_segment", "rate_plan"]


@pytest.fixture
def api():
    instance = object.__new__(PMSTransform)
    instance.saved = []

    def _save(df, *_args):
        instance.saved.append(df)
        return True   # the real one returns False on a lost upload

    instance._save_grouped_csv = _save
    return instance


def _rows(as_of, stay_date, value_col, value) -> pd.DataFrame:
    return pd.DataFrame([{
        "site_id": SITE_ANF, "year": YEAR_ANF, "as_of": as_of, "stay_date": stay_date,
        "market_segment": "FIT", "rate_plan": "RACK", value_col: value,
    }])


def _empty(value_col: str, untyped: bool) -> pd.DataFrame:
    """untyped=True is what an exploded-then-emptied frame really looks like."""
    if untyped:
        return pd.DataFrame(columns=KEYS + [value_col])
    return pd.DataFrame({**{k: pd.Series(dtype="object") for k in KEYS},
                         value_col: pd.Series(dtype="float64")})


def test_a_year_with_no_data_at_all_does_not_raise(api):
    """FSPARK 2022: the hotel was not live yet, so every frame is empty and untyped."""
    assert api.process_actual_forecast(
        GROUP_ANF, SITE_ANF,
        _empty("room_sold", untyped=True),
        _empty("revenue_net", untyped=True),
        _empty("revenue_net", untyped=True),
        YEAR_ANF,
    ) is True


def test_a_year_with_no_data_saves_nothing(api):
    api.process_actual_forecast(GROUP_ANF, SITE_ANF, _empty("room_sold", True),
                                _empty("revenue_net", True), _empty("revenue_net", True), YEAR_ANF)
    assert api.saved == []


def test_a_null_as_of_does_not_flip_the_column_to_object(api):
    """fillna(0) across the whole frame turns a NaT into the integer 0, and .dt then raises."""
    rmsold = pd.concat([_rows("2022-06-01", "2022-06-10", "room_sold", 2),
                        _rows(None, "2022-06-11", "room_sold", 1)], ignore_index=True)

    assert api.process_actual_forecast(GROUP_ANF, SITE_ANF, rmsold,
                                       _empty("revenue_net", True),
                                       _empty("revenue_net", True), YEAR_ANF) is True


def test_string_dates_are_parsed_like_stay_date_already_is(api):
    """as_of arrives as text from parquet; stay_date is already coerced three lines above."""
    rmsold = _rows("2022-06-01", "2022-06-10", "room_sold", 2)
    a_rev = _rows("2022-06-01", "2022-06-10", "revenue_net", 250.0)

    api.process_actual_forecast(GROUP_ANF, SITE_ANF, rmsold, a_rev,
                                _empty("revenue_net", True), YEAR_ANF)

    assert len(api.saved) == 1
    assert pd.api.types.is_datetime64_any_dtype(api.saved[0]["as_of"])


def test_rows_inside_the_twelve_month_horizon_survive(api):
    rmsold = _rows("2022-06-01", "2022-06-10", "room_sold", 2)
    a_rev = _rows("2022-06-01", "2022-06-10", "revenue_net", 250.0)

    api.process_actual_forecast(GROUP_ANF, SITE_ANF, rmsold, a_rev, _empty("revenue_net", True), YEAR_ANF)

    saved = api.saved[0]
    assert list(saved["room_sold"]) == [2]
    assert list(saved["revenue_net"]) == [250.0]


def test_a_stay_date_beyond_the_horizon_is_dropped(api):
    """A tour block booked years out must not leak past the display range."""
    rmsold = _rows("2022-06-01", "2024-06-10", "room_sold", 2)

    api.process_actual_forecast(GROUP_ANF, SITE_ANF, rmsold, _empty("revenue_net", True),
                                _empty("revenue_net", True), YEAR_ANF)

    assert api.saved == []


# ---- year_window ----
# Year-windowed as_of spans: the backfill's memory fix, and proof it changes no results.

CURRENT_YEAR = config.this_year.year


def spans(mins, maxs, year):
    """Call the helper the way roompicks/fintrans do, and flatten to comparable strings."""
    out = Transform._as_of_spans(pd.Series(pd.to_datetime(mins)),
                                 pd.Series(pd.to_datetime(maxs)), year)
    return [[str(d.date()) for d in span] for span in out]


def old_way(mins, maxs, year):
    """The pre-fix behaviour: callers clipped as_of_max to as_of_date, exploded the whole
    span, then dropped the off-year rows afterwards."""
    mins = pd.Series(pd.to_datetime(mins))
    maxs = pd.Series(pd.to_datetime(maxs)).clip(upper=pd.Timestamp(config.as_of_date))
    built = [pd.date_range(s, e, freq='D') if pd.notna(e) else [s] for s, e in zip(mins, maxs)]
    df = pd.DataFrame({'as_of': built}).explode('as_of').dropna(subset=['as_of'])
    kept = df[pd.to_datetime(df['as_of']).dt.year == year]['as_of']
    return sorted(str(pd.Timestamp(d).date()) for d in kept)


# ── clipping ────────────────────────────────────────────────────────────

def test_a_span_crossing_several_years_is_trimmed_to_the_target_year():
    """A 2022 booking still unchanged in 2026 spans ~1300 days. Exploding all of them and
    filtering after is what committed 22GB and drove the machine into the pagefile."""
    out = spans(["2022-11-30"], ["2024-01-02"], 2023)

    assert out[0][0] == "2023-01-01"
    assert out[0][-1] == "2023-12-31"
    assert len(out[0]) == 365


def test_a_span_entirely_before_the_target_year_yields_nothing():
    assert spans(["2022-01-01"], ["2022-06-30"], 2024) == [[]]


def test_a_span_entirely_after_the_target_year_yields_nothing():
    assert spans(["2025-01-01"], ["2025-06-30"], 2023) == [[]]


def test_the_span_never_runs_past_as_of_date_in_the_current_year():
    """as_of is a snapshot date; a row dated after yesterday has no data behind it."""
    out = spans([f"{CURRENT_YEAR}-01-01"], [f"{CURRENT_YEAR}-12-31"], CURRENT_YEAR)

    assert out[0][-1] == str(config.as_of_date.date())


def test_a_missing_as_of_max_collapses_to_the_single_as_of_min_day():
    """roompicks falls back to [min] when departure is unparseable; keep that behaviour."""
    assert spans(["2023-05-04"], [None], 2023) == [["2023-05-04"]]


def test_a_missing_as_of_max_outside_the_target_year_is_dropped():
    assert spans(["2023-05-04"], [None], 2024) == [[]]


def test_a_missing_as_of_min_yields_nothing():
    """An unparseable system_date has no snapshot date to attribute rooms or revenue to."""
    assert spans([None], ["2023-06-01"], 2023) == [[]]


def test_rows_are_clipped_independently():
    out = spans(["2022-12-30", "2023-06-01"], ["2023-01-02", "2023-06-03"], 2023)

    assert out == [["2023-01-01", "2023-01-02"],
                   ["2023-06-01", "2023-06-02", "2023-06-03"]]


# ── equivalence with the behaviour it replaces ──────────────────────────

@pytest.mark.parametrize("year", [2022, 2023, CURRENT_YEAR])
def test_clipping_keeps_exactly_the_dates_the_old_filter_kept(year):
    """The whole point: bounded memory, identical output. If these ever diverge the
    backfill silently writes different numbers than the daily run."""
    mins = ["2022-01-15", "2022-11-30", "2023-06-01", f"{CURRENT_YEAR}-02-01", "2024-03-03"]
    maxs = ["2022-03-20", "2024-01-02", None, f"{CURRENT_YEAR}-12-31", "2024-03-03"]

    flat = sorted(d for span in spans(mins, maxs, year) for d in span)

    assert flat == old_way(mins, maxs, year)


# ── which years a run covers ────────────────────────────────────────────

def test_the_daily_run_covers_only_the_current_year():
    assert Transform(current_year_only=True).years == [CURRENT_YEAR]


def test_a_backfill_covers_every_year_the_raw_extract_holds():
    """api_backfill_data.FROM_DATE is 2022-01-01, so 2022 is the earliest year with input."""
    assert Transform(current_year_only=False).years == list(range(2022, CURRENT_YEAR + 1))


def test_an_explicit_year_list_wins_so_a_failed_year_can_be_rerun_alone():
    assert Transform(current_year_only=False, years=[2024]).years == [2024]


# ---- horizon_thirteen_months ----
# 13 months from the as_of month start: 2026-09-01 reports stay dates to 2027-09-30.
# One wider than the dashboard on purpose, so pickup has last month to compare against.

SITE_HORIZON, GROUP_HORIZON = "FSRIVER", "FSH"
AS_OF_HORIZON = datetime(2026, 9, 1)
YEAR_HORIZON = AS_OF_HORIZON.year


@pytest.fixture
def frozen(monkeypatch):
    """as_of drives the window, so it is pinned: a live clock moves every boundary here."""
    monkeypatch.setattr(config, "as_of_date", AS_OF_HORIZON)
    monkeypatch.setattr(config, "this_month", datetime(YEAR_HORIZON, 9, 1))
    monkeypatch.setattr(config, "this_year", datetime(YEAR_HORIZON, 1, 1))


# --- the window itself ---

def test_the_window_spans_thirteen_months():
    month_start = pd.Timestamp("2026-09-01")

    assert month_start + Transform._HORIZON == pd.Timestamp("2027-10-01")


def test_the_last_reported_day_is_the_end_of_the_thirteenth_month():
    """The window is half-open, so the last day inside it is one day before the end."""
    end = pd.Timestamp("2026-09-01") + Transform._HORIZON

    assert end - pd.Timedelta(days=1) == pd.Timestamp("2027-09-30")


@pytest.mark.parametrize("month_start, last_day", [
    ("2026-01-01", "2027-01-31"),
    ("2026-09-01", "2027-09-30"),
    ("2026-12-01", "2027-12-31"),
    ("2027-02-01", "2028-02-29"),      # a leap February, reached from a non-leap year
])
def test_every_snapshot_month_reaches_the_end_of_its_thirteenth(month_start, last_day):
    end = pd.Timestamp(month_start) + Transform._HORIZON

    assert end - pd.Timedelta(days=1) == pd.Timestamp(last_day)


# --- what a real booking produces, end to end ---

def _long_stay_booking() -> dict:
    """One booking that outruns any window, so the cut is the window and not the data."""
    return {
        "time": f"{YEAR_HORIZON}-09-01T10:00:00Z",
        "data.SiteId": SITE_HORIZON,
        "data.EntityId": "E1",
        "data.Reference": "BR-E1",
        "data.RoomPick.RoomBlockRef": "None",
        "data.RoomPick.BookingType": "Bedroom",
        "data.RoomPick.StatusCode": "OK",
        "data.RoomPick.MediaSource": "WEB",
        "data.RoomPick.RateLines": [{
            "From": f"{YEAR_HORIZON}-09-01", "To": f"{YEAR_HORIZON + 2}-06-01", "RatePlanCode": "RACK",
            "MarketSegment": "FIT", "Guests": {"Adults": 2},
            "Revenue": [{"RevenueTypeLongDescription": "Accommodation",
                         "AmountBeforeTax": 1000.0}],
        }],
    }


@pytest.fixture
def saved_forecast(frozen) -> pd.DataFrame:
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP_HORIZON}_{SITE_HORIZON}_roompicks": pd.DataFrame([_long_stay_booking()]),
        f"{GROUP_HORIZON}_{SITE_HORIZON}_statuscodes": pd.DataFrame([{"data.Details.Code": "OK", "data.Details.StatusCodeId": 104}]),
    }
    captured = {}

    def _capture(df, report_name, group_id, site_id, year):
        captured.setdefault(report_name, []).append(df.copy())
        return True

    api._save_grouped_csv = _capture
    anf_rmsold, a_sleepers, f_rev = api.roompicks(GROUP_HORIZON, SITE_HORIZON, empty_f_block(), YEAR_HORIZON)
    a_rev = pd.DataFrame(columns=["site_id", "year", "as_of", "stay_date",
                                  "market_segment", "rate_plan", "revenue_net"])
    api.process_actual_forecast(GROUP_HORIZON, SITE_HORIZON, anf_rmsold, a_rev, f_rev, YEAR_HORIZON)
    return pd.concat(captured["actual forecast"], ignore_index=True)


def test_the_september_snapshot_reaches_the_end_of_next_september(saved_forecast):
    """The worked example from the request, read off the saved file."""
    september = saved_forecast[saved_forecast["as_of"] == pd.Timestamp("2026-09-01")]

    assert september["stay_date"].min() == pd.Timestamp("2026-09-01")
    assert september["stay_date"].max() == pd.Timestamp("2027-09-30")


def test_a_september_snapshot_covers_every_day_with_no_gaps(saved_forecast):
    """395 days: 2026-09-01 to 2027-09-30 inclusive. A stay that long must be continuous."""
    september = saved_forecast[saved_forecast["as_of"] == pd.Timestamp("2026-09-01")]
    days = pd.to_datetime(september["stay_date"]).drop_duplicates()

    assert len(days) == 395
    assert set(days) == set(pd.date_range("2026-09-01", "2027-09-30", freq="D"))


def test_no_snapshot_reports_past_its_own_thirteenth_month(saved_forecast):
    """Every as_of in the file, not just September: the window travels with the snapshot."""
    month_start = saved_forecast["as_of"].dt.to_period("M").dt.to_timestamp()

    assert (saved_forecast["stay_date"] < month_start + Transform._HORIZON).all()
    assert (saved_forecast["stay_date"] >= month_start).all()
