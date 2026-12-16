"""The reservation report: one row per bedroom pick and one per held block,
each in its latest state with its whole value."""

import json

import pandas as pd
import pytest

import config
from process.api_transform_data import PMSTransform

GROUP, SITE = "GRP", "SITE1"
TODAY = "2026-05-31"


def _lines(*lines) -> str:
    return json.dumps([{"From": f, "To": t, "RatePlanCode": "BAR", "MarketSegment": "OTA",
                        "Guests": {"Adults": 2}, "Revenue": rev} for f, t, rev in lines])


def _rev(group, code, net):
    return {"RevenueTypeGroup": group, "AnalysisCode": code, "AmountBeforeTax": net}


def _pick(ref, when, lines, *, status="CONF", btype="Bedroom", block="None",
          cancel="None", source="None", agent="None", n=1,
          created="2026-05-01T10:00:00"):
    return {"time": when, "data.SiteId": SITE, "data.EntityId": f"{ref}/{n}", "data.Reference": ref,
            "data.RoomPick.RoomBlockRef": block, "data.RoomPick.CreationDate": created,
            "data.RoomPick.BookingType": btype, "data.RoomPick.StatusCode": status,
            "data.RoomPick.MediaSource": "WEB", "data.RoomPick.RateLines": lines,
            "data.RoomPick.CancellationDateUtc": cancel,
            "data.RoomPick.SourceName": source, "data.RoomPick.AgentName": agent}


def _header(ref, when, status, **extra):
    row = {"SiteId": SITE, "AllotmentRef": ref, "Status": status, "PackageCode": "GRPBB",
           "SourceCode": "TOUR", "MediaCode": "EMAIL", "Time": when, "Description": "Test Group",
           "CreatedTimeStampUTC": "2026-04-01T09:00:00", "CancelTimeStampUTC": "None",
           "DateArrive": "2026-06-15T00:00:00",
           "DateDepart": "2026-06-17T00:00:00"}
    return {**row, **extra}


def _held(ref, as_of, stay, rooms, accom, fnb=0.0):
    return {"site_id": SITE, "year": 2026, "as_of": pd.Timestamp(as_of),
            "stay_date": pd.Timestamp(stay), "market_segment": "TOUR", "rate_plan": "GRPBB",
            "media_source": "EMAIL", "allotment_ref": ref, "room_sold": rooms,
            "revenue_net": accom, "fnb_net": fnb, "mod_net": 0.0}


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(TODAY))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP}_{SITE}_roompicks": pd.DataFrame([
            _pick("BK0001", "2026-05-01T10:00:00Z",
                  _lines(("2026-06-10", "2026-06-11", [_rev("Accommodation", "ACCOM", 50.0)]))),
            # the latest version wins: two nights, with breakfast and a spa treatment
            _pick("BK0001", "2026-05-02T10:00:00Z",
                  _lines(("2026-06-10", "2026-06-12", [_rev("Accommodation", "ACCOM", 200.0),
                                                       _rev("FoodAndDrink", "BFAST", 20.0),
                                                       _rev("Other", "SPA_TREAT", 10.0)])),
                  source="StayFinder", agent="Test Travel Ltd"),
            _pick("BK0002", "2026-05-03T23:30:00Z",
                  _lines(("2026-06-20", "2026-06-21", [_rev("Accommodation", "ACCOM", 90.0)])),
                  status="CAN", cancel="2026-05-03T23:30:00+00:00"),
            _pick("BK0003", "2026-05-05T10:00:00Z",
                  _lines(("2026-06-15", "2026-06-16", [_rev("Accommodation", "ACCOM", 80.0)])),
                  block="GA0001"),
            # two more rooms from the same group: one alike, one added later and cancelled
            _pick("BK0003", "2026-05-05T11:00:00Z",
                  _lines(("2026-06-15", "2026-06-16", [_rev("Accommodation", "ACCOM", 80.0)])),
                  block="GA0001", n=2),
            _pick("BK0003", "2026-05-06T10:00:00Z",
                  _lines(("2026-06-15", "2026-06-16", [_rev("Accommodation", "ACCOM", 80.0)])),
                  block="GA0001", n=3, status="CAN", cancel="2026-05-06T10:00:00+00:00",
                  created="2026-05-06T09:00:00"),
            _pick("BK0004", "2026-05-05T10:00:00Z",
                  _lines(("2026-06-15", "2026-06-16", [_rev("Accommodation", "ACCOM", 1.0)])),
                  btype="NRA"),
        ]),
        f"{GROUP}_{SITE}_statuscodes": pd.DataFrame({
            "data.Details.StatusCodeId": [1, 104, 9004],
            "data.Details.Code": ["CONF", "CHKO", "GCONF"]}),
        f"{GROUP}_{SITE}_statusnames": pd.DataFrame({
            "data.Details.StatusCodeId": [9004, 102],
            "data.Details.Description": ["Group Confirmed", "Cancelled"]}),
        f"{GROUP}_{SITE}_allotments": pd.DataFrame([
            _header("GA0001", "2026-04-01T09:00:00Z", 9004),
            _header("GA0002", "2026-04-01T09:00:00Z", 9004),
            _header("GA0002", "2026-05-20T09:00:00Z", 102,
                    CancelTimeStampUTC="2026-05-20T09:00:00Z"),
        ]),
    }
    f_block = pd.DataFrame([
        _held("GA0001", "2026-05-30", "2026-06-15", 6, 600.0, 60.0),   # older state
        _held("GA0001", TODAY, "2026-06-15", 5, 500.0, 50.0),
        _held("GA0001", TODAY, "2026-06-16", 5, 500.0, 50.0),
        _held("GA0001", "2026-05-19", "2026-05-20", 4, 400.0),          # a night already past
        _held("GA0002", "2026-05-19", "2026-06-01", 3, 300.0),          # value at its cancel
    ])
    return api.reservation(GROUP, SITE, f_block)


def _row(report, ref, kind="booking"):
    rows = report[(report.record_type == kind) & (report.book_ref == ref)]
    assert len(rows) == 1, f"{ref} should be one row"
    return rows.iloc[0]


def test_a_booking_is_one_row_with_its_whole_stay_from_its_latest_version(report):
    row = _row(report, "BK0001")
    assert row.pick_id == "BK0001/1"
    assert (row.arrival, row.departure) == (pd.Timestamp("2026-06-10"), pd.Timestamp("2026-06-12"))
    assert row.room_sold == 2, "room nights: one room for two nights"
    assert (row.accom_revenue, row.fnb_revenue, row.mod_revenue) == (200.0, 20.0, 10.0)
    assert (row.source_name, row.agent_name) == ("StayFinder", "Test Travel Ltd")


def test_a_cancelled_booking_keeps_its_value_and_the_uk_cancel_date(report):
    row = _row(report, "BK0002")
    assert row.booking_status == "CAN"
    assert row.cancel_date == pd.Timestamp("2026-05-04")   # 23:30 UTC is past midnight BST
    assert row.accom_revenue == 90.0


def _pick_row(report, pick_id):
    rows = report[report.pick_id == pick_id]
    assert len(rows) == 1, f"{pick_id} should be one row"
    return rows.iloc[0]


def test_a_picked_up_room_names_its_group(report):
    row = _pick_row(report, "BK0003/1")
    assert row.block_ref == "GA0001" and row.group_name == "Test Group"
    assert row.block_status_name == "Group Confirmed"


def test_a_non_bedroom_pick_is_left_out(report):
    assert report[report.book_ref == "BK0004"].empty


def test_each_pick_appears_once(report):
    picks = report[report.record_type == "booking"]
    assert picks.pick_id.notna().all() and picks.pick_id.is_unique


def test_every_room_in_a_group_is_its_own_row(report):
    rooms = report[(report.record_type == "booking") & (report.block_ref == "GA0001")]
    assert sorted(rooms.pick_id) == ["BK0003/1", "BK0003/2", "BK0003/3"]
    assert _pick_row(report, "BK0003/3").booking_status == "CAN"


def test_a_room_added_to_a_group_later_keeps_the_day_it_was_booked(report):
    """The PMS lists such a room as new on its own day, not the group's."""
    assert _pick_row(report, "BK0003/3").created_date == pd.Timestamp("2026-05-06")
    assert _pick_row(report, "BK0003/1").created_date == pd.Timestamp("2026-05-01")


def test_the_block_row_carries_the_groups_dates(report):
    row = _row(report, "GA0001", "block")
    assert row.created_date == pd.Timestamp("2026-04-01")
    assert row.last_update == pd.Timestamp("2026-05-06"), "the latest pickup counts"


def test_a_single_booking_keeps_its_own_last_change(report):
    assert _row(report, "BK0001").last_update == pd.Timestamp("2026-05-02")


def test_a_live_block_sums_its_held_rooms_on_future_nights_as_of_today(report):
    row = _row(report, "GA0001", "block")
    assert row.room_sold == 10, "the night already past and the older state are left out"
    assert (row.accom_revenue, row.fnb_revenue) == (1000.0, 100.0)
    assert pd.isna(row.source_name) and pd.isna(row.agent_name), "a block has no source or agent"
    assert pd.isna(row.cancel_date) and pd.isna(row.pick_id)


def test_a_cancelled_block_keeps_its_rooms_as_they_stood_before_the_cancel(report):
    row = _row(report, "GA0002", "block")
    assert row.room_sold == 3 and row.accom_revenue == 300.0
    assert row.cancel_date == pd.Timestamp("2026-05-20")
    assert row.block_status_name == "Cancelled"


def test_the_report_has_the_agreed_columns(report):
    assert list(report.columns) == PMSTransform.RESERVATION_COLS


def test_files_are_split_by_the_year_each_reservation_was_made(monkeypatch):
    api = object.__new__(PMSTransform)
    saved = {}

    class _SP:
        def upload_bytes(self, data, dest, name):
            saved[name] = data.decode("utf-8")

    api.sp = _SP()
    res = pd.DataFrame({c: [None, None] for c in PMSTransform.RESERVATION_COLS})
    res["created_date"] = [pd.Timestamp("2025-12-30"), pd.NaT]
    res["arrival"] = [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-03-01")]
    monkeypatch.setattr(api, "reservation", lambda *a: res)
    monkeypatch.setitem(config.paths, "trans_dir", "trans")
    assert api.process_reservation(GROUP, SITE, None)
    assert sorted(saved) == [f"{SITE} reservation 2025.csv", f"{SITE} reservation 2026.csv"]


def test_created_and_cancel_dates_are_written_as_dates_like_arrival(report):
    row = _row(report, "BK0002")
    assert row.created_date == pd.Timestamp("2026-05-01")
    line = report[report.book_ref == "BK0002"].to_csv(index=False).splitlines()[1]
    assert ",2026-05-01," in line and ",2026-05-04," in line and ":" not in line
