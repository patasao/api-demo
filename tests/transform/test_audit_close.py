"""api_transform_data.py: the audit close, latest-wins transactions and cancellation echoes."""

import pandas as pd
import pytest

from process.api_transform_data import PMSTransform, Transform
from process.api_transform_data import Transform


# ---- audit_close ----
# Each night's PMS business day ends at its audit close, read off the burst of room charges
# the audit posts as AUTO. A change after the close belongs to the next day.

GROUP, SITE = "GRP", "SITE1"


def _audit_posting(trans_id, night, utc, operator="AUTO", item_type=100) -> dict:
    return {"data.Details.TransId": trans_id, "data.Details.AttributableDate": f"{night}T00:00:00",
            "data.Details.EntryType": 100, "data.Details.ItemType": item_type,
            "data.Details.OperatorCode": operator, "eventTime": f"{utc}Z"}


def _burst(night, utc_start, size=20, first_id=1) -> list:
    start = pd.Timestamp(utc_start)
    return [_audit_posting(first_id + i, night, (start + pd.Timedelta(seconds=3 * i)).isoformat())
            for i in range(size)]


def _api(postings) -> PMSTransform:
    api = object.__new__(PMSTransform)
    api.cleaned_df = {f"{GROUP}_{SITE}_fintrans": pd.DataFrame(postings)}
    return api


def _day(api, utc) -> str:
    return str(api._business_date(pd.Series(pd.to_datetime([utc])), GROUP, SITE).iloc[0])


# ── reading the close ───────────────────────────────────────────────────

def test_the_close_is_the_start_of_the_audits_room_charge_burst():
    closes = Transform._detect_closes(pd.DataFrame(_burst("2025-10-19", "2025-10-20 02:05:10")))
    assert closes[pd.Timestamp("2025-10-19")] == pd.Timestamp("2025-10-20 02:05:10")


def test_a_stray_auto_posting_does_not_move_the_close():
    postings = _burst("2026-01-01", "2026-01-01 23:00:05") + [
        _audit_posting(900, "2026-01-01", "2026-01-02 10:23:00")]
    closes = Transform._detect_closes(pd.DataFrame(postings))
    assert closes[pd.Timestamp("2026-01-01")] == pd.Timestamp("2026-01-01 23:00:05")


def test_an_earlier_auto_burst_does_not_pass_for_the_audit():
    """Room charges posted as AUTO in the evening, then the real audit at 03:03: the bigger
    evening burst once took the close, and the night lost every later posting."""
    postings = _burst("2026-01-30", "2026-01-30 19:17:40", size=8) +         _burst("2026-01-30", "2026-01-31 03:03:10", size=7, first_id=100)
    closes = Transform._detect_closes(pd.DataFrame(postings))
    assert closes[pd.Timestamp("2026-01-30")] == pd.Timestamp("2026-01-31 03:03:10")


def _usual_nights(first, last):
    nights = pd.date_range(first, last, freq="D")
    return [p for i, n in enumerate(nights)
            for p in _burst(n.strftime("%Y-%m-%d"), f"{(n + pd.Timedelta(days=1)):%Y-%m-%d} 03:05:00",
                            first_id=1000 * (i + 1))]


def test_room_charges_posted_in_the_evening_do_not_close_the_day():
    """Charges posted ahead at 18:30; the audit still ran at 03:00 and posted the last two."""
    postings = _usual_nights("2025-11-01", "2025-11-07") + _burst("2025-11-08", "2025-11-08 18:30:10") + [
        _audit_posting(900 + i, "2025-11-08", f"2025-11-09 03:00:0{i}") for i in range(2)]
    closes = Transform._detect_closes(pd.DataFrame(postings))
    assert closes[pd.Timestamp("2025-11-08")] == pd.Timestamp("2025-11-09 03:00:00")


def test_an_early_posting_with_no_later_audit_posting_uses_the_usual_close():
    postings = _usual_nights("2025-11-01", "2025-11-07") + _burst("2025-11-08", "2025-11-08 21:00:10")
    api = _api(postings)
    assert _day(api, "2025-11-08 22:00:00") == "2025-11-08"
    assert _day(api, "2025-11-09 03:10:00") == "2025-11-09"


def test_only_the_audits_own_room_charges_count():
    postings = [_audit_posting(i, "2025-10-19", "2025-10-20 01:00:00", operator="FRONTDESK") for i in range(30)]
    postings += [_audit_posting(100 + i, "2025-10-19", "2025-10-20 01:30:00", item_type=0) for i in range(30)]
    assert Transform._detect_closes(pd.DataFrame(postings)).empty


# ── the business day ────────────────────────────────────────────────────

def test_a_booking_after_the_close_belongs_to_the_next_day():
    """Booked 03:49 UK, after the 03:05 close: the PMS files it under the 20th."""
    api = _api(_burst("2025-10-19", "2025-10-20 02:05:10"))
    assert _day(api, "2025-10-20 02:49:12") == "2025-10-20"
    assert _day(api, "2025-10-20 02:04:00") == "2025-10-19"


def test_an_evening_close_sends_later_bookings_to_the_next_day():
    api = _api(_burst("2026-09-29", "2026-09-29 22:00:05"))
    assert _day(api, "2026-09-29 21:59:00") == "2026-09-29"
    assert _day(api, "2026-09-29 22:30:00") == "2026-09-30"


def test_a_late_close_keeps_the_morning_on_the_night_before():
    api = _api(_burst("2025-06-20", "2025-06-21 06:22:00"))
    assert _day(api, "2025-06-21 05:00:00") == "2025-06-20"


def test_a_night_without_a_burst_uses_the_sites_usual_close():
    api = _api(_burst("2025-10-18", "2025-10-19 02:05:00") + _burst("2025-10-20", "2025-10-21 02:05:00", first_id=100))
    assert _day(api, "2025-10-20 02:00:00") == "2025-10-19"
    assert _day(api, "2025-10-20 02:10:00") == "2025-10-20"


def test_with_no_bursts_at_all_the_close_is_three_in_the_morning_uk():
    api = _api([])
    assert _day(api, "2026-07-25 01:59:00") == "2026-07-24"   # 02:59 BST
    assert _day(api, "2026-07-25 02:10:00") == "2026-07-25"   # 03:10 BST
    assert _day(api, "2026-01-15 03:10:00") == "2026-01-15"   # 03:10 GMT


def test_a_missing_time_stays_missing():
    api = _api(_burst("2025-10-19", "2025-10-20 02:05:10"))
    out = api._business_date(pd.Series(pd.to_datetime(["2025-10-20 10:00", None])), GROUP, SITE)
    assert pd.isna(out.iloc[1])


# ── the actuals cut ─────────────────────────────────────────────────────

def test_actuals_read_a_late_closing_night_up_to_its_own_close():
    """Closed 07:22 that night: a 06:30 charge was in the snapshot, a fixed 04:00 cut lost it."""
    api = _api(_burst("2025-06-20", "2025-06-21 06:22:00"))
    df = pd.DataFrame({"data.Details.AttributableDate": ["2025-06-20T00:00:00"] * 2,
                       "eventTime": ["2025-06-21T05:30:00Z", "2025-06-21T08:00:00Z"]})
    assert api._before_audit_close(df, GROUP, SITE).tolist() == [True, False]


# ---- fintrans_latest_wins ----
# One row per TransId: newest event wins, SentToEventGrid only breaks a tie. Ranking the
# flag above recency kept FSRIVER 741033 on FS327418 after it moved to FS326989.

T0 = pd.Timestamp("2025-10-22 12:28:30")


def _events_fintrans(rows) -> pd.DataFrame:
    """(trans_id, when, book_ref, status, sent_to_event_grid) per raw event."""
    return pd.DataFrame([{
        "data.Details.TransId": trans,
        "eventTime": when,
        "data.Details.BookRef": ref,
        "data.Details.Status": status,
        "data.Details.SentToEventGrid": sent,
    } for trans, when, ref, status, sent in rows])


def _kept_fintrans(df: pd.DataFrame) -> pd.DataFrame:
    return Transform._one_row_per_trans(df).set_index("data.Details.TransId")


# --- the reported discrepancies ---

def test_a_charge_moved_to_another_booking_reports_the_new_one():
    """741033: created on FS327418, moved to FS326989 thirteen seconds later."""
    df = _events_fintrans([(741033, T0, "FS327418", 0, True),
                  (741033, T0 + pd.Timedelta("13s"), "FS326989", 0, False),
                  (741033, T0 + pd.Timedelta("1d"), "FS326989", 300, False)])

    kept = _kept_fintrans(df)
    assert kept.loc[741033, "data.Details.BookRef"] == "FS326989"
    assert kept.loc[741033, "data.Details.Status"] == 300


def test_a_later_unsent_row_beats_an_earlier_sent_one():
    """The whole bug in one line: the flag must not outrank the clock."""
    df = _events_fintrans([(1, T0, "OLD", 0, True),
                  (1, T0 + pd.Timedelta("1s"), "NEW", 0, False)])

    assert _kept_fintrans(df).loc[1, "data.Details.BookRef"] == "NEW"


def test_a_deletion_arriving_later_is_the_state_that_survives():
    df = _events_fintrans([(1, T0, "REF", 0, True),
                  (1, T0 + pd.Timedelta("7h"), "REF", 500, False)])

    assert _kept_fintrans(df).loc[1, "data.Details.Status"] == 500


# --- the tie-break the flag still earns ---

def test_at_the_same_timestamp_the_sent_row_wins():
    """the PMS pushes duplicates on one timestamp; the sent one is the real state."""
    df = _events_fintrans([(1, T0, "UNSENT", 0, False),
                  (1, T0, "SENT", 0, True)])

    assert _kept_fintrans(df).loc[1, "data.Details.BookRef"] == "SENT"


def test_a_null_flag_loses_the_tie_to_a_sent_row():
    df = _events_fintrans([(1, T0, "NULL", 0, None),
                  (1, T0, "SENT", 0, True)])

    assert _kept_fintrans(df).loc[1, "data.Details.BookRef"] == "SENT"


@pytest.mark.parametrize("flag", [False, None, True])
def test_with_one_flag_value_throughout_the_latest_row_wins(flag):
    df = _events_fintrans([(1, T0, "OLD", 0, flag),
                  (1, T0 + pd.Timedelta("1h"), "NEW", 0, flag)])

    assert _kept_fintrans(df).loc[1, "data.Details.BookRef"] == "NEW"


# --- shape ---

def test_each_transaction_is_reduced_to_exactly_one_row():
    df = _events_fintrans([(1, T0, "A", 0, True),
                  (1, T0 + pd.Timedelta("1s"), "A", 300, False),
                  (2, T0, "B", 0, True)])

    out = Transform._one_row_per_trans(df)

    assert len(out) == 2
    assert set(out["data.Details.TransId"]) == {1, 2}


def test_transactions_do_not_borrow_each_others_rows():
    df = _events_fintrans([(1, T0, "A", 0, True),
                  (2, T0 + pd.Timedelta("1h"), "B", 0, False)])

    kept = _kept_fintrans(df)

    assert kept.loc[1, "data.Details.BookRef"] == "A"
    assert kept.loc[2, "data.Details.BookRef"] == "B"


def test_a_single_event_survives_untouched():
    df = _events_fintrans([(1, T0, "A", 0, True)])

    assert _kept_fintrans(df).loc[1, "data.Details.BookRef"] == "A"


def test_the_helper_column_does_not_leak_into_the_output():
    df = _events_fintrans([(1, T0, "A", 0, True)])

    assert "_priority" not in Transform._one_row_per_trans(df).columns


def test_an_empty_frame_survives_fintrans():
    """A site whose sales or payments filter matches nothing still has to transform."""
    df = _events_fintrans([(1, T0, "A", 0, True)]).iloc[:0]

    assert Transform._one_row_per_trans(df).empty


def test_the_source_frame_is_not_modified_fintrans():
    df = _events_fintrans([(1, T0, "A", 0, True),
                  (1, T0 + pd.Timedelta("1s"), "B", 0, False)])
    before = df.copy()

    Transform._one_row_per_trans(df)

    pd.testing.assert_frame_equal(df, before)


# ---- cancel_echo ----
# 2026/07/01 FSRIVER FS336519: 1 room cancelled, 15 CONF picks written 0.53s later and
# never touched. Every site hold 22 such picks; the nearest real rebooking is 66s out.

CANCEL = pd.Timestamp("2026-07-01 15:51:54.476535600")
REF, OTHER = "FS336519", "FS399999"


def _events_cancel(rows) -> pd.DataFrame:
    """(entity, time, own_cancel_stamp) per raw event, as roompicks sees them."""
    return pd.DataFrame([{
        "data.Reference": ref,
        "data.EntityId": entity,
        "time": pd.Timestamp(time),
        "data.RoomPick.CancellationDateUtc": cancel,
    } for ref, entity, time, cancel in rows])


def _kept_cancel(df: pd.DataFrame) -> set:
    return set(Transform._drop_cancel_echo(df)["data.EntityId"])


# --- the shape that started this ---

def test_picks_written_by_the_cancellation_are_dropped():
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL)]
                 + [(REF, f"{REF}/{n}", CANCEL + pd.Timedelta("0.5s"), "None")
                    for n in range(2, 17)])

    assert _kept_cancel(df) == {f"{REF}/1"}, "the 15 echo picks must go, the cancelled one stays"


def test_the_cancelled_pick_itself_is_left_for_the_status_filter():
    """This rule only removes echoes. A genuinely cancelled pick is dropped later by the
    AffectsAvailability filter, and removing it twice would hide which rule did it."""
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL)])

    assert _kept_cancel(df) == {f"{REF}/1"}


# --- what must survive ---

def test_a_rebooking_after_a_cancellation_survives():
    """The common case: a guest cancels and rebooks. 3,154 picks across every hotel do
    this, none of them sooner than 66 seconds after the cancellation."""
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("0.5s"), "None"),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("2d"), "None")])

    assert _kept_cancel(df) == {f"{REF}/1", f"{REF}/2"}


def test_a_pick_that_predates_the_cancellation_survives():
    """Booked before the cancellation, so it is business however quiet it goes after."""
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL - pd.Timedelta("1h"), "None")])

    assert _kept_cancel(df) == {f"{REF}/1", f"{REF}/2"}


def test_a_reference_that_was_never_cancelled_is_untouched():
    df = _events_cancel([(OTHER, f"{OTHER}/1", CANCEL, "None"),
                  (OTHER, f"{OTHER}/2", CANCEL + pd.Timedelta("0.5s"), "None")])

    assert _kept_cancel(df) == {f"{OTHER}/1", f"{OTHER}/2"}


def test_one_reference_being_cancelled_does_not_affect_another():
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("0.5s"), "None"),
                  (OTHER, f"{OTHER}/1", CANCEL + pd.Timedelta("0.5s"), "None")])

    assert _kept_cancel(df) == {f"{REF}/1", f"{OTHER}/1"}


# --- the window ---

@pytest.mark.parametrize("quiet, survives", [
    ("0.53s", False),      # the furthest real echo measured
    ("4.9s", False),
    ("5.1s", True),
    ("66s", True),         # the nearest real rebooking measured
])
def test_the_window_is_five_seconds(quiet, survives):
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("0.1s"), "None"),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta(quiet), "None")])

    assert (f"{REF}/2" in _kept_cancel(df)) is survives


# --- shapes the raw feed actually delivers ---

@pytest.mark.parametrize("null", ["None", "", "nan", None])
def test_every_flavour_of_missing_cancel_stamp_means_not_cancelled(null):
    """The extract's sanitiser stringifies nulls, and the reader fills an absent column
    with "None", so the null arrives in several shapes."""
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("0.5s"), null)])

    assert _kept_cancel(df) == {f"{REF}/1"}


def test_a_frame_without_the_column_at_all_passes_straight_through():
    """Older raw files predate the column. Losing the guard would fail every backfill."""
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL)]).drop(
        columns=["data.RoomPick.CancellationDateUtc"])

    out = Transform._drop_cancel_echo(df)

    assert len(out) == 1


def test_a_feed_with_no_cancellations_anywhere_is_unchanged():
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, "None"),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("1d"), "None")])

    pd.testing.assert_frame_equal(Transform._drop_cancel_echo(df), df)


def test_an_empty_frame_survives_cancel():
    df = _events_cancel([]).astype(object)

    assert Transform._drop_cancel_echo(df).empty


def test_the_source_frame_is_not_modified_cancel():
    df = _events_cancel([(REF, f"{REF}/1", CANCEL, CANCEL),
                  (REF, f"{REF}/2", CANCEL + pd.Timedelta("0.5s"), "None")])
    before = df.copy()

    Transform._drop_cancel_echo(df)

    pd.testing.assert_frame_equal(df, before)
