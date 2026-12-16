"""The reservation report: new bookings, cancellations, groups and company production."""

from datetime import date, datetime

import pandas as pd
import pytest

from dateutil.relativedelta import relativedelta

from dashboard.core import reservations as res
from dashboard.tabs import reservations as res_tab


DAY = date(2026, 11, 16)


def _row(**over) -> dict:
    """One booking, with everything filled in. Each test overrides what it cares about."""
    row = {
        "record_type": "booking", "book_ref": "R1", "pick_id": "R1/1",
        "block_ref": "", "group_name": "",
        "created_date": datetime(2026, 11, 16, 9, 30), "booking_status": "CONF",
        "block_status_name": "", "cancel_date": "", "cancel_ref": "",
        "arrival": date(2026, 11, 20), "departure": date(2026, 11, 23),
        "market_segment": "CORPORATE", "rate_plan": "RP1", "source_name": "Acme Ltd",
        "agent_name": "",
        "room_sold": 3, "accom_revenue": 300.0, "fnb_revenue": 60.0,
        "mod_revenue": 15.0,
    }
    row.update(over)
    return row


def _table(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows) or [_row()])


# ---- prepare ----

class TestTidyingTheFile:
    """Whatever the CSV holds, the rest of the module works on tidy columns."""

    def test_nothing_at_all_is_an_empty_table(self):
        assert res.prepare(None).empty

    def test_an_empty_table_still_has_every_column(self):
        assert list(res.prepare(None).columns)[:len(res.COLUMNS)] == list(res.COLUMNS)

    def test_a_missing_column_is_filled_in(self):
        thin = pd.DataFrame([{"book_ref": "R1", "arrival": "2026-11-20"}])
        assert "source_name" in res.prepare(thin).columns

    def test_the_readers_extra_column_is_dropped(self):
        out = res.prepare(_table(_row(source_file="x.csv")))
        assert "source_file" not in out.columns

    def test_dates_come_out_as_dates(self):
        out = res.prepare(_table(_row(arrival="2026-11-20")))
        assert out["arrival"].iloc[0] == pd.Timestamp("2026-11-20")

    def test_a_blank_date_is_not_a_date(self):
        out = res.prepare(_table(_row(cancel_date="")))
        assert pd.isna(out["cancel_date"].iloc[0])

    def test_money_comes_out_as_numbers(self):
        out = res.prepare(_table(_row(accom_revenue="300.50")))
        assert out["accom_revenue"].iloc[0] == 300.50

    def test_a_blank_money_cell_reads_as_zero(self):
        out = res.prepare(_table(_row(fnb_revenue="")))
        assert out["fnb_revenue"].iloc[0] == 0.0

    def test_the_reservation_value_adds_the_three_revenues(self):
        out = res.prepare(_table(_row(accom_revenue=300.0, fnb_revenue=60.0,
                                      mod_revenue=15.0)))
        assert out[res.VALUE].iloc[0] == 375.0


# ---- view 1 ----

class TestDailyNewReservations:
    """Individual bookings made on the chosen day."""

    def test_a_booking_made_that_day_is_shown(self):
        out = res.new_on(_table(), DAY)
        assert len(out) == 1

    def test_a_booking_made_another_day_is_not(self):
        out = res.new_on(_table(_row(created_date=datetime(2026, 11, 15, 9, 0))), DAY)
        assert out.empty

    def test_the_time_of_day_does_not_matter(self):
        out = res.new_on(_table(_row(created_date=datetime(2026, 11, 16, 23, 59))), DAY)
        assert len(out) == 1

    def test_a_cancelled_booking_is_left_out(self):
        out = res.new_on(_table(_row(booking_status="CAN")), DAY)
        assert out.empty

    def test_a_room_added_to_a_group_that_day_is_shown_with_its_group(self):
        """The PMS lists it as a new reservation, so the view does too."""
        out = res.new_on(_table(_row(group_name="Smith Wedding", block_ref="B1")), DAY)
        assert list(out["group_name"]) == ["Smith Wedding"]

    def test_a_block_row_is_left_out(self):
        """A block has no booking_status, so the cancelled filter alone would let it in."""
        out = res.new_on(_table(_row(record_type="block", booking_status="",
                                     pick_id="")), DAY)
        assert out.empty

    def test_the_columns_are_the_ones_asked_for(self):
        assert list(res.new_on(_table(), DAY).columns) == res.NEW_COLUMNS

    def test_the_value_column_is_there(self):
        assert res.new_on(_table(), DAY)[res.VALUE].iloc[0] == 375.0

    def test_an_empty_file_gives_an_empty_table_not_an_error(self):
        out = res.new_on(None, DAY)
        assert out.empty and list(out.columns) == res.NEW_COLUMNS


# ---- view 2 ----

class TestCancellations:
    """Individual bookings cancelled on the chosen day."""

    def cancelled(self, **over):
        row = {"booking_status": "CAN", "cancel_date": datetime(2026, 11, 16, 14, 0),
               "cancel_ref": "C1"}
        row.update(over)
        return _table(_row(**row))

    def test_a_booking_cancelled_that_day_is_shown(self):
        assert len(res.cancelled_on(self.cancelled(), DAY)) == 1

    def test_a_booking_cancelled_another_day_is_not(self):
        out = res.cancelled_on(
            self.cancelled(cancel_date=datetime(2026, 11, 15, 14, 0)), DAY)
        assert out.empty

    def test_a_live_booking_is_left_out(self):
        out = res.cancelled_on(_table(_row(booking_status="CONF")), DAY)
        assert out.empty

    def test_a_cancelled_booking_with_no_cancel_date_is_left_out(self):
        out = res.cancelled_on(self.cancelled(cancel_date=""), DAY)
        assert out.empty

    def test_a_cancelled_group_room_is_shown(self):
        out = res.cancelled_on(self.cancelled(group_name="Smith Wedding"), DAY)
        assert list(out["group_name"]) == ["Smith Wedding"]

    def test_a_block_row_is_left_out(self):
        out = res.cancelled_on(self.cancelled(record_type="block"), DAY)
        assert out.empty

    def test_the_columns_are_the_ones_asked_for(self):
        assert list(res.cancelled_on(self.cancelled(), DAY).columns) == res.CANCEL_COLUMNS

    def test_an_empty_file_gives_an_empty_table(self):
        assert res.cancelled_on(None, DAY).empty


# ---- view 3 ----

class TestGroupStatus:
    """Group blocks and the bookings taken from them, by arrival month."""

    def grouped(self, **over):
        row = {"group_name": "Smith Wedding", "block_ref": "B1"}
        row.update(over)
        return _row(**row)

    def test_a_group_arriving_that_month_is_shown(self):
        assert len(res.group_month(_table(self.grouped()), date(2026, 11, 1))) == 1

    def test_a_group_arriving_another_month_is_not(self):
        out = res.group_month(_table(self.grouped(arrival=date(2026, 12, 2))),
                              date(2026, 11, 1))
        assert out.empty

    def test_the_day_within_the_month_does_not_matter(self):
        out = res.group_month(_table(self.grouped(arrival=date(2026, 11, 30))),
                              date(2026, 11, 16))
        assert len(out) == 1

    def test_a_block_row_is_shown(self):
        out = res.group_month(
            _table(self.grouped(record_type="block", pick_id="", booking_status="",
                                block_status_name=9004)), date(2026, 11, 1))
        assert len(out) == 1

    def test_a_cancelled_group_booking_is_still_shown(self):
        """This view is about status, so a cancelled group is exactly what you look for."""
        out = res.group_month(self.grouped_frame(booking_status="CAN"),
                              date(2026, 11, 1))
        assert len(out) == 1

    def grouped_frame(self, **over):
        return _table(self.grouped(**over))

    def test_a_booking_with_no_group_is_left_out(self):
        out = res.group_month(_table(_row(group_name="", block_ref="")),
                              date(2026, 11, 1))
        assert out.empty

    def test_a_block_ref_with_no_name_still_counts_as_a_group(self):
        out = res.group_month(_table(_row(group_name="", block_ref="B1")),
                              date(2026, 11, 1))
        assert len(out) == 1

    def test_the_columns_are_the_ones_asked_for(self):
        out = res.group_month(_table(self.grouped()), date(2026, 11, 1))
        assert list(out.columns) == res.GROUP_COLUMNS

    def test_one_block_and_its_rooms_count_as_one_group(self):
        rows = _table(self.grouped(record_type="block", pick_id="", booking_status="",
                                   block_status_name=9004),
                      self.grouped(book_ref="R2", pick_id="R2/1"),
                      self.grouped(book_ref="R3", pick_id="R3/1"))
        assert res.group_count(res.group_month(rows, date(2026, 11, 1))) == 1

    def test_two_blocks_count_as_two_groups(self):
        rows = _table(self.grouped(),
                      self.grouped(book_ref="R2", pick_id="R2/1", block_ref="B2",
                                   group_name="Jones Wedding"))
        assert res.group_count(res.group_month(rows, date(2026, 11, 1))) == 2

    def test_a_group_with_a_name_but_no_block_still_counts(self):
        rows = _table(self.grouped(block_ref=""))
        assert res.group_count(res.group_month(rows, date(2026, 11, 1))) == 1

    def test_an_empty_month_has_no_groups(self):
        assert res.group_count(res.group_month(_table(), date(2026, 11, 1))) == 0

    def test_nothing_at_all_has_no_groups(self):
        assert res.group_count(None) == 0


class TestRollingUpTheGroupTable:
    """Rooms sharing a block and a stay become one row, with the rooms added up."""

    def picked(self, **over):
        row = {"group_name": "Smith Wedding", "block_ref": "B1", "block_status_name": 9003}
        row.update(over)
        return _row(**row)

    def month(self, *rows):
        return res.group_month(_table(*rows), date(2026, 11, 1))

    def test_two_rooms_on_the_same_stay_become_one_row(self):
        out = self.month(self.picked(), self.picked(book_ref="R2", pick_id="R2/1"))
        assert len(out) == 1

    def test_their_rooms_are_added_up(self):
        out = self.month(self.picked(), self.picked(book_ref="R2", pick_id="R2/1"))
        assert out["room_sold"].iloc[0] == 6

    def test_their_money_is_added_up(self):
        out = self.month(self.picked(), self.picked(book_ref="R2", pick_id="R2/1"))
        assert out["accom_revenue"].iloc[0] == pytest.approx(600.0)

    def test_a_different_stay_stays_its_own_row(self):
        out = self.month(self.picked(),
                         self.picked(book_ref="R2", pick_id="R2/1",
                                     departure=date(2026, 11, 25)))
        assert len(out) == 2

    def test_a_different_status_stays_its_own_row(self):
        out = self.month(self.picked(),
                         self.picked(book_ref="R2", pick_id="R2/1",
                                     booking_status="CAN"))
        assert len(out) == 2

    def test_the_block_and_its_rooms_stay_apart(self):
        out = self.month(self.picked(),
                         self.picked(record_type="block", pick_id="",
                                     booking_status=""))
        assert set(out["record_type"]) == {"booking", "block"}

    def test_rooms_booked_on_different_days_still_share_a_row(self):
        out = self.month(self.picked(created_date=datetime(2026, 6, 1),
                                     last_update=datetime(2026, 6, 1)),
                         self.picked(book_ref="R2", pick_id="R2/1",
                                     created_date=datetime(2026, 11, 16),
                                     last_update=datetime(2026, 11, 16)))
        assert len(out) == 1 and out["room_sold"].iloc[0] == 6
        assert out["created_date"].iloc[0] == pd.Timestamp("2026-06-01"), "the first booked"
        assert out["last_update"].iloc[0] == pd.Timestamp("2026-11-16"), "the latest change"

    def test_the_booking_reference_is_gone(self):
        assert "book_ref" not in self.month(self.picked()).columns

    def test_the_columns_are_the_agreed_ones(self):
        assert list(self.month(self.picked()).columns) == res.GROUP_COLUMNS

    def test_the_rows_are_sorted_by_block(self):
        out = self.month(self.picked(block_ref="B2"),
                         self.picked(book_ref="R2", pick_id="R2/1", block_ref="B1"))
        assert list(out["block_ref"]) == ["B1", "B2"]

    def test_a_block_status_is_plain_digits(self):
        assert self.month(self.picked())["block_status_name"].iloc[0] == "9003"

    def test_a_missing_block_status_is_blank(self):
        assert self.month(self.picked(block_status_name=""))["block_status_name"].iloc[0] == ""


class TestPickingBlockStatuses:
    """The picker beside the month: block status, and more than one at a time."""

    def grouped(self, **over):
        row = {"group_name": "Smith Wedding", "block_ref": "B1",
               "block_status_name": "Definite"}
        row.update(over)
        return _row(**row)

    def test_the_statuses_on_offer_are_the_ones_present(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   block_status_name="Tentative"))
        assert res.block_statuses(rows) == ["Definite", "Tentative"]

    def test_a_status_outside_the_groups_is_not_offered(self):
        rows = _table(self.grouped(), _row(book_ref="R2", pick_id="R2/1",
                                           block_status_name="Waitlist"))
        assert res.block_statuses(rows) == ["Definite"]

    def test_a_blank_status_is_offered_under_its_own_name(self):
        rows = _table(self.grouped(record_type="block", block_status_name=""))
        assert res.block_statuses(rows) == [res.BLANK]

    def test_nothing_at_all_offers_nothing(self):
        assert res.block_statuses(None) == []

    def test_picking_one_keeps_only_that_status(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   block_status_name="Tentative"))
        out = res.with_statuses(res.group_month(rows, date(2026, 11, 1)), ["Tentative"])
        assert list(out["block_status_name"]) == ["Tentative"]

    def test_picking_two_keeps_both(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   block_status_name="Tentative"),
                      self.grouped(book_ref="R3", pick_id="R3/1",
                                   block_status_name="Waitlist"))
        out = res.with_statuses(res.group_month(rows, date(2026, 11, 1)),
                                ["Definite", "Waitlist"])
        assert sorted(out["block_status_name"]) == ["Definite", "Waitlist"]

    def test_picking_nothing_keeps_every_row(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   block_status_name="Tentative"))
        out = res.with_statuses(res.group_month(rows, date(2026, 11, 1)), [])
        assert len(out) == 2


class TestTheBlockStatusColumn:
    """Shown as the file writes it: a number keeps its digits, a name stays a name."""

    def rolled(self, status):
        block = _row(record_type="block", book_ref="B1", pick_id="", block_ref="B1",
                     group_name="G", booking_status="", block_status_name=status)
        return res.group_month(_table(block), date(2026, 11, 1))

    def test_a_number_keeps_its_digits(self):
        assert self.rolled(9004)["block_status_name"].iloc[0] == "9004"

    def test_a_number_read_as_a_decimal_loses_the_point(self):
        assert self.rolled(9004.0)["block_status_name"].iloc[0] == "9004"

    def test_a_name_is_shown_as_written(self):
        assert self.rolled("Group Confirmed")["block_status_name"].iloc[0] == "Group Confirmed"

    def test_a_blank_stays_blank(self):
        assert self.rolled("")["block_status_name"].iloc[0] == ""

    def test_there_is_no_fixed_key(self):
        assert not hasattr(res, "BLOCK_STATUS")
        assert not hasattr(res, "block_status_note")


# ---- the month split ----

class TestSplittingAStayAcrossMonths:
    """The example in the brief: 28 Nov to 03 Dec is 3 nights in Nov and 2 in Dec."""

    def test_a_stay_inside_one_month_is_one_piece(self):
        spans = res.month_spans(date(2026, 11, 20), date(2026, 11, 23))
        assert spans == [(date(2026, 11, 1), 3)]

    def test_a_stay_over_the_month_end_is_split(self):
        spans = res.month_spans(date(2026, 11, 28), date(2026, 12, 3))
        assert spans == [(date(2026, 11, 1), 3), (date(2026, 12, 1), 2)]

    def test_the_nights_still_add_up(self):
        spans = res.month_spans(date(2026, 11, 28), date(2026, 12, 3))
        assert sum(n for _, n in spans) == 5

    def test_a_stay_over_three_months_is_split_three_ways(self):
        spans = res.month_spans(date(2026, 10, 31), date(2026, 12, 2))
        assert [m for m, _ in spans] == [date(2026, 10, 1), date(2026, 11, 1),
                                         date(2026, 12, 1)]

    def test_a_stay_over_the_year_end_is_split(self):
        """30 and 31 Dec, then 1 Jan: three nights, leaving on the 2nd."""
        spans = res.month_spans(date(2026, 12, 30), date(2027, 1, 2))
        assert spans == [(date(2026, 12, 1), 2), (date(2027, 1, 1), 1)]

    def test_a_day_use_room_lands_on_its_arrival_month(self):
        spans = res.month_spans(date(2026, 11, 20), date(2026, 11, 20))
        assert spans == [(date(2026, 11, 1), 0)]

    def test_a_departure_before_arrival_does_not_loop_for_ever(self):
        spans = res.month_spans(date(2026, 11, 20), date(2026, 11, 18))
        assert spans == [(date(2026, 11, 1), 0)]


class TestSharingOutTheMoney:
    """Revenue follows the nights, so a split stay splits its revenue too."""

    def table(self):
        return _table(_row(arrival=date(2026, 11, 28), departure=date(2026, 12, 3),
                           room_sold=5, accom_revenue=100.0))

    def test_one_row_per_month_touched(self):
        assert len(res.expand_months(self.table())) == 2

    def test_the_nights_are_shared_out(self):
        out = res.expand_months(self.table()).set_index("month")
        assert out.loc[date(2026, 11, 1), "room_sold"] == 3
        assert out.loc[date(2026, 12, 1), "room_sold"] == 2

    def test_the_revenue_is_shared_out(self):
        out = res.expand_months(self.table()).set_index("month")
        assert out.loc[date(2026, 11, 1), "accom_revenue"] == pytest.approx(60.0)
        assert out.loc[date(2026, 12, 1), "accom_revenue"] == pytest.approx(40.0)

    def test_nothing_is_lost_in_the_split(self):
        out = res.expand_months(self.table())
        assert out["accom_revenue"].sum() == pytest.approx(100.0)
        assert out["room_sold"].sum() == 5

    def test_a_day_use_room_keeps_all_its_money(self):
        day_use = _table(_row(arrival=date(2026, 11, 20), departure=date(2026, 11, 20),
                              room_sold=0, accom_revenue=50.0))
        out = res.expand_months(day_use)
        assert len(out) == 1 and out["accom_revenue"].iloc[0] == pytest.approx(50.0)


# ---- view 4 ----

class TestCompanyProduction:
    """Room nights, revenue and ARR per company, month by month across the fiscal year."""

    def table(self, *rows):
        return _table(*rows) if rows else _table()

    def months(self, out) -> list:
        return list(out.columns)

    def test_the_fiscal_year_has_twelve_months(self):
        out = res.company_months(self.table(), 4, DAY)
        assert len([c for c in self.months(out) if c != res.TOTAL]) == 12

    def test_it_starts_at_the_fiscal_year_start(self):
        out = res.company_months(self.table(), 4, DAY)
        assert self.months(out)[0] == "Apr 2026"

    def test_a_january_fiscal_year_starts_in_january(self):
        out = res.company_months(self.table(), 1, DAY)
        assert self.months(out)[0] == "Jan 2026"

    def test_each_company_has_three_rows(self):
        out = res.company_months(self.table(), 4, DAY)
        assert list(out.loc["Acme Ltd"].index) == list(res.METRICS)

    def test_the_room_nights_land_in_the_stay_month(self):
        out = res.company_months(self.table(), 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), "Nov 2026"] == 3

    def test_the_revenue_lands_in_the_stay_month(self):
        out = res.company_months(self.table(), 4, DAY)
        assert out.loc[("Acme Ltd", "Accom revenue"), "Nov 2026"] == pytest.approx(300.0)

    def test_the_arr_is_revenue_over_nights(self):
        out = res.company_months(self.table(), 4, DAY)
        assert out.loc[("Acme Ltd", "ARR"), "Nov 2026"] == pytest.approx(100.0)

    def test_a_month_with_nothing_in_it_is_zero(self):
        out = res.company_months(self.table(), 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), "Apr 2026"] == 0

    def test_an_arr_with_no_nights_is_not_a_division_by_zero(self):
        out = res.company_months(self.table(), 4, DAY)
        assert out.loc[("Acme Ltd", "ARR"), "Apr 2026"] == 0

    def test_a_split_stay_shows_in_both_months(self):
        split = _row(arrival=date(2026, 11, 28), departure=date(2026, 12, 3),
                     room_sold=5, accom_revenue=100.0)
        out = res.company_months(self.table(split), 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), "Nov 2026"] == 3
        assert out.loc[("Acme Ltd", "Room nights"), "Dec 2026"] == 2

    def test_two_companies_get_a_row_each(self):
        out = res.company_months(
            self.table(_row(), _row(book_ref="R2", pick_id="R2/1",
                                    source_name="Beta Plc")), 4, DAY)
        assert {"Acme Ltd", "Beta Plc"} <= set(out.index.get_level_values(0))

    def test_two_bookings_for_one_company_add_up(self):
        out = res.company_months(
            self.table(_row(), _row(book_ref="R2", pick_id="R2/1")), 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), "Nov 2026"] == 6

    def test_a_cancelled_booking_does_not_count(self):
        out = res.company_months(self.table(_row(booking_status="CAN")), 4, DAY)
        assert out.empty or "Acme Ltd" not in set(out.index.get_level_values(0))

    def test_a_block_row_does_not_count(self):
        """Rooms picked from a block are their own booking rows, so a block double counts."""
        out = res.company_months(
            self.table(_row(record_type="block", booking_status="")), 4, DAY)
        assert out.empty or "Acme Ltd" not in set(out.index.get_level_values(0))

    def test_a_booking_with_no_source_is_left_out(self):
        out = res.company_months(self.table(_row(source_name="")), 4, DAY)
        assert out.empty

    def test_the_named_sources_survive_when_some_rows_have_none(self):
        mixed = self.table(_row(), _row(book_ref="R2", pick_id="R2/1",
                                        source_name=""))
        out = res.company_months(mixed, 4, DAY)
        assert set(out.index.get_level_values(0)) - {res.TOTAL} == {"Acme Ltd"}

    def test_a_sourceless_booking_does_not_swell_a_named_one(self):
        mixed = self.table(_row(), _row(book_ref="R2", pick_id="R2/1",
                                        source_name=""))
        out = res.company_months(mixed, 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), "Nov 2026"] == 3

    def test_a_stay_outside_the_fiscal_year_is_left_out(self):
        away = _row(arrival=date(2028, 5, 2), departure=date(2028, 5, 4))
        out = res.company_months(self.table(away), 4, DAY)
        assert out.empty or out.loc[("Acme Ltd", "Room nights")].sum() == 0

    def test_the_sources_run_from_a_to_z(self):
        big = _row(book_ref="R2", pick_id="R2/1", source_name="Zed Ltd",
                   room_sold=90, accom_revenue=9000.0)
        out = res.company_months(self.table(_row(), big), 4, DAY)
        named = [c for c in dict.fromkeys(out.index.get_level_values(0))
                 if c != res.TOTAL]
        assert named == ["Acme Ltd", "Zed Ltd"]

    def test_the_order_ignores_upper_and_lower_case(self):
        rows = self.table(_row(source_name="beta plc"),
                          _row(book_ref="R2", pick_id="R2/1", source_name="Acme Ltd"))
        out = res.company_months(rows, 4, DAY)
        named = [c for c in dict.fromkeys(out.index.get_level_values(0))
                 if c != res.TOTAL]
        assert named == ["Acme Ltd", "beta plc"]

    def test_an_empty_file_gives_an_empty_table(self):
        assert res.company_months(None, 4, DAY).empty


class TestTheTotals:
    """A total row under the sources and a total column after the months."""

    def two(self):
        """Two sources with different room rates, so an averaged ARR would show up."""
        return _table(_row(),
                      _row(book_ref="R2", pick_id="R2/1", source_name="Beta Plc",
                           room_sold=1, accom_revenue=500.0))

    def test_there_is_a_total_row(self):
        out = res.company_months(self.two(), 4, DAY)
        assert res.TOTAL in set(out.index.get_level_values(0))

    def test_the_total_row_is_last(self):
        out = res.company_months(self.two(), 4, DAY)
        assert out.index.get_level_values(0)[-1] == res.TOTAL

    def test_the_total_row_has_the_same_three_metrics(self):
        out = res.company_months(self.two(), 4, DAY)
        assert list(out.loc[res.TOTAL].index) == list(res.METRICS)

    def test_the_total_row_adds_the_sources_up(self):
        out = res.company_months(self.two(), 4, DAY)
        assert out.loc[(res.TOTAL, "Room nights"), "Nov 2026"] == 4

    def test_the_total_row_adds_the_money_up(self):
        out = res.company_months(self.two(), 4, DAY)
        assert out.loc[(res.TOTAL, "Accom revenue"), "Nov 2026"] == pytest.approx(800.0)

    def test_the_total_arr_is_money_over_nights(self):
        """Not the average of the two rates: 800 over 4 nights is 200, not 300."""
        out = res.company_months(self.two(), 4, DAY)
        assert out.loc[(res.TOTAL, "ARR"), "Nov 2026"] == pytest.approx(200.0)

    def test_there_is_a_total_column(self):
        out = res.company_months(self.two(), 4, DAY)
        assert list(out.columns)[-1] == res.TOTAL

    def test_the_months_still_come_first(self):
        out = res.company_months(self.two(), 4, DAY)
        assert list(out.columns)[:12] == [f"{m:%b %Y}"
                                          for m in res.fiscal_months(4, DAY)]

    def test_the_total_column_adds_the_months_up(self):
        split = _row(arrival=date(2026, 11, 28), departure=date(2026, 12, 3),
                     room_sold=5, accom_revenue=100.0)
        out = res.company_months(_table(split), 4, DAY)
        assert out.loc[("Acme Ltd", "Room nights"), res.TOTAL] == 5

    def test_the_total_column_adds_the_money_up(self):
        split = _row(arrival=date(2026, 11, 28), departure=date(2026, 12, 3),
                     room_sold=5, accom_revenue=100.0)
        out = res.company_months(_table(split), 4, DAY)
        assert out.loc[("Acme Ltd", "Accom revenue"), res.TOTAL] == pytest.approx(100.0)

    def test_the_year_arr_is_money_over_nights(self):
        out = res.company_months(self.two(), 4, DAY)
        assert out.loc[(res.TOTAL, "ARR"), res.TOTAL] == pytest.approx(200.0)

    def test_the_corner_is_the_whole_year(self):
        out = res.company_months(self.two(), 4, DAY)
        assert out.loc[(res.TOTAL, "Accom revenue"), res.TOTAL] == pytest.approx(800.0)

    def test_an_empty_file_has_no_total(self):
        assert res.company_months(None, 4, DAY).empty


class TestTheOrderOnScreen:
    """Every row list reads lowest booking reference first."""

    def test_new_bookings_run_by_reference(self):
        rows = _table(_row(book_ref="R3", pick_id="R3/1"),
                      _row(book_ref="R1", pick_id="R1/1"),
                      _row(book_ref="R2", pick_id="R2/1"))
        assert list(res.new_on(rows, DAY)["book_ref"]) == ["R1", "R2", "R3"]

    def test_cancellations_run_by_reference(self):
        def gone(ref):
            return _row(book_ref=ref, pick_id=f"{ref}/1", booking_status="CAN",
                        cancel_date=datetime(2026, 11, 16, 8, 0))
        rows = _table(gone("R3"), gone("R1"), gone("R2"))
        assert list(res.cancelled_on(rows, DAY)["book_ref"]) == ["R1", "R2", "R3"]


# ---- display ----

class TestWhatTheScreenShows:
    """Dates read the way the rest of the report writes them."""

    def test_a_date_is_day_first(self):
        out = res.for_display(res.new_on(_table(), DAY))
        assert out["arrival"].iloc[0] == "20/11/2026"

    def test_a_created_date_carries_no_time(self):
        out = res.for_display(res.new_on(_table(), DAY))
        assert out["created_date"].iloc[0] == "16/11/2026"

    def test_a_cancel_date_carries_no_time(self):
        out = res.for_display(res.cancelled_on(
            _table(_row(booking_status="CAN",
                        cancel_date=datetime(2026, 11, 16, 14, 0))), DAY))
        assert out["cancel_date"].iloc[0] == "16/11/2026"

    def test_an_empty_table_is_handed_back_unchanged(self):
        assert res.for_display(res.new_on(None, DAY)).empty


class TestTheColumnWasRenamed:
    """The transform calls it source_name now. An unrewritten file still works."""

    def test_the_new_name_is_read(self):
        out = res.prepare(_table(_row(source_name="Booking Channel")))
        assert out["source_name"].iloc[0] == "Booking Channel"

    def test_the_old_name_is_still_understood(self):
        old = pd.DataFrame([{**_row(), "company_name": "Old Name"}])
        old = old.drop(columns=["source_name"])
        assert res.prepare(old)["source_name"].iloc[0] == "Old Name"

    def test_the_new_name_wins_when_a_file_carries_both(self):
        both = pd.DataFrame([{**_row(source_name="New"), "company_name": "Old"}])
        assert res.prepare(both)["source_name"].iloc[0] == "New"

    def test_a_file_with_neither_name_is_not_an_error(self):
        thin = pd.DataFrame([{"book_ref": "R1", "arrival": "2026-11-20"}])
        assert res.prepare(thin)["source_name"].iloc[0] == ""


class TestTheBlockStatusWasRenamed:
    """The transform writes the hotel's own word for the status now, not its number."""

    def test_the_new_column_is_read(self):
        row = {**_row(), "block_status_name": "Group Confirmed"}
        out = res.prepare(pd.DataFrame([row]))
        assert out["block_status_name"].iloc[0] == "Group Confirmed"

    def test_an_unrewritten_file_still_shows_its_number(self):
        row = {**_row(), "block_status": 9004}
        del row["block_status_name"]
        out = res.prepare(pd.DataFrame([row]))
        assert out["block_status_name"].iloc[0] == "9004"

    def test_the_new_column_wins_when_a_file_carries_both(self):
        row = {**_row(block_status_name="Group Confirmed"), "block_status": 9004}
        assert res.prepare(pd.DataFrame([row]))["block_status_name"].iloc[0] ==             "Group Confirmed"

    def test_a_file_with_neither_name_is_not_an_error(self):
        thin = pd.DataFrame([{"book_ref": "R1", "arrival": "2026-11-20"}])
        assert res.prepare(thin)["block_status_name"].iloc[0] == ""


class TestWholeRoomNights:
    """Room nights are rooms, so a decimal point on them reads as a mistake."""

    def test_a_new_booking_shows_a_whole_number(self):
        out = res.new_on(_table(_row(room_sold="3.0")), DAY)
        assert out["room_sold"].iloc[0] == 3
        assert str(out["room_sold"].iloc[0]) == "3"

    def test_a_cancellation_shows_a_whole_number(self):
        out = res.cancelled_on(
            _table(_row(booking_status="CAN", cancel_date=datetime(2026, 11, 16, 9, 0),
                        room_sold="2.0")), DAY)
        assert str(out["room_sold"].iloc[0]) == "2"

    def test_a_group_row_shows_a_whole_number(self):
        out = res.group_month(_table(_row(group_name="G", room_sold="10.0")),
                              date(2026, 11, 1))
        assert str(out["room_sold"].iloc[0]) == "10"

    def test_a_blank_count_reads_as_zero_not_nothing(self):
        out = res.new_on(_table(_row(room_sold="")), DAY)
        assert out["room_sold"].iloc[0] == 0

    def test_company_room_nights_are_whole(self):
        split = _row(arrival=date(2026, 11, 28), departure=date(2026, 12, 3),
                     room_sold=7, accom_revenue=100.0)
        out = res.company_months(_table(split), 4, DAY)
        nights = out.loc[("Acme Ltd", "Room nights")]
        assert all(float(n).is_integer() for n in nights)

    def test_the_arr_matches_the_numbers_on_screen(self):
        """Someone will divide the two rows by hand, so they have to agree."""
        out = res.company_months(_table(), 4, DAY)
        nights = out.loc[("Acme Ltd", "Room nights"), "Nov 2026"]
        money = out.loc[("Acme Ltd", "Accom revenue"), "Nov 2026"]
        arr = out.loc[("Acme Ltd", "ARR"), "Nov 2026"]
        assert arr == pytest.approx(money / nights)


class TestTheBookingSourceOnEveryList:
    """Who the booking came from belongs beside the booking, not only in the summary."""

    def test_a_new_booking_names_its_source(self):
        assert "source_name" in res.NEW_COLUMNS

    def test_a_cancellation_names_its_source(self):
        assert "source_name" in res.CANCEL_COLUMNS

    def test_the_source_is_carried_through(self):
        out = res.new_on(_table(_row(source_name="Acme Ltd")), DAY)
        assert out["source_name"].iloc[0] == "Acme Ltd"

    def test_a_cancellation_carries_its_source_through(self):
        out = res.cancelled_on(
            _table(_row(booking_status="CAN", cancel_date=datetime(2026, 11, 16, 9, 0),
                        source_name="Acme Ltd")), DAY)
        assert out["source_name"].iloc[0] == "Acme Ltd"

    def test_the_source_sits_beside_the_rate_plan(self):
        assert res.NEW_COLUMNS.index("source_name") == \
            res.NEW_COLUMNS.index("rate_plan") + 1


class TestWhoTheBookingCountsUnder:
    """Source and agent are joined into one name, so a booking is never counted twice."""

    def both(self, **over):
        return _table(_row(source_name="Acme Ltd", agent_name="Beta Travel", **over))

    def names(self, out) -> list:
        return [c for c in dict.fromkeys(out.index.get_level_values(0))
                if c != res.TOTAL]

    def test_a_booking_with_both_names_carries_both(self):
        assert self.names(res.company_months(self.both(), 4, DAY))             == ["Acme Ltd/Beta Travel"]

    def test_a_booking_with_only_a_source_shows_the_source(self):
        out = res.company_months(_table(_row(agent_name="")), 4, DAY)
        assert self.names(out) == ["Acme Ltd"]

    def test_a_booking_with_only_an_agent_shows_the_agent(self):
        out = res.company_months(
            _table(_row(source_name="", agent_name="Beta Travel")), 4, DAY)
        assert self.names(out) == ["Beta Travel"]

    def test_a_booking_with_neither_name_is_left_out(self):
        assert res.company_months(_table(_row(source_name="", agent_name="")),
                                  4, DAY).empty

    def test_the_joined_name_is_counted_once(self):
        out = res.company_months(self.both(), 4, DAY)
        assert out.loc[("Acme Ltd/Beta Travel", "Room nights"), "Nov 2026"] == 3

    def test_the_total_counts_the_booking_once(self):
        out = res.company_months(self.both(), 4, DAY)
        assert out.loc[(res.TOTAL, "Room nights"), "Nov 2026"] == 3

    def test_the_same_pair_adds_up(self):
        rows = _table(_row(source_name="Acme Ltd", agent_name="Beta Travel"),
                      _row(book_ref="R2", pick_id="R2/1", source_name="Acme Ltd",
                           agent_name="Beta Travel"))
        out = res.company_months(rows, 4, DAY)
        assert out.loc[("Acme Ltd/Beta Travel", "Room nights"), "Nov 2026"] == 6

    def test_one_source_with_two_agents_is_two_rows(self):
        rows = _table(_row(source_name="Acme Ltd", agent_name="Beta Travel"),
                      _row(book_ref="R2", pick_id="R2/1", source_name="Acme Ltd",
                           agent_name="Gamma Tours"))
        out = res.company_months(rows, 4, DAY)
        assert self.names(out) == ["Acme Ltd/Beta Travel", "Acme Ltd/Gamma Tours"]

    def test_a_sourceless_booking_is_kept_apart_from_the_joined_one(self):
        rows = _table(_row(source_name="Acme Ltd", agent_name="Beta Travel"),
                      _row(book_ref="R2", pick_id="R2/1", source_name="",
                           agent_name="Beta Travel"))
        out = res.company_months(rows, 4, DAY)
        assert self.names(out) == ["Acme Ltd/Beta Travel", "Beta Travel"]

    def test_the_same_name_on_both_sides_is_written_once(self):
        out = res.company_months(
            _table(_row(source_name="StayFinder", agent_name="StayFinder")), 4, DAY)
        assert self.names(out) == ["StayFinder"]

    def test_the_same_name_in_another_case_is_still_one_company(self):
        out = res.company_months(
            _table(_row(source_name="StayFinder", agent_name="STAYFINDER")), 4, DAY)
        assert self.names(out) == ["StayFinder"]

    def test_a_matched_pair_joins_the_source_only_rows(self):
        rows = _table(_row(source_name="StayFinder", agent_name="StayFinder"),
                      _row(book_ref="R2", pick_id="R2/1", source_name="StayFinder",
                           agent_name=""))
        out = res.company_months(rows, 4, DAY)
        assert out.loc[("StayFinder", "Room nights"), "Nov 2026"] == 6

    def test_a_file_with_no_agent_column_is_not_an_error(self):
        thin = pd.DataFrame([{"book_ref": "R1", "arrival": "2026-11-20"}])
        assert res.prepare(thin)["agent_name"].iloc[0] == ""


class TestWholeRoomsOnScreen:
    """room_sold counts rooms, so the screen must not put a decimal point on it."""

    def test_the_room_count_is_formatted_as_a_whole_number(self):
        assert res.COLUMN_FORMATS["room_sold"] == "int"

    def test_money_is_left_alone(self):
        assert "accom_revenue" not in res.COLUMN_FORMATS

    def test_the_room_night_rows_are_named(self):
        out = res.company_months(_table(), 4, DAY)
        assert res.night_rows(out) == [("Acme Ltd", "Room nights"),
                                       (res.TOTAL, "Room nights")]

    def test_an_empty_table_has_no_room_night_rows(self):
        assert res.night_rows(res.company_months(None, 4, DAY)) == []


class TestCancellationColumns:
    """A booking never carries a cancel_ref, so the column was always empty."""

    def test_the_cancel_reference_is_gone(self):
        assert "cancel_ref" not in res.CANCEL_COLUMNS

    def test_the_cancel_date_is_still_there(self):
        assert "cancel_date" in res.CANCEL_COLUMNS

    def test_group_status_dropped_it_too(self):
        assert "cancel_ref" not in res.GROUP_COLUMNS


class TestNightsStillAhead:
    LO, HI = date(2026, 11, 19), date(2026, 11, 30)

    def test_a_stay_wholly_inside_the_window_counts_every_night(self):
        assert res.nights_in_window(date(2026, 11, 25), date(2026, 11, 27),
                                    self.LO, self.HI) == 2

    def test_a_guest_in_house_counts_only_the_nights_left(self):
        assert res.nights_in_window(date(2026, 11, 16), date(2026, 11, 20),
                                    self.LO, self.HI) == 1

    def test_a_stay_already_over_counts_nothing(self):
        assert res.nights_in_window(date(2026, 11, 10), date(2026, 11, 14),
                                    self.LO, self.HI) == 0

    def test_a_stay_running_past_the_month_stops_at_the_month_end(self):
        assert res.nights_in_window(date(2026, 11, 28), date(2026, 12, 3),
                                    self.LO, self.HI) == 3

    def test_a_day_use_room_has_no_nights(self):
        assert res.nights_in_window(date(2026, 11, 25), date(2026, 11, 25),
                                    self.LO, self.HI) == 0

    def test_a_missing_date_has_no_nights(self):
        assert res.nights_in_window(None, date(2026, 11, 25), self.LO, self.HI) == 0
        assert res.nights_in_window(date(2026, 11, 25), None, self.LO, self.HI) == 0


class TestForwardRevenue:
    AS_OF = date(2026, 11, 18)

    def test_the_worked_example_from_the_spec(self):
        frame = _table(_row(arrival="2026-11-16", departure="2026-11-20",
                            fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == pytest.approx(50.0)

    def test_a_booking_arriving_later_counts_in_full(self):
        frame = _table(_row(arrival="2026-11-25", departure="2026-11-27",
                            mod_revenue=80.0))
        assert res.forward_revenue(frame, self.AS_OF, "mod_revenue") == pytest.approx(80.0)

    def test_a_stay_running_into_next_month_counts_this_month_only(self):
        frame = _table(_row(arrival="2026-11-28", departure="2026-12-03",
                            fnb_revenue=500.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == pytest.approx(300.0)

    def test_a_cancelled_booking_counts_nothing(self):
        frame = _table(_row(arrival="2026-11-25", departure="2026-11-27",
                            booking_status="CAN", fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0

    def test_a_group_block_header_counts_nothing(self):
        frame = _table(_row(record_type="block", arrival="2026-11-25",
                            departure="2026-11-27", fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0

    def test_a_day_use_booking_counts_nothing(self):
        frame = _table(_row(arrival="2026-11-25", departure="2026-11-25",
                            fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0

    def test_a_stay_already_over_counts_nothing(self):
        frame = _table(_row(arrival="2026-11-10", departure="2026-11-14",
                            fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0

    def test_a_blank_amount_is_treated_as_zero(self):
        frame = _table(_row(arrival="2026-11-25", departure="2026-11-27",
                            fnb_revenue=""))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0

    def test_no_file_at_all_reads_zero(self):
        assert res.forward_revenue(None, self.AS_OF, "fnb_revenue") == 0.0

    def test_an_empty_file_reads_zero(self):
        assert res.forward_revenue(pd.DataFrame(), self.AS_OF, "fnb_revenue") == 0.0

    def test_two_bookings_add_up(self):
        frame = _table(
            _row(book_ref="R1", arrival="2026-11-25", departure="2026-11-27",
                 fnb_revenue=80.0),
            _row(book_ref="R2", arrival="2026-11-16", departure="2026-11-20",
                 fnb_revenue=200.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == pytest.approx(130.0)

    def test_the_night_the_as_of_date_starts_is_already_spent(self):
        # arrival on the as-of date, leaving the next day: nothing lies ahead
        frame = _table(_row(arrival="2026-11-18", departure="2026-11-19",
                            fnb_revenue=90.0))
        assert res.forward_revenue(frame, self.AS_OF, "fnb_revenue") == 0.0


class TestTheArrivalMonthChoices:
    """Group Status looks forward only: this month and the eleven after it."""

    AS_OF = date(2026, 11, 18)
    MONTHS = res_tab.month_choices(AS_OF)

    def test_it_opens_on_the_as_of_month(self):
        assert self.MONTHS[0] == date(2026, 11, 1)

    def test_it_offers_twelve_months(self):
        assert len(self.MONTHS) == 12

    def test_it_ends_eleven_months_on(self):
        assert self.MONTHS[-1] == date(2027, 10, 1)

    def test_nothing_before_the_as_of_month_is_offered(self):
        assert min(self.MONTHS) == date(2026, 11, 1)

    def test_the_months_run_in_order_without_a_gap(self):
        assert self.MONTHS == [date(2026, 11, 1) + relativedelta(months=i)
                               for i in range(12)]

    def test_it_rolls_with_the_as_of_date(self):
        later = res_tab.month_choices(date(2027, 3, 2))
        assert later[0] == date(2027, 3, 1) and later[-1] == date(2028, 2, 1)


class TestGroupStatusShowsWhenItLastChanged:
    """A group block moves after it is made, so the view says when it last did."""

    def table(self, **over):
        row = {"record_type": "block", "book_ref": "B1", "pick_id": "",
               "block_ref": "B1", "group_name": "Spring Conference",
               "block_status_name": "Group Confirmed",
               "last_update": datetime(2026, 11, 18, 14, 0)}
        row.update(over)
        return _table(_row(**row))

    def test_the_column_is_on_the_view(self):
        assert "last_update" in res.GROUP_COLUMNS

    def test_it_sits_beside_the_created_date(self):
        keys = res.GROUP_COLUMNS
        assert keys[keys.index("created_date") + 1] == "last_update"

    def test_the_cancel_reference_is_no_longer_shown(self):
        assert "cancel_ref" not in res.GROUP_COLUMNS

    def test_it_is_read_as_a_date(self):
        assert "last_update" in res.DATE_COLUMNS

    def test_the_value_reaches_the_table(self):
        out = res.group_month(self.table(), date(2026, 11, 1))
        assert out.loc[0, "last_update"] == pd.Timestamp(2026, 11, 18, 14, 0)

    def test_it_is_written_day_first_on_screen(self):
        out = res.for_display(res.group_month(self.table(), date(2026, 11, 1)))
        assert out.loc[0, "last_update"] == "18/11/2026"

    def test_a_file_without_the_column_leaves_it_blank(self):
        frame = _table(_row(record_type="block", block_ref="B1",
                            group_name="Spring Conference")).drop(columns=["last_update"],
                                                                  errors="ignore")
        out = res.for_display(res.group_month(frame, date(2026, 11, 1)))
        assert out.loc[0, "last_update"] == ""

    def test_the_rolled_up_rooms_still_add_together(self):
        two = _table(_row(record_type="block", block_ref="B1",
                          group_name="Spring Conference", room_sold=4,
                          last_update=datetime(2026, 11, 18, 14, 0)),
                     _row(record_type="booking", book_ref="R1", block_ref="B1",
                          group_name="Spring Conference", room_sold=4,
                          last_update=datetime(2026, 11, 18, 14, 0)))
        out = res.group_month(two, date(2026, 11, 1))
        assert out["room_sold"].sum() == 8


class TestTheTotalRow:
    """New bookings and cancellations add up the two columns worth adding up."""

    def frame(self):
        return pd.DataFrame(
            [{"book_ref": "R1", "arrival": "20/11/2026", "market_segment": "CORPORATE",
              "room_sold": 3, res.VALUE: 300.0},
             {"book_ref": "R2", "arrival": "21/11/2026", "market_segment": "LEISURE",
              "room_sold": 2, res.VALUE: 150.5}])

    def test_the_rooms_are_added_up(self):
        out = res.with_total(self.frame())
        assert out.loc[res.TOTAL, "room_sold"] == 5

    def test_the_value_is_added_up(self):
        out = res.with_total(self.frame())
        assert out.loc[res.TOTAL, res.VALUE] == pytest.approx(450.5)

    def test_the_bookings_above_it_are_untouched(self):
        out = res.with_total(self.frame())
        assert list(out["book_ref"])[:2] == ["R1", "R2"]

    def test_nothing_else_is_added_up(self):
        out = res.with_total(self.frame())
        assert out.loc[res.TOTAL, "market_segment"] == ""
        assert out.loc[res.TOTAL, "arrival"] == ""

    def test_the_row_is_labelled_so_the_table_shades_it(self):
        out = res.with_total(self.frame())
        assert out.index[-1] == res.TOTAL

    def test_an_empty_table_gets_no_total(self):
        empty = pd.DataFrame(columns=["book_ref", "room_sold", res.VALUE])
        assert res.with_total(empty).empty

    def test_nothing_at_all_stays_nothing(self):
        assert res.with_total(None) is None


class TestPickingBookingStatuses:
    """A second picker beside block status: the booking's own status, several at once."""

    def grouped(self, **over):
        row = {"group_name": "Smith Wedding", "block_ref": "B1",
               "block_status_name": "Definite"}
        row.update(over)
        return _row(**row)

    def test_the_statuses_on_offer_are_the_ones_present(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   booking_status="CAN"))
        assert res.booking_statuses(rows) == ["CAN", "CONF"]

    def test_a_status_outside_the_groups_is_not_offered(self):
        rows = _table(self.grouped(), _row(book_ref="R2", pick_id="R2/1",
                                           booking_status="CAN"))
        assert res.booking_statuses(rows) == ["CONF"]

    def test_a_blank_status_is_offered_under_its_own_name(self):
        rows = _table(self.grouped(booking_status=""))
        assert res.booking_statuses(rows) == [res.BLANK]

    def test_nothing_at_all_offers_nothing(self):
        assert res.booking_statuses(None) == []

    def test_picking_one_keeps_only_that_status(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   booking_status="CAN"))
        out = res.with_booking_statuses(res.group_month(rows, date(2026, 11, 1)),
                                        ["CAN"])
        assert list(out["booking_status"]) == ["CAN"]

    def test_picking_two_keeps_both(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   booking_status="CAN"),
                      self.grouped(book_ref="R3", pick_id="R3/1",
                                   booking_status="PROV"))
        out = res.with_booking_statuses(res.group_month(rows, date(2026, 11, 1)),
                                        ["CONF", "PROV"])
        assert sorted(out["booking_status"]) == ["CONF", "PROV"]

    def test_picking_nothing_keeps_every_row(self):
        rows = _table(self.grouped(), self.grouped(book_ref="R2", pick_id="R2/1",
                                                   booking_status="CAN"))
        out = res.with_booking_statuses(res.group_month(rows, date(2026, 11, 1)), [])
        assert len(out) == 2

    def test_the_two_pickers_narrow_together(self):
        rows = _table(self.grouped(),
                      self.grouped(book_ref="R2", pick_id="R2/1",
                                   booking_status="CAN"),
                      self.grouped(book_ref="R3", pick_id="R3/1",
                                   block_status_name="Tentative"))
        month = res.group_month(rows, date(2026, 11, 1))
        out = res.with_booking_statuses(res.with_statuses(month, ["Definite"]),
                                        ["CONF"])
        assert len(out) == 1
        assert out.iloc[0]["block_status_name"] == "Definite"
        assert out.iloc[0]["booking_status"] == "CONF"


class TestTheNewTableIsSortedByReference:
    """Rooms under one booking arrived in file order. They now follow pick_id."""

    def made_today(self, **over):
        row = {"created_date": datetime(2026, 11, 16, 9, 30)}
        row.update(over)
        return _row(**row)

    def sorted_refs(self, *rows) -> list:
        out = res.new_on(_table(*rows), date(2026, 11, 16))
        return list(zip(out["book_ref"], out["pick_id"]))

    def test_picks_under_one_booking_run_in_order(self):
        assert self.sorted_refs(
            self.made_today(book_ref="R1", pick_id="R1/3"),
            self.made_today(book_ref="R1", pick_id="R1/1"),
            self.made_today(book_ref="R1", pick_id="R1/2"),
        ) == [("R1", "R1/1"), ("R1", "R1/2"), ("R1", "R1/3")]

    def test_the_booking_reference_still_leads(self):
        assert self.sorted_refs(
            self.made_today(book_ref="R2", pick_id="R2/1"),
            self.made_today(book_ref="R1", pick_id="R1/9"),
        ) == [("R1", "R1/9"), ("R2", "R2/1")]

    def test_both_run_upwards(self):
        assert self.sorted_refs(
            self.made_today(book_ref="R2", pick_id="R2/2"),
            self.made_today(book_ref="R2", pick_id="R2/1"),
            self.made_today(book_ref="R1", pick_id="R1/2"),
            self.made_today(book_ref="R1", pick_id="R1/1"),
        ) == [("R1", "R1/1"), ("R1", "R1/2"), ("R2", "R2/1"), ("R2", "R2/2")]



class TestFilteringOnABlankStatus:
    """A row with no status was unreachable: the picker left it out entirely."""

    def grouped(self, **over):
        row = {"group_name": "Smith Wedding", "block_ref": "B1",
               "block_status_name": "Definite"}
        row.update(over)
        return _row(**row)

    def mixed(self):
        return _table(self.grouped(),
                      self.grouped(book_ref="R2", pick_id="R2/1",
                                   block_status_name="", booking_status=""))

    def month(self):
        return res.group_month(self.mixed(), date(2026, 11, 1))

    def test_the_block_picker_offers_it_alongside_the_names(self):
        assert res.block_statuses(self.mixed()) == ["Definite", res.BLANK]

    def test_the_booking_picker_offers_it_alongside_the_codes(self):
        assert res.booking_statuses(self.mixed()) == ["CONF", res.BLANK]

    def test_it_comes_last_so_the_real_names_read_first(self):
        assert res.block_statuses(self.mixed())[-1] == res.BLANK

    def test_picking_it_keeps_only_the_blank_block_rows(self):
        out = res.with_statuses(self.month(), [res.BLANK])
        assert list(out["block_status_name"]) == [""]

    def test_picking_it_keeps_only_the_blank_booking_rows(self):
        out = res.with_booking_statuses(self.month(), [res.BLANK])
        assert list(out["booking_status"]) == [""]

    def test_it_can_be_picked_beside_a_real_name(self):
        out = res.with_statuses(self.month(), ["Definite", res.BLANK])
        assert sorted(out["block_status_name"]) == ["", "Definite"]

    def test_a_real_name_on_its_own_still_leaves_the_blank_out(self):
        out = res.with_statuses(self.month(), ["Definite"])
        assert list(out["block_status_name"]) == ["Definite"]

    def test_the_name_is_not_one_a_status_could_take(self):
        assert res.BLANK.startswith("(") and res.BLANK.endswith(")")
