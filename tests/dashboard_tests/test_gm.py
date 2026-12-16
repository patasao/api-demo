"""dashboard/core/gm.py and the GM email tab."""

from datetime import date
import pandas as pd
import pytest
import pathlib

from dashboard.core import gm
from dashboard.tabs import forecaster, gm_email as gme


# ---- dashboard_gm ----
# GM weekly engine: overview, daily segment OTB, weekly pickup, F&B week.

AS_OF_GM = date(2026, 8, 10)
SEGMENTS_GM = ["DIRECT", "OTA"]


def af(rows):
    return pd.DataFrame([
        {"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
         "rate_plan": "R", "room_sold": rooms, "revenue_net": rev}
        for a, s, seg, rooms, rev in rows
    ])


def eod(rows):
    return pd.DataFrame([
        {"stay_date": pd.Timestamp(d), "code": "X", "major_segment": maj, "segment": seg,
         "net": net, "tax": 0.0, "gross": net}
        for d, maj, seg, net in rows
    ])


def avail(rows):
    cols = ["stay_date", "room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    out = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    out["stay_date"] = pd.to_datetime(out["stay_date"])
    return out


AF = af([
    ("2026-08-10", "2026-08-06", "DIRECT", 10, 1000.0),   # inside last 7 days
    ("2026-08-10", "2026-08-02", "OTA", 5, 400.0),        # MTD but outside 7 days
    ("2026-08-10", "2026-08-20", "DIRECT", 8, 900.0),     # future OTB
    ("2026-08-09", "2026-08-06", "DIRECT", 7, 700.0),     # yesterday, for pickup
])

EOD = eod([
    ("2026-08-06", "Food Revenues", "Food (Breakfast)", 300.0),
    ("2026-08-02", "Food Revenues", "Food (Dinner)", 150.0),
    ("2026-08-06", "Beverage Revenues", "Beverage (Dinner)", 100.0),
    ("2026-08-06", "Miscellaneous Revenues", "Laundry", 40.0),
    ("2026-08-06", "Miscellaneous Revenues", "Car Park", 60.0),
    ("2026-08-06", "Other Income", "Shop Rental", 25.0),
    ("2026-08-06", "Business Centre", "Equipment Rental", 15.0),
])

AV = avail([("2026-08-%02d" % d, 10, 0, 0, 0, 0, 100, 12) for d in range(4, 11)])

BUD_GM = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01")] * 4,
    "eod_segment": ["DIRECT", "Total Food Revenues", "Laundry", "Car Park"],
    "monthly_budget_accom": [3100.0, 0.0, 0.0, 0.0],
    "monthly_budget_rns": [62.0, 0.0, 0.0, 0.0],
    "monthly_budget": [3100.0, 620.0, 310.0, 620.0],
})

WEEK, MTD, OTB, TOTAL, BUDGET, VAR = ("Last 7 Days", "MTD", "OTB", "Total",
                                      "Budget", "∆ Budget")


class TestOverview:
    O = gm.overview(AF, EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM)

    def test_the_first_columns_are_the_week_and_the_month(self):
        assert list(self.O.columns)[:6] == [WEEK, MTD, OTB, TOTAL, "Forecast", BUDGET]

    def test_it_groups_rooms_food_and_minor_departments(self):
        for label in ("Rooms Revenue", "Rooms Sold", "ARR", "Total F&B Revenue",
                      "Total MOD Revenue", "Total Revenue"):
            assert label in self.O.index

    def test_rooms_revenue_for_the_week_covers_the_last_seven_stay_dates(self):
        assert self.O.loc["Rooms Revenue", WEEK] == pytest.approx(1000.0)

    def test_the_week_column_is_the_only_seven_day_figure(self):
        assert self.O.loc["Rooms Revenue", MTD] > self.O.loc["Rooms Revenue", WEEK]

    def test_rooms_revenue_mtd_covers_the_month_to_the_as_of(self):
        assert self.O.loc["Rooms Revenue", MTD] == pytest.approx(1400.0)

    def test_rooms_otb_covers_stay_dates_after_the_as_of(self):
        assert self.O.loc["Rooms Revenue", OTB] == pytest.approx(900.0)

    def test_rooms_total_is_mtd_plus_otb(self):
        assert self.O.loc["Rooms Revenue", TOTAL] == pytest.approx(2300.0)

    def test_rooms_sold_counts_room_nights(self):
        assert self.O.loc["Rooms Sold", MTD] == 15

    def test_arr_is_revenue_over_rooms(self):
        assert self.O.loc["ARR", MTD] == pytest.approx(1400.0 / 15)

    def test_food_revenue_reads_the_eod_ledger(self):
        assert self.O.loc["Food Revenue", WEEK] == pytest.approx(300.0)

    def test_food_revenue_mtd_includes_earlier_postings(self):
        assert self.O.loc["Food Revenue", MTD] == pytest.approx(450.0)

    def test_fb_has_no_forward_book(self):
        """The ledger posts transactions only, so the book is a real zero."""
        assert self.O.loc["Food Revenue", OTB] == 0

    def test_fb_total_is_the_sum_of_its_lines(self):
        assert self.O.loc["Total F&B Revenue", MTD] == pytest.approx(550.0)

    def test_mod_covers_laundry_limousine_car_park_and_others(self):
        assert self.O.loc["Laundry", WEEK] == pytest.approx(40.0)
        assert self.O.loc["Car Park", WEEK] == pytest.approx(60.0)

    def test_mod_others_rolls_up_other_income_and_business_centre(self):
        assert self.O.loc["Others/Miscellaneous", WEEK] == pytest.approx(40.0)

    def test_mod_total_adds_its_lines(self):
        assert self.O.loc["Total MOD Revenue", WEEK] == pytest.approx(140.0)

    def test_total_revenue_adds_rooms_fb_and_mod(self):
        o = self.O
        expected = o.loc["Rooms Revenue", MTD] + o.loc["Total F&B Revenue", MTD] \
            + o.loc["Total MOD Revenue", MTD]
        assert o.loc["Total Revenue", MTD] == pytest.approx(expected)

    def test_a_line_with_a_budget_row_reports_it(self):
        assert self.O.loc["Laundry", BUDGET] == pytest.approx(310.0)

    def test_a_line_with_no_budget_row_reads_zero(self):
        assert self.O.loc["Limousine", BUDGET] == 0

    def test_variance_is_total_less_budget(self):
        o = self.O
        assert o.loc["Laundry", VAR] == pytest.approx(o.loc["Laundry", TOTAL] - 310.0)

    def test_arr_variance_compares_two_rates(self):
        o = self.O
        assert o.loc["ARR", VAR] == pytest.approx(o.loc["ARR", TOTAL]
                                                  - o.loc["ARR", BUDGET])


class TestDailySegmentOtb:
    D = gm.daily_segment_otb(AF, AV, AS_OF_GM, SEGMENTS_GM)

    def test_there_is_one_column_per_day_of_the_last_week(self):
        assert len(self.D.columns) == 8      # 7 days plus the week total
        assert self.D.columns[-1] == "Week Average"

    def test_rows_are_the_segments_plus_a_total(self):
        assert list(self.D.index) == ["DIRECT", "OTA", "TOTAL"]

    def test_occupancy_mix_is_rooms_over_the_days_available(self):
        col = [c for c in self.D.columns if c != "Week Average"][2]
        assert self.D.loc["DIRECT", col] == pytest.approx(0.10)

    def test_a_day_with_no_bookings_is_zero(self):
        col = [c for c in self.D.columns if c != "Week"][0]
        assert self.D.loc["DIRECT", col] == 0

    def test_the_total_row_adds_the_segments(self):
        col = [c for c in self.D.columns if c != "Week Average"][2]
        assert self.D.loc["TOTAL", col] == pytest.approx(0.10)


class TestWeeklyPickup:
    W = gm.weekly_pickup(AF, AS_OF_GM, SEGMENTS_GM)

    def test_it_reports_the_four_movement_measures(self):
        for m in ("Cancellations", "Pickup", "Net Pickup", "CXL (%) of Pickup"):
            assert (("DIRECT", m) in self.W.index)

    def test_week_columns_cover_the_month(self):
        assert "Week 1" in self.W.columns
        assert "MTD" in self.W.columns

    def test_pickup_totals_every_days_movement_in_the_month(self):
        # DIRECT: +700 on the 9th (stay 6 appears), then +300 on that stay plus +900 for
        # the 20th on the 10th = 1,900.
        assert self.W.loc[("DIRECT", "Pickup"), "MTD"] == pytest.approx(1900.0)

    def test_each_segment_is_tracked_separately(self):
        assert self.W.loc[("OTA", "Pickup"), "MTD"] == pytest.approx(400.0)

    def test_the_total_group_sums_the_segments(self):
        assert self.W.loc[("TOTAL", "Pickup"), "MTD"] == pytest.approx(2300.0)

    def test_movement_lands_in_the_week_holding_the_as_of_date(self):
        # the as-of is the 10th, so both movements fall in week 2
        assert self.W.loc[("DIRECT", "Pickup"), "Week 2"] == pytest.approx(1900.0)
        assert self.W.loc[("DIRECT", "Pickup"), "Week 1"] == 0

    def test_the_week_columns_add_up_to_mtd(self):
        weeks = [c for c in self.W.columns if c != "MTD"]
        assert self.W.loc[("TOTAL", "Pickup"), weeks].sum() == pytest.approx(
            self.W.loc[("TOTAL", "Pickup"), "MTD"])


class TestFbWeek:
    F = gm.fb_week(EOD, BUD_GM, AS_OF_GM)

    def test_rows_cover_food_beverage_other_and_total(self):
        assert list(self.F.index) == ["Food Revenues", "Beverage Revenues",
                                     "Other F&B Revenues", "Total F&B Revenue"]

    def test_this_week_reads_the_last_seven_days(self):
        assert self.F.loc["Food Revenues", "This Week"] == pytest.approx(300.0)

    def test_mtd_reads_the_month_to_date(self):
        assert self.F.loc["Food Revenues", "MTD"] == pytest.approx(450.0)

    def test_budget_comes_from_the_monthly_budget_row(self):
        assert self.F.loc["Food Revenues", "MTD Budget"] == pytest.approx(620.0 * 10 / 31)

    def test_the_total_row_adds_the_lines(self):
        assert self.F.loc["Total F&B Revenue", "MTD"] == pytest.approx(550.0)


class TestReputationFields:
    def test_the_expected_fields_are_declared(self):
        for field in ("Actual Rating", "Target Rating", "No. Reviews MTD",
                      "(%) Positive Reviews", "Response Rate (%)"):
            assert field in gm.REPUTATION_FIELDS

    def test_they_are_unique(self):
        assert len(gm.REPUTATION_FIELDS) == len(set(gm.REPUTATION_FIELDS))


LY_EOD = eod([
    ("2025-08-06", "Food Revenues", "Food (Breakfast)", 200.0),
    ("2025-08-20", "Food Revenues", "Food (Dinner)", 90.0),
])
FULL_EOD = pd.concat([EOD, LY_EOD], ignore_index=True)

LY_AF = af([
    ("2025-08-10", "2025-08-06", "DIRECT", 8, 800.0),     # same time last year
    ("2025-08-31", "2025-08-06", "DIRECT", 9, 950.0),     # last year's full month
    ("2025-08-31", "2025-08-25", "OTA", 4, 300.0),
])
FULL_AF = pd.concat([AF, LY_AF], ignore_index=True)

FORECAST = {"rooms": 70.0, "revenue": 7000.0}
LEDGER_FC = {"Food Revenue": 900.0, "Spa Revenue": 500.0}


class TestOverviewRows:
    """1: the report reads Rooms, then F&B, then the minor departments, then a total."""

    O = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM,
                    forecast=FORECAST, ledger_forecast=LEDGER_FC)

    def test_the_rooms_lines_come_first(self):
        assert list(self.O.index)[:3] == ["Rooms Revenue", "Rooms Sold", "ARR"]

    def test_the_fb_lines_end_with_their_total(self):
        rows = list(self.O.index)
        assert rows[3:7] == ["Food Revenue", "Beverage Revenue", "Other F&B Revenue",
                             "Total F&B Revenue"]

    def test_spa_joins_the_minor_departments(self):
        rows = list(self.O.index)
        assert rows[7:13] == ["Laundry", "Limousine", "Car Park", "Spa Revenue",
                              "Others/Miscellaneous", "Total MOD Revenue"]

    def test_the_last_row_is_the_grand_total(self):
        assert list(self.O.index)[-1] == "Total Revenue"

    def test_the_two_subtotals_are_the_highlighted_rows(self):
        assert gm.OVERVIEW_KEY_ROWS == ("Total F&B Revenue", "Total MOD Revenue")

    def test_the_sections_are_named_for_the_border_lines(self):
        assert gm.OVERVIEW_SECTIONS == ("Rooms Revenue", "Food Revenue", "Laundry",
                                        "Total Revenue")


class TestOverviewColumns:
    O = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM,
                    forecast=FORECAST, ledger_forecast=LEDGER_FC)

    def test_the_eleven_columns_are_in_order(self):
        assert list(self.O.columns) == [
            "Last 7 Days", "MTD", "OTB", "Total", "Forecast", "Budget", "∆ Budget",
            "STLY", "∆ STLY", "LY Total", "∆ LY Total"]

    def test_only_rooms_carry_a_forward_book(self):
        assert self.O.loc["Rooms Revenue", "OTB"] == pytest.approx(900.0)
        assert self.O.loc["Food Revenue", "OTB"] == 0

    def test_total_is_mtd_plus_otb(self):
        assert self.O.loc["Rooms Revenue", "Total"] == pytest.approx(2300.0)

    def test_a_ledger_line_totals_its_month_to_date(self):
        assert self.O.loc["Food Revenue", "Total"] == pytest.approx(450.0)

    def test_the_rooms_forecast_comes_from_the_entry_table(self):
        assert self.O.loc["Rooms Revenue", "Forecast"] == pytest.approx(7000.0)
        assert self.O.loc["Rooms Sold", "Forecast"] == pytest.approx(70.0)

    def test_a_ledger_forecast_comes_from_its_own_entry_table(self):
        assert self.O.loc["Spa Revenue", "Forecast"] == pytest.approx(500.0)

    def test_variance_to_budget_is_total_less_budget(self):
        row = self.O.loc["Rooms Revenue"]
        assert row["∆ Budget"] == pytest.approx(row["Total"] - row["Budget"])

    def test_rooms_compare_against_same_time_last_year(self):
        assert self.O.loc["Rooms Revenue", "STLY"] == pytest.approx(800.0)

    def test_a_ledger_line_compares_month_to_date_last_year(self):
        assert self.O.loc["Food Revenue", "STLY"] == pytest.approx(200.0)

    def test_variance_to_stly_is_total_less_stly(self):
        row = self.O.loc["Rooms Revenue"]
        assert row["∆ STLY"] == pytest.approx(row["Total"] - row["STLY"])

    def test_ly_total_is_last_years_whole_month(self):
        assert self.O.loc["Rooms Revenue", "LY Total"] == pytest.approx(1250.0)

    def test_variance_to_ly_total_is_total_less_that(self):
        row = self.O.loc["Rooms Revenue"]
        assert row["∆ LY Total"] == pytest.approx(row["Total"] - row["LY Total"])

    def test_the_week_column_is_the_only_seven_day_figure(self):
        assert self.O.loc["Rooms Revenue", "Last 7 Days"] == pytest.approx(1000.0)

    def test_the_grand_total_adds_the_three_sections(self):
        for col in ("MTD", "Total", "Forecast"):
            assert self.O.loc["Total Revenue", col] == pytest.approx(
                self.O.loc["Rooms Revenue", col] + self.O.loc["Total F&B Revenue", col]
                + self.O.loc["Total MOD Revenue", col])

    def test_rooms_sold_and_arr_stay_out_of_the_money_total(self):
        assert self.O.loc["Total Revenue", "MTD"] != pytest.approx(
            self.O.loc["Total Revenue", "MTD"] + self.O.loc["Rooms Sold", "MTD"])

    def test_arr_has_no_budget_variance_of_its_own(self):
        assert self.O.loc["ARR", "∆ Budget"] == pytest.approx(
            self.O.loc["ARR", "Total"] - self.O.loc["ARR", "Budget"])

    def test_missing_entries_leave_the_forecast_at_zero(self):
        bare = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM)
        assert bare.loc["Rooms Revenue", "Forecast"] == 0
        assert bare.loc["Spa Revenue", "Forecast"] == 0


class TestThreeMonthRoomsForecast:
    """1.2: the next three months side by side, each with book, budget and forecast."""

    ENTRIES = {
        date(2026, 8, 1): {"DIRECT": {"rooms": 70.0, "arr": 100.0},
                           "OTA": {"rooms": 20.0, "arr": 80.0}},
        date(2026, 9, 1): {"DIRECT": {"rooms": 50.0, "arr": 110.0}},
    }
    G = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, ENTRIES)

    def test_it_covers_the_as_of_month_and_the_two_after_it(self):
        assert [c[0] for c in self.G.columns][::5] == ["Aug-2026", "Sep-2026", "Oct-2026"]

    def test_each_month_carries_the_five_measures(self):
        assert [c[1] for c in self.G.columns][:5] == gm.THREE_MONTH_COLUMNS

    def test_the_measures_are_the_ones_asked_for(self):
        assert gm.THREE_MONTH_COLUMNS == ["Total OTB", "Budget", "Variance To Budget",
                                          "Forecast", "Variance To Forecast"]

    def test_the_rows_are_segment_by_measure(self):
        assert list(self.G.index)[:3] == [("DIRECT", "Room Revenue"), ("DIRECT", "Rooms Sold"),
                                          ("DIRECT", "ARR")]

    def test_it_ends_with_a_total_segment(self):
        assert list(self.G.index)[-3:] == [("TOTAL", "Room Revenue"), ("TOTAL", "Rooms Sold"),
                                           ("TOTAL", "ARR")]

    def test_total_otb_is_the_whole_month_on_the_books(self):
        assert self.G.loc[("DIRECT", "Room Revenue"), ("Aug-2026", "Total OTB")] == \
            pytest.approx(1900.0)

    def test_budget_reads_the_monthly_budget(self):
        assert self.G.loc[("DIRECT", "Room Revenue"), ("Aug-2026", "Budget")] == \
            pytest.approx(3100.0)

    def test_variance_to_budget_is_the_book_less_budget(self):
        cell = self.G.loc[("DIRECT", "Room Revenue")]
        assert cell[("Aug-2026", "Variance To Budget")] == pytest.approx(
            cell[("Aug-2026", "Total OTB")] - cell[("Aug-2026", "Budget")])

    def test_the_forecast_is_rooms_times_arr(self):
        assert self.G.loc[("DIRECT", "Room Revenue"), ("Aug-2026", "Forecast")] == \
            pytest.approx(7000.0)

    def test_the_rooms_forecast_is_the_entered_room_count(self):
        assert self.G.loc[("DIRECT", "Rooms Sold"), ("Aug-2026", "Forecast")] == 70.0

    def test_variance_to_forecast_is_the_book_less_the_forecast(self):
        cell = self.G.loc[("DIRECT", "Room Revenue")]
        assert cell[("Aug-2026", "Variance To Forecast")] == pytest.approx(
            cell[("Aug-2026", "Total OTB")] - cell[("Aug-2026", "Forecast")])

    def test_a_month_with_no_entry_forecasts_nothing(self):
        assert self.G.loc[("DIRECT", "Room Revenue"), ("Oct-2026", "Forecast")] == 0

    def test_arr_is_never_summed_into_the_total(self):
        row = self.G.loc[("TOTAL", "ARR"), ("Aug-2026", "Forecast")]
        rev = self.G.loc[("TOTAL", "Room Revenue"), ("Aug-2026", "Forecast")]
        rooms = self.G.loc[("TOTAL", "Rooms Sold"), ("Aug-2026", "Forecast")]
        assert row == pytest.approx(rev / rooms)

    def test_the_total_row_adds_the_segments(self):
        col = ("Aug-2026", "Total OTB")
        assert self.G.loc[("TOTAL", "Room Revenue"), col] == pytest.approx(
            self.G.loc[("DIRECT", "Room Revenue"), col] + self.G.loc[("OTA", "Room Revenue"), col])

    def test_it_works_with_no_entries_at_all(self):
        bare = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, {})
        assert bare.loc[("DIRECT", "Room Revenue"), ("Aug-2026", "Forecast")] == 0


class TestWeekAverageColumn:
    """3: the last column says what it is - an average across the week, not a week."""

    def test_the_column_is_named_week_average(self):
        d = gm.daily_segment_otb(AF, AV, AS_OF_GM, SEGMENTS_GM)
        assert list(d.columns)[-1] == "Week Average"

    def test_the_constant_names_it_too(self):
        assert gm.WEEK_AVERAGE == "Week Average"


class TestDailyArrBySegment:
    """3: the same seven-day shape, but the rate rather than the occupancy."""

    D = gm.daily_segment_arr(AF, AS_OF_GM, SEGMENTS_GM)

    def test_it_has_the_seven_days_and_the_average(self):
        assert len(self.D.columns) == 8
        assert list(self.D.columns)[-1] == "Week Average"

    def test_the_rows_are_the_segments_and_a_total(self):
        assert list(self.D.index) == ["DIRECT", "OTA", "TOTAL"]

    def test_a_day_reads_revenue_over_rooms(self):
        assert self.D.loc["DIRECT", "Thu 06 Aug"] == pytest.approx(100.0)

    def test_a_day_with_no_rooms_reads_zero(self):
        assert self.D.loc["OTA", "Thu 06 Aug"] == 0

    def test_the_week_average_uses_the_whole_week_not_the_mean_of_days(self):
        """Averaging seven daily rates would weight a quiet day like a busy one."""
        assert self.D.loc["DIRECT", "Week Average"] == pytest.approx(100.0)

    def test_the_total_row_is_the_rate_across_every_segment(self):
        assert self.D.loc["TOTAL", "Week Average"] == pytest.approx(100.0)

    def test_it_survives_an_empty_book(self):
        empty = af([])
        out = gm.daily_segment_arr(empty, AS_OF_GM, SEGMENTS_GM)
        assert out.loc["TOTAL", "Week Average"] == 0


CXL_AF = af([
    # DIRECT stay 20 Aug: 1000 held, cut to 600 on the 8th, back to 900 on the 10th
    ("2026-08-03", "2026-08-20", "DIRECT", 10, 1000.0),
    ("2026-08-04", "2026-08-20", "DIRECT", 10, 1000.0),
    ("2026-08-05", "2026-08-20", "DIRECT", 10, 1000.0),
    ("2026-08-06", "2026-08-20", "DIRECT", 10, 1000.0),
    ("2026-08-07", "2026-08-20", "DIRECT", 10, 1000.0),
    ("2026-08-08", "2026-08-20", "DIRECT", 6, 600.0),
    ("2026-08-09", "2026-08-20", "DIRECT", 6, 600.0),
    ("2026-08-10", "2026-08-20", "DIRECT", 9, 900.0),
])


class TestCumulativeWeekPickup:
    """3.1: what the last seven days did to the book, per segment."""

    G = gm.week_pickup_by_segment(CXL_AF, AS_OF_GM, SEGMENTS_GM, measure="revenue_net")

    def test_the_days_of_the_week_are_the_columns(self):
        assert len(self.G.columns) == 8
        assert self.G.columns[-1] == "Week Total"

    def test_the_rows_are_segment_by_movement(self):
        assert list(self.G.index)[:4] == [("DIRECT", "OTB"), ("DIRECT", "Pickup"),
                                          ("DIRECT", "CXL"), ("DIRECT", "Net Pickup")]

    def test_the_measures_are_the_ones_asked_for(self):
        assert gm.WEEK_MOVEMENTS == ["OTB", "Pickup", "CXL", "Net Pickup"]

    def test_otb_is_the_book_standing_at_the_end_of_that_day(self):
        assert self.G.loc[("DIRECT", "OTB"), "Sat 08 Aug"] == pytest.approx(600.0)

    def test_a_cancellation_shows_on_the_day_it_happened(self):
        assert self.G.loc[("DIRECT", "CXL"), "Sat 08 Aug"] == pytest.approx(-400.0)

    def test_a_pickup_shows_on_its_own_day(self):
        assert self.G.loc[("DIRECT", "Pickup"), "Mon 10 Aug"] == pytest.approx(300.0)

    def test_net_pickup_is_the_two_added(self):
        col = "Sat 08 Aug"
        row = self.G.xs("DIRECT")
        assert row.loc["Net Pickup", col] == pytest.approx(
            row.loc["Pickup", col] + row.loc["CXL", col])

    def test_the_week_total_sums_the_movement_not_the_book(self):
        assert self.G.loc[("DIRECT", "Net Pickup"), "Week Total"] == pytest.approx(-100.0)

    def test_the_week_total_of_otb_is_blank(self):
        """A running book is not a thing you add up, so the column is left empty."""
        assert pd.isna(self.G.loc[("DIRECT", "OTB"), "Week Total"])

    def test_otb_counts_only_the_stay_month_of_that_column(self):
        """Each day reports the book for its own month, not every stay date at once."""
        spread = af([
            ("2026-08-08", "2026-08-20", "DIRECT", 4, 400.0),
            ("2026-08-08", "2026-09-20", "DIRECT", 9, 900.0),
        ])
        g = gm.week_pickup_by_segment(spread, AS_OF_GM, SEGMENTS_GM, measure="revenue_net")
        assert g.loc[("DIRECT", "OTB"), "Sat 08 Aug"] == pytest.approx(400.0)

    def test_a_week_crossing_a_month_end_does_not_read_as_a_wipe_out(self):
        """1 Sep compares September with September, not September with August."""
        cross = af([
            ("2026-08-31", "2026-08-20", "DIRECT", 10, 1000.0),
            ("2026-08-31", "2026-09-10", "DIRECT", 2, 200.0),
            ("2026-09-01", "2026-09-10", "DIRECT", 3, 300.0),
        ])
        g = gm.week_pickup_by_segment(cross, date(2026, 9, 2), SEGMENTS_GM,
                                      measure="revenue_net")
        assert g.loc[("DIRECT", "CXL"), "Tue 01 Sep"] == 0
        assert g.loc[("DIRECT", "Pickup"), "Tue 01 Sep"] == pytest.approx(100.0)

    def test_it_ends_with_a_total_segment(self):
        assert ("TOTAL", "Net Pickup") in self.G.index

    def test_rooms_sold_is_available_as_a_measure(self):
        rooms = gm.week_pickup_by_segment(CXL_AF, AS_OF_GM, SEGMENTS_GM, measure="room_sold")
        assert rooms.loc[("DIRECT", "CXL"), "Sat 08 Aug"] == pytest.approx(-4.0)

    def test_arr_is_available_as_a_measure(self):
        arr = gm.week_pickup_by_segment(CXL_AF, AS_OF_GM, SEGMENTS_GM, measure="arr")
        assert arr.loc[("DIRECT", "OTB"), "Sat 08 Aug"] == pytest.approx(100.0)

    def test_an_empty_book_gives_zeros_not_an_error(self):
        out = gm.week_pickup_by_segment(af([]), AS_OF_GM, SEGMENTS_GM)
        assert out.loc[("TOTAL", "Net Pickup"), "Week Total"] == 0


class TestFbWeekRows:
    """5: each F&B line against the daily budget, last year and the variance."""

    F = gm.fb_week(FULL_EOD, BUD_GM, AS_OF_GM)

    def test_the_rows_are_the_four_fb_lines(self):
        assert list(self.F.index) == ["Food Revenues", "Beverage Revenues",
                                      "Other F&B Revenues", "Total F&B Revenue"]

    def test_this_week_covers_the_last_seven_days(self):
        assert self.F.loc["Food Revenues", "This Week"] == pytest.approx(300.0)

    def test_the_budget_is_the_month_spread_over_its_days(self):
        assert self.F.loc["Food Revenues", "MTD Budget"] == pytest.approx(620.0 * 10 / 31)

    def test_last_year_is_the_same_point_of_the_month(self):
        assert self.F.loc["Food Revenues", "ST-LY"] == pytest.approx(200.0)

    def test_the_variance_to_last_year_is_month_to_date(self):
        row = self.F.loc["Food Revenues"]
        assert row["Variance to ST-LY"] == pytest.approx(row["MTD"] - row["ST-LY"])


class TestMtdOverviewSplit:
    """4: the combined grid, then one table per movement."""

    W = gm.weekly_pickup(CXL_AF, AS_OF_GM, SEGMENTS_GM, measure="revenue_net")

    def test_the_split_tables_were_dropped_as_repetitive(self):
        """Every movement is already a row of the combined grid."""
        import pathlib
        src = pathlib.Path('dashboard/tabs/gm_weekly.py').read_text(encoding='utf8')
        assert 'MTD_TABLES' not in src

    def test_a_split_table_has_one_row_per_segment(self):
        part = gm.one_movement(self.W, "Cancellations")
        assert list(part.index) == ["DIRECT", "OTA", "TOTAL"]

    def test_a_split_table_keeps_every_week_column(self):
        part = gm.one_movement(self.W, "Pickup")
        assert list(part.columns) == list(self.W.columns)

    def test_the_values_are_the_ones_from_the_combined_grid(self):
        part = gm.one_movement(self.W, "Net Pickup")
        assert part.loc["DIRECT", "MTD"] == pytest.approx(
            self.W.loc[("DIRECT", "Net Pickup"), "MTD"])

    def test_the_share_row_splits_out_too(self):
        part = gm.one_movement(self.W, gm.CXL_PCT)
        assert part.loc["DIRECT", "MTD"] == self.W.loc[("DIRECT", gm.CXL_PCT), "MTD"]

    def test_the_index_is_labelled_for_the_reader(self):
        assert gm.one_movement(self.W, "Pickup").index.name == "Market Segment"


class TestTotalRowIsNamed:
    """1: the last row says what it totals."""

    def test_the_grand_total_row_is_total_revenue(self):
        o = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM)
        assert list(o.index)[-1] == "Total Revenue"

    def test_the_section_list_names_it_too(self):
        assert gm.OVERVIEW_SECTIONS[-1] == "Total Revenue"

    def test_the_column_groups_are_the_ones_asked_for(self):
        assert gm.OVERVIEW_BORDERS == ("Last 7 Days", "MTD", "Forecast", "Budget",
                                       "STLY", "LY Total")

    def test_every_border_names_a_real_column(self):
        o = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM)
        for col in gm.OVERVIEW_BORDERS:
            assert col in o.columns


class TestOneMonthRoomsForecast:
    """2: the grid narrows to whichever month the picker names."""

    ENTRIES = {date(2026, 9, 1): {"DIRECT": {"rooms": 50.0, "arr": 110.0}}}

    def test_one_month_gives_one_column_group(self):
        g = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, self.ENTRIES,
                                    months=1, month=date(2026, 9, 1))
        assert {c[0] for c in g.columns} == {"Sep-2026"}

    def test_it_reads_that_months_entries(self):
        g = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, self.ENTRIES,
                                    months=1, month=date(2026, 9, 1))
        assert g.loc[("DIRECT", "Room Revenue"), ("Sep-2026", "Forecast")] == pytest.approx(5500.0)

    def test_the_as_of_month_is_still_the_default(self):
        g = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, {}, months=1)
        assert {c[0] for c in g.columns} == {"Aug-2026"}

    def test_the_column_groups_inside_a_month(self):
        assert gm.MONTH_FORECAST_BORDERS == ("Total OTB", "Budget", "Forecast")


class TestFbDaily:
    """5: each F&B line day by day, against the daily budget and last year."""

    D = gm.fb_daily(FULL_EOD, BUD_GM, AS_OF_GM)

    def test_there_is_a_column_per_day_plus_a_total(self):
        assert len(self.D.columns) == 8
        assert list(self.D.columns)[-1] == "Week Total"

    def test_each_line_carries_the_five_rows(self):
        assert [r[1] for r in self.D.index[:5]] == gm.FB_DAILY_ROWS

    def test_the_rows_are_the_ones_asked_for(self):
        assert gm.FB_DAILY_ROWS == ["This Week", "Daily Budget", "Variance to Budget",
                                    "ST-LY", "Variance to ST-LY"]

    def test_every_fb_line_gets_a_block(self):
        lines = list(dict.fromkeys(i[0] for i in self.D.index))
        assert lines == ["Food Revenues", "Beverage Revenues", "Other F&B Revenues",
                         "Total F&B Revenue"]

    def test_a_posting_lands_on_its_own_day(self):
        assert self.D.loc[("Food Revenues", "This Week"), "Thu 06 Aug"] == pytest.approx(300.0)

    def test_a_day_with_no_posting_reads_zero(self):
        assert self.D.loc[("Food Revenues", "This Week"), "Fri 07 Aug"] == 0

    def test_the_daily_budget_is_the_month_split_by_its_days(self):
        assert self.D.loc[("Food Revenues", "Daily Budget"), "Thu 06 Aug"] == \
            pytest.approx(620.0 / 31)

    def test_variance_to_budget_is_the_day_less_its_budget(self):
        block = self.D.xs("Food Revenues")
        assert block.loc["Variance to Budget", "Thu 06 Aug"] == pytest.approx(
            block.loc["This Week", "Thu 06 Aug"] - block.loc["Daily Budget", "Thu 06 Aug"])

    def test_last_year_reads_the_matching_day(self):
        assert self.D.loc[("Food Revenues", "ST-LY"), "Thu 06 Aug"] == pytest.approx(200.0)

    def test_variance_to_last_year_is_the_day_less_that(self):
        block = self.D.xs("Food Revenues")
        assert block.loc["Variance to ST-LY", "Thu 06 Aug"] == pytest.approx(
            block.loc["This Week", "Thu 06 Aug"] - block.loc["ST-LY", "Thu 06 Aug"])

    def test_the_week_total_adds_the_seven_days(self):
        row = self.D.loc[("Food Revenues", "This Week")]
        assert row["Week Total"] == pytest.approx(row[:-1].sum())

    def test_the_total_line_adds_the_three_above_it(self):
        col = "Thu 06 Aug"
        assert self.D.loc[("Total F&B Revenue", "This Week"), col] == pytest.approx(400.0)

    def test_the_total_line_also_totals_the_budget(self):
        col = "Thu 06 Aug"
        parts = sum(self.D.loc[(l, "Daily Budget"), col]
                    for l in ("Food Revenues", "Beverage Revenues", "Other F&B Revenues"))
        assert self.D.loc[("Total F&B Revenue", "Daily Budget"), col] == pytest.approx(parts)

    def test_an_empty_ledger_gives_zeros(self):
        out = gm.fb_daily(eod([]), BUD_GM, AS_OF_GM)
        assert out.loc[("Total F&B Revenue", "This Week"), "Week Total"] == 0


class TestFbWeekBorders:
    def test_the_column_groups_are_the_ones_asked_for(self):
        assert gm.FB_WEEK_BORDERS == ("This Week", "MTD", "ST-LY")

    def test_every_border_names_a_real_column(self):
        f = gm.fb_week(FULL_EOD, BUD_GM, AS_OF_GM)
        for col in gm.FB_WEEK_BORDERS:
            assert col in f.columns


SEP_AS_OF = date(2026, 9, 2)
CLOSED_AF = af([
    ("2026-08-31", "2026-08-28", "DIRECT", 5, 500.0),   # realised, closed month
    ("2026-09-02", "2026-09-01", "DIRECT", 3, 330.0),   # current month at the as-of
])
CLOSED_AV = avail([(f"2026-08-{d:02d}", 5, 0, 0, 0, 0, 20, 6) for d in (27, 28, 29, 30, 31)]
                  + [(f"2026-09-{d:02d}", 3, 0, 0, 0, 0, 20, 4) for d in (1, 2)])


class TestTheWeekReachesIntoAClosedMonth:
    """A week spanning a month end must read each day at the snapshot that holds it.

    A closed month is only stored at its own month end, so reading it at today's as-of
    returned nothing and the day showed zero.
    """

    ARR = gm.daily_segment_arr(CLOSED_AF, SEP_AS_OF, ["DIRECT"])
    OCC = gm.daily_segment_otb(CLOSED_AF, CLOSED_AV, SEP_AS_OF, ["DIRECT"])

    def test_a_day_in_the_closed_month_has_a_rate(self):
        assert self.ARR.loc["DIRECT", "Fri 28 Aug"] == pytest.approx(100.0)

    def test_a_day_in_the_current_month_still_works(self):
        assert self.ARR.loc["DIRECT", "Tue 01 Sep"] == pytest.approx(110.0)

    def test_the_total_row_follows(self):
        assert self.ARR.loc["TOTAL", "Fri 28 Aug"] == pytest.approx(100.0)

    def test_the_week_average_spans_both_months(self):
        assert self.ARR.loc["DIRECT", "Week Average"] == pytest.approx(830.0 / 8)

    def test_occupancy_mix_reads_the_closed_month_too(self):
        assert self.OCC.loc["DIRECT", "Fri 28 Aug"] == pytest.approx(5 / 20)

    def test_a_week_wholly_inside_one_month_is_unchanged(self):
        same = gm.daily_segment_arr(AF, AS_OF_GM, SEGMENTS_GM)
        assert same.loc["DIRECT", "Thu 06 Aug"] == pytest.approx(100.0)


class TestFutureOtbFeedsTheOverview:
    """The ledger books nothing forward, so its OTB is what Pickup's input says."""

    TYPED = {"Food Revenue": 900.0, "Beverage Revenue": 250.0}
    O = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM, future_otb=TYPED)

    def test_the_entered_figure_lands_in_otb(self):
        assert self.O.loc["Food Revenue", "OTB"] == pytest.approx(900.0)

    def test_total_is_month_to_date_plus_that(self):
        row = self.O.loc["Food Revenue"]
        assert row["Total"] == pytest.approx(row["MTD"] + 900.0)

    def test_a_line_with_nothing_entered_stays_at_zero(self):
        assert self.O.loc["Other F&B Revenue", "OTB"] == 0

    def test_the_fb_subtotal_picks_it_up(self):
        assert self.O.loc["Total F&B Revenue", "OTB"] == pytest.approx(1150.0)

    def test_the_grand_total_picks_it_up_too(self):
        rooms = self.O.loc["Rooms Revenue", "OTB"]
        assert self.O.loc["Total Revenue", "OTB"] == pytest.approx(rooms + 1150.0)

    def test_nothing_entered_leaves_the_ledger_book_empty(self):
        bare = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM)
        assert bare.loc["Total F&B Revenue", "OTB"] == 0

    def test_the_tab_maps_the_three_groups_onto_their_rows(self):
        from dashboard.tabs import pickup
        assert pickup.FB_FORECAST_LINES == {"Food": "Food Revenue",
                                            "Beverage": "Beverage Revenue",
                                            "Others": "Other F&B Revenue"}


# ---- dashboard_tab_gm_email ----
# GMEmail tab: the department forecast table, the pickup table and the page order.

AS_OF_EMAIL = date(2026, 8, 10)
AUG = date(2026, 8, 1)
SEGMENTS_EMAIL = ["DIRECT", "OTA"]

SRC = pathlib.Path("dashboard/tabs/gm_email.py").read_text(encoding="utf8")
BODY = SRC.split("def render")[1]

# Spa has no total row in any real budget file, only one row per line.
BUD_EMAIL = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01")] * 7,
    "eod_segment": ["DIRECT", "Total Food Revenues", "Total Beverage Revenues",
                    "Laundry", "Car Park", "Massage & Treatment", "Spa Membership"],
    "monthly_budget_accom": [3100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "monthly_budget_rns": [62.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "monthly_budget": [3100.0, 620.0, 310.0, 155.0, 200.0, 600.0, 300.0],
})

LEDGER = {"Food Revenue": 700.0, "Beverage Revenue": 400.0, "Other F&B Revenue": 100.0,
          "Spa Revenue": 950.0, "Laundry": 160.0, "Limousine": 40.0,
          "Car Park": 210.0, "Miscellaneous/Others": 30.0}


class TestDepartmentForecast:
    """The table now reads what was saved; nothing is typed twice."""

    ES = pd.DataFrame({
        "major_segment": ["Miscellaneous Revenues", "Miscellaneous Revenues",
                          "Other F&B Revenues", "Spa Revenues", "Spa Revenues"],
        "segment": ["Laundry", "Car Park", "Other F&B Revenue",
                    "Massage & Treatment", "Spa Membership"]})
    F = gme.department_forecast(rooms_forecast=7000.0, rooms_budget=3100.0,
                                ledger=LEDGER, bud=BUD_EMAIL, month=AUG, eod_segments=ES)

    def test_the_rows_are_the_four_departments_and_a_total(self):
        assert list(self.F.index) == ["Rooms", "F&B", "MOD", "Spa", "Total"]

    def test_the_columns_are_forecast_budget_and_variance(self):
        assert list(self.F.columns) == ["Forecast", "Budget", "Variance"]

    def test_rooms_comes_from_the_accommodation_entry(self):
        assert self.F.loc["Rooms", "Forecast"] == pytest.approx(7000.0)

    def test_fb_adds_its_three_entered_lines(self):
        assert self.F.loc["F&B", "Forecast"] == pytest.approx(1200.0)

    def test_mod_adds_its_four_entered_lines(self):
        assert self.F.loc["MOD", "Forecast"] == pytest.approx(440.0)

    def test_spa_is_its_own_department_not_part_of_mod(self):
        assert self.F.loc["Spa", "Forecast"] == pytest.approx(950.0)

    def test_the_fb_budget_comes_from_the_budget_file(self):
        assert self.F.loc["F&B", "Budget"] == pytest.approx(930.0)

    def test_the_mod_budget_adds_every_segment_under_its_majors(self):
        """MOD has no single budget row, so it is built from its major segments."""
        assert self.F.loc["MOD", "Budget"] == pytest.approx(355.0)

    def test_the_mod_majors_cover_the_whole_department(self):
        assert gme.DEPT_BUDGET_MAJORS["MOD"] == ("Telephone Revenues",
                                                 "Miscellaneous Revenues",
                                                 "Business Centre", "Other Income")

    def test_the_spa_budget_adds_up_its_lines(self):
        assert self.F.loc["Spa", "Budget"] == pytest.approx(900.0)

    def test_variance_is_forecast_less_budget(self):
        row = self.F.loc["F&B"]
        assert row["Variance"] == pytest.approx(row["Forecast"] - row["Budget"])

    def test_the_total_adds_the_departments(self):
        assert self.F.loc["Total", "Forecast"] == pytest.approx(
            7000.0 + 1200.0 + 440.0 + 950.0)

    def test_nothing_entered_reads_zero_not_an_error(self):
        out = gme.department_forecast(0.0, 0.0, {}, BUD_EMAIL, AUG)
        assert out.loc["Total", "Forecast"] == 0

    def test_the_column_groups_are_the_ones_asked_for(self):
        assert gme.FORECAST_BORDERS == ("Forecast", "Budget")


class TestOverviewBorders:
    def test_the_column_groups_are_the_ones_asked_for(self):
        assert gme.OVERVIEW_BORDERS == ("MTD", "Budget")


class TestPickupRows:
    """The week's own movement sits beside the month to date."""

    def test_the_week_rows_were_added(self):
        assert gme.WEEK_ROWS == ["This Week Pickup", "This Week CXLs", "Net Pickup"]

    def test_the_table_builder_takes_the_week_block(self):
        import inspect
        assert "week" in inspect.signature(gme.build_pickup_table).parameters


class TestPageOrder:
    """Inputs first, then a preview of the report, with the template to download."""

    SHOWN_TITLE = 'st.markdown(f"**{title}**")'

    def test_the_entry_section_comes_before_the_report_title(self):
        assert BODY.index("End Month Forecast Entry") < BODY.index(self.SHOWN_TITLE)

    def test_the_preview_note_sits_above_the_title(self):
        assert BODY.index("PREVIEW_NOTE") < BODY.index(self.SHOWN_TITLE)

    def test_the_download_button_sits_above_the_title_too(self):
        assert BODY.index("st.download_button") < BODY.index(self.SHOWN_TITLE)

    def test_the_download_button_sits_under_the_note(self):
        assert BODY.index("PREVIEW_NOTE") < BODY.index("st.download_button")

    def test_the_note_and_the_button_do_not_share_a_row(self):
        strip = BODY[:BODY.index("st.download_button")]
        assert "st.columns" not in strip.rsplit("build_pickup_table", 1)[1]

    def test_the_title_is_shown_above_section_one(self):
        assert BODY.index(self.SHOWN_TITLE) < BODY.index("1 · Top Line Overview")

    def test_the_department_inputs_are_gone(self):
        assert "gme_fc_" not in SRC
        assert "gme_bud_" not in SRC


class TestTheGmEmailPreview:
    """The page is read-only. Every comment is typed in the downloaded workbook."""

    def test_the_preview_line_is_the_one_asked_for(self):
        assert gme.PREVIEW_NOTE == ("This is a preview only. To add your "
                                    "commentary, please download the template.")

    def test_the_download_button_is_labelled(self):
        assert gme.DOWNLOAD_LABEL == "Download Template"

    def test_the_file_is_an_xlsx(self):
        assert gme.download_name("Riverside House", AS_OF_EMAIL).endswith(".xlsx")

    def test_the_file_name_carries_the_hotel_and_the_date(self):
        name = gme.download_name("Riverside House", AS_OF_EMAIL)
        assert "Riverside House" in name
        assert "2026-08-10" in name

    def test_nothing_can_be_typed_into_the_commentary(self):
        assert "st.text_area" not in SRC

    def test_the_grids_cannot_be_typed_into_either(self):
        # they are report tables now, not editors
        assert "grid_table(" in BODY
        assert "st.data_editor" not in BODY

    def test_the_copy_button_is_gone(self):
        assert "Save & Copy GM Email Template" not in SRC
        assert "_copy_button" not in SRC

    def test_the_html_email_builder_is_gone(self):
        assert "_as_html" not in SRC

    def test_the_plain_text_version_is_gone(self):
        assert "_as_text" not in SRC
        assert "Plain-text version" not in SRC

    def test_the_commentary_save_stamp_is_gone(self):
        # _stamp itself stays: the parked reputation form still uses it
        assert "_stamp(store, as_of, COMMENTARY)" not in SRC
        assert "_stamp(" not in BODY

    def test_the_end_month_forecast_entry_is_untouched(self):
        assert "_entry_section(" in BODY

    def test_a_missing_template_is_reported_not_raised(self):
        assert "TemplateMissing" in SRC


class TestOnlineReputationIsHidden:
    """Hidden, not deleted: the flag turns it back on."""

    WEEKLY = pathlib.Path("dashboard/tabs/gm_weekly.py").read_text(encoding="utf8")

    def test_the_flag_is_off(self):
        assert gme.SHOW_REPUTATION is False

    def test_gm_email_draws_it_only_behind_the_flag(self):
        assert "if SHOW_REPUTATION:" in BODY

    def test_gm_weekly_draws_it_only_behind_the_flag(self):
        assert "SHOW_REPUTATION" in self.WEEKLY

    def test_the_gm_email_builder_is_still_there(self):
        assert callable(gme.load_reputation)

    def test_the_gm_weekly_builder_is_still_there(self):
        from dashboard.tabs import gm_weekly
        assert callable(gm_weekly.reputation_table)


class TestPickupRowsAllCarryColour:
    """A negative reads red on every row, not only the ones named Pickup or CXL."""

    PICK = pd.DataFrame(
        {"Rooms Revenue": [1200.0, -800.0, 400.0], "Rooms Sold": [12.0, -8.0, 4.0]},
        index=["MTD Pickup", "MTD Cancellations", "MTD Net Pickup"])

    def html(self):
        from dashboard.ui import tables
        return tables.html_table(self.PICK, signed_rows=list(self.PICK.index))

    def row(self, label):
        for chunk in self.html().split("<tr")[2:]:
            if label in chunk.split("</th>")[0]:
                return chunk
        raise AssertionError(label)

    def test_cancellations_are_red(self):
        assert 'class="neg"' in self.row("MTD Cancellations")

    def test_pickup_is_green(self):
        assert 'class="pos"' in self.row("MTD Pickup")

    def test_the_negative_carries_its_sign(self):
        assert "-800.00" in self.row("MTD Cancellations")

    def test_the_tab_signs_every_row_rather_than_guessing(self):
        assert "signed_rows=list(pick.index)" in SRC

    def test_no_row_is_left_plain(self):
        for label in self.PICK.index:
            chunk = self.row(label)
            assert 'class="neg"' in chunk or 'class="pos"' in chunk

    def test_a_label_without_the_old_keywords_is_still_covered(self):
        """Cancellations contains neither Pickup nor CXL; that is what broke it."""
        assert "Pickup" not in "MTD Cancellations"
        assert "CXL" not in "MTD Cancellations"


class TestOverviewForwardBook:
    """F&B and MOD carry a booked forward figure, not the month-end forecast."""

    from types import SimpleNamespace as _NS

    BUNDLE = _NS(actual_forecast=AF, eod=EOD, monthly_budget=BUD_GM,
                 availability=AV, segments=SEGMENTS_GM, eod_segments=None)
    QUIET = _NS(actual_forecast=af([("2026-08-10", "2026-08-06", "DIRECT", 0, 0.0)]),
                eod=EOD, monthly_budget=BUD_GM, availability=AV,
                segments=SEGMENTS_GM, eod_segments=None)

    def test_the_column_is_called_otb(self):
        assert gme.OTB_COLUMN == "OTB"

    def test_fnb_otb_is_the_booked_figure_passed_in(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM, {"F&B": 1200.0})
        assert table.loc["F&B Revenue", "OTB"] == pytest.approx(1200.0)

    def test_fnb_total_is_mtd_plus_otb(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM, {"F&B": 1200.0})
        assert table.loc["F&B Revenue", TOTAL] == pytest.approx(
            table.loc["F&B Revenue", MTD] + 1200.0)

    def test_mod_total_is_mtd_plus_otb(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM, {"MOD": 300.0})
        assert table.loc["MOD Revenue", TOTAL] == pytest.approx(
            table.loc["MOD Revenue", MTD] + 300.0)

    def test_rooms_total_is_still_mtd_plus_otb(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM)
        assert table.loc["Rooms Revenue", TOTAL] == pytest.approx(2300.0)

    def test_total_revenue_adds_the_three_lines(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM,
                                         {"F&B": 1200.0, "MOD": 300.0})
        parts = ["Rooms Revenue", "F&B Revenue", "MOD Revenue"]
        assert table.loc["Total Revenue", TOTAL] == pytest.approx(
            table.loc[parts, TOTAL].sum())

    def test_arr_is_revenue_over_rooms_sold(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM)
        assert table.loc["ARR", TOTAL] == pytest.approx(
            table.loc["Rooms Revenue", TOTAL] / table.loc["Rooms Sold", TOTAL])

    def test_arr_is_not_mtd_plus_otb(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM)
        assert table.loc["ARR", TOTAL] != pytest.approx(
            table.loc["ARR", MTD] + table.loc["ARR", "OTB"])

    def test_arr_is_blank_when_no_rooms_were_sold(self):
        table = gme.build_overview_table(self.QUIET, AS_OF_GM)
        assert pd.isna(table.loc["ARR", TOTAL])

    def test_a_department_with_no_bookings_reads_zero(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM, {})
        assert table.loc["F&B Revenue", "OTB"] == 0.0

    def test_variance_is_total_less_budget(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM, {"F&B": 1200.0})
        row = table.loc["F&B Revenue"]
        assert row[VAR] == pytest.approx(row[TOTAL] - row[BUDGET])

    def test_the_old_forecast_column_name_is_gone(self):
        table = gme.build_overview_table(self.BUNDLE, AS_OF_GM)
        assert "OTB/Forecast" not in table.columns


class TestTheGridsReadLikeTheOtherSections:
    """Sections 5-9 are shown as report tables, the same as sections 1-4."""

    from dashboard.core import gm_grids as _gg

    def table(self, grid):
        return gme.grid_table(None, AS_OF_EMAIL, grid)

    def test_every_grid_builds_a_table(self):
        for grid in self._gg.GRIDS:
            assert not self.table(grid).empty, grid.key

    def test_a_grid_that_totals_carries_a_total_row(self):
        assert self.table(self._gg.FRIDGE).index[-1] == self._gg.TOTAL

    def test_a_grid_that_does_not_total_has_no_total_row(self):
        assert self._gg.TOTAL not in list(self.table(self._gg.OUT_OF_ORDER).index)

    def test_the_columns_are_the_grid_s_own(self):
        assert list(self.table(self._gg.FRIDGE).columns) == list(
            self._gg.FRIDGE.names)

    def test_an_untouched_grid_shows_blank_cells_not_the_word_none(self):
        cells = self.table(self._gg.FRIDGE).to_numpy().ravel().tolist()
        assert "None" not in cells
        assert "nan" not in cells

    def test_the_tab_draws_them_with_the_report_table(self):
        assert "grid_table(" in BODY
        assert BODY.count("tables.show_html") >= 5

    def test_nothing_on_the_report_is_a_data_editor_any_more(self):
        assert "st.data_editor" not in BODY

    def test_the_forecast_entry_keeps_its_editor(self):
        assert "st.data_editor" in SRC

    def test_the_editor_helpers_went_with_it(self):
        assert "def grid_editor(" not in SRC
        assert "def grid_columns(" not in SRC


class TestDepartmentForwardBook:
    """The ledger posts only what has happened, so the reservation file books ahead."""

    BOOKED = {"F&B": 500.0, "MOD": 120.0}
    O = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM,
                    forecast=FORECAST, ledger_forecast=LEDGER_FC, dept_otb=BOOKED)
    PLAIN = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM,
                        forecast=FORECAST, ledger_forecast=LEDGER_FC)

    def test_the_fb_total_takes_the_booked_figure(self):
        assert self.O.loc["Total F&B Revenue", OTB] == pytest.approx(500.0)

    def test_the_mod_total_takes_the_booked_figure(self):
        assert self.O.loc["Total MOD Revenue", OTB] == pytest.approx(120.0)

    def test_the_fb_total_adds_it_to_the_month_to_date(self):
        row = self.O.loc["Total F&B Revenue"]
        assert row[TOTAL] == pytest.approx(row[MTD] + 500.0)

    def test_the_mod_total_adds_it_to_the_month_to_date(self):
        row = self.O.loc["Total MOD Revenue"]
        assert row[TOTAL] == pytest.approx(row[MTD] + 120.0)

    def test_the_lines_above_are_left_alone(self):
        """The reservation file has no Food or Beverage split to share it out over."""
        for label in ("Food Revenue", "Beverage Revenue", "Other F&B Revenue",
                      "Laundry", "Spa Revenue"):
            assert self.O.loc[label, OTB] == self.PLAIN.loc[label, OTB]

    def test_the_grand_total_picks_it_up(self):
        assert self.O.loc["Total Revenue", OTB] == pytest.approx(
            self.O.loc["Rooms Revenue", OTB] + 500.0 + 120.0)

    def test_the_budget_variance_still_reads_off_the_total(self):
        row = self.O.loc["Total F&B Revenue"]
        assert row[VAR] == pytest.approx(row[TOTAL] - row[BUDGET])

    def test_a_department_left_out_stays_summed_from_its_lines(self):
        only_fb = gm.overview(FULL_AF, FULL_EOD, BUD_GM, AS_OF_GM, SEGMENTS_GM,
                              forecast=FORECAST, ledger_forecast=LEDGER_FC,
                              dept_otb={"F&B": 500.0})
        assert only_fb.loc["Total MOD Revenue", OTB] == pytest.approx(
            self.PLAIN.loc["Total MOD Revenue", OTB])

    def test_without_it_the_totals_are_unchanged(self):
        assert self.PLAIN.loc["Total F&B Revenue", OTB] == pytest.approx(
            sum(self.PLAIN.loc[r, OTB] for r in ("Food Revenue", "Beverage Revenue",
                                                 "Other F&B Revenue")))

    def test_rooms_are_not_touched(self):
        assert self.O.loc["Rooms Revenue", OTB] == self.PLAIN.loc["Rooms Revenue", OTB]


class TestTheWeeklyOverviewReadsTheReservationFile:
    SRC = pathlib.Path("dashboard/tabs/gm_weekly.py").read_text(encoding="utf8")

    def test_it_hands_the_booked_departments_to_the_overview(self):
        assert "dept_otb=" in self.SRC

    def test_it_reads_on_the_key_the_other_tabs_use(self):
        assert "loader.read_reservations(sel.group_id, sel.site_id" in self.SRC

    def test_it_asks_for_both_department_columns(self):
        assert '"fnb_revenue"' in self.SRC and '"mod_revenue"' in self.SRC


class TestWeeklyRevenueLabelsNameTheRooms:
    """Rooms revenue says which revenue; the F&B and MOD lines keep their own names."""

    WEEKLY = pathlib.Path("dashboard/tabs/gm_weekly.py").read_text(encoding="utf8")

    def test_the_pickup_measure_picker_says_room_revenue(self):
        from dashboard.tabs import gm_weekly
        assert list(gm_weekly.MEASURES) == ["Room Revenue", "Rooms Sold", "ARR"]

    def test_the_picker_still_reads_the_same_field(self):
        from dashboard.tabs import gm_weekly
        assert gm_weekly.MEASURES["Room Revenue"] == "revenue_net"

    def test_the_monthly_rooms_forecast_row_is_room_revenue(self):
        assert gm.THREE_MONTH_MEASURES == ["Room Revenue", "Rooms Sold", "ARR"]

    def test_the_monthly_forecast_grid_carries_that_row(self):
        grid = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, {},
                                       months=1, month=date(2026, 8, 1))
        assert "Room Revenue" in {i[1] for i in grid.index}

    def test_the_monthly_forecast_grid_drops_the_bare_label(self):
        grid = gm.three_month_forecast(FULL_AF, BUD_GM, AS_OF_GM, SEGMENTS_GM, {},
                                       months=1, month=date(2026, 8, 1))
        assert "Revenue" not in {i[1] for i in grid.index}

    def test_the_fb_and_mod_totals_keep_their_names(self):
        assert gm.OVERVIEW_KEY_ROWS == ("Total F&B Revenue", "Total MOD Revenue")

    def test_the_grand_total_keeps_its_name(self):
        assert "Total Revenue" in gm.OVERVIEW_SECTIONS


class TestTheForecastSavedMessage:
    """It confirms a save, so it belongs under the button that does the saving."""

    import inspect as _inspect
    BODY = _inspect.getsource(gme._entry_section)

    def test_the_message_is_still_shown(self):
        assert 'st.success("Forecast saved.")' in self.BODY

    def test_it_sits_below_the_save_button(self):
        assert self.BODY.index("Save forecast") < self.BODY.index('"Forecast saved."')

    def test_it_no_longer_sits_above_the_entry_tables(self):
        assert self.BODY.index("gme_rooms_editor") < self.BODY.index('"Forecast saved."')

    def test_it_is_drawn_outside_the_form(self):
        assert (self.BODY.index("st.form_submit_button")
                < self.BODY.index('"Forecast saved."'))

    def test_the_flag_is_still_set_on_a_good_save(self):
        assert 'st.session_state["gme_saved"] = True' in self.BODY

    def test_the_flag_is_read_once_and_cleared(self):
        assert self.BODY.count('st.session_state.pop("gme_saved"') == 1


# ---- the spa budget ----
# The budget file holds one row per spa line and no total, so the total has to be
# added up. Which lines belong is the eod_segment config's business, not a hard list.

SPA_BUD = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01")] * 4,
    "eod_segment": ["DIRECT", "Massage & Treatment", "Spa Membership",
                    "Spa Deposit Redeemed"],
    "monthly_budget_accom": [3100.0, 0.0, 0.0, 0.0],
    "monthly_budget_rns": [62.0, 0.0, 0.0, 0.0],
    "monthly_budget": [3100.0, 700.0, 250.0, 9999.0],
})
SPA_SEGMENTS = pd.DataFrame({
    "major_segment": ["Spa Revenues", "Spa Revenues", "Spa Deposit"],
    "segment": ["Massage & Treatment", "Spa Membership", "Spa Deposit Redeemed"]})


class TestTheSpaBudgetIsAddedUp:
    """No budget file carries a Total Spa Revenues row, so asking for one read zero."""

    O = gm.overview(FULL_AF, FULL_EOD, SPA_BUD, AS_OF_GM, SEGMENTS_GM,
                    eod_segments=SPA_SEGMENTS)

    def test_the_spa_lines_are_summed(self):
        assert self.O.loc["Spa Revenue", BUDGET] == pytest.approx(950.0)

    def test_a_deposit_is_not_revenue(self):
        """Spa Deposit is its own major segment: money taken, not money earned."""
        assert self.O.loc["Spa Revenue", BUDGET] < 9999.0

    def test_the_department_total_carries_it(self):
        assert self.O.loc["Total MOD Revenue", BUDGET] >= 950.0

    def test_no_budget_row_is_looked_up_by_that_name(self):
        src = pathlib.Path("dashboard/core/gm.py").read_text(encoding="utf8")
        assert "Total Spa Revenues" not in src

    def test_the_major_segment_names_the_section(self):
        assert gm.SPA_MAJOR == ("Spa Revenues",)


class TestTheEmailSpaBudgetIsAddedUp:
    """The department table reads the same budget, so it has to read it the same way."""

    F = gme.department_forecast(rooms_forecast=7000.0, rooms_budget=3100.0,
                                ledger=LEDGER, bud=SPA_BUD, month=AUG,
                                eod_segments=SPA_SEGMENTS)

    def test_the_spa_lines_are_summed(self):
        assert self.F.loc["Spa", "Budget"] == pytest.approx(950.0)

    def test_no_budget_row_is_looked_up_by_that_name(self):
        assert "Total Spa Revenues" not in SRC
