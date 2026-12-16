"""dashboard/core metrics and forecast."""

from datetime import date
import pandas as pd
import pytest

from dashboard.core import metrics
from dashboard.core import forecast, site_config as sc


# ---- dashboard_metrics ----
# Dashboard aggregations: OTB, pickup, ST-LY, occupancy, budget lookup, cancellation split.

def af_metrics(rows):
    """actual_forecast shaped frame from (as_of, stay_date, ms_dor, rate_plan, rooms, revenue)."""
    return pd.DataFrame(
        [
            {
                "as_of": pd.Timestamp(a),
                "stay_date": pd.Timestamp(s),
                "ms_dor": seg,
                "rate_plan": rp,
                "room_sold": rooms,
                "revenue_net": rev,
            }
            for a, s, seg, rp, rooms, rev in rows
        ]
    )


def avail_metrics(rows):
    """availability shaped frame from (stay_date, room_sold, comp, house_use, dfs, roos, stock, sleepers)."""
    cols = ["stay_date", "room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    out = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    out["stay_date"] = pd.to_datetime(out["stay_date"])
    return out


def budget(rows):
    """monthly_budget shaped frame from (month, eod_segment, accom, rns, total)."""
    out = pd.DataFrame(
        [
            {"month": pd.Timestamp(m), "eod_segment": seg,
             "monthly_budget_accom": accom, "monthly_budget_rns": rns, "monthly_budget": total}
            for m, seg, accom, rns, total in rows
        ]
    )
    return out


AF_METRICS = af_metrics([
    ("2026-08-23", "2026-08-25", "DIRECT", "DIRBB", 2, 200.0),
    ("2026-08-23", "2026-08-25", "OTA", "SFBB", 3, 240.0),
    ("2026-08-23", "2026-08-26", "DIRECT", "DIRBB", 1, 110.0),
    ("2026-08-22", "2026-08-25", "DIRECT", "DIRBB", 1, 100.0),
    ("2026-08-22", "2026-08-25", "OTA", "SFBB", 4, 320.0),
    ("2025-08-23", "2025-08-25", "DIRECT", "DIRBB", 5, 400.0),
])


class TestTotals:
    def test_sums_rooms_and_revenue_at_one_as_of_over_a_stay_range(self):
        t = metrics.totals(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26))
        assert t.rooms == 6
        assert t.revenue == pytest.approx(550.0)

    def test_stay_range_is_inclusive_at_both_ends(self):
        t = metrics.totals(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 25))
        assert t.rooms == 5
        assert t.revenue == pytest.approx(440.0)

    def test_filters_by_segment(self):
        t = metrics.totals(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26), segment="DIRECT")
        assert t.rooms == 3
        assert t.revenue == pytest.approx(310.0)

    def test_filters_by_rate_plan(self):
        t = metrics.totals(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26), rate_plan="SFBB")
        assert t.rooms == 3
        assert t.revenue == pytest.approx(240.0)

    def test_an_as_of_with_no_rows_is_zero_not_an_error(self):
        t = metrics.totals(AF_METRICS, date(2026, 1, 1), date(2026, 8, 25), date(2026, 8, 26))
        assert t.rooms == 0
        assert t.revenue == 0

    def test_an_empty_frame_is_zero(self):
        t = metrics.totals(AF_METRICS.iloc[0:0], date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26))
        assert t.rooms == 0
        assert t.revenue == 0


class TestPickup:
    def test_is_the_movement_between_consecutive_as_of_dates(self):
        # 25 Aug: as-of 23 has 5 rooms/440, as-of 22 has 5 rooms/420 -> +0 rooms / +20 revenue
        p = metrics.pickup(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 25))
        assert p.rooms == 0
        assert p.revenue == pytest.approx(20.0)

    def test_counts_wholly_new_stay_dates_as_pickup(self):
        p = metrics.pickup(AF_METRICS, date(2026, 8, 23), date(2026, 8, 26), date(2026, 8, 26))
        assert p.rooms == 1
        assert p.revenue == pytest.approx(110.0)

    def test_respects_the_segment_filter(self):
        p = metrics.pickup(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 25), segment="OTA")
        assert p.rooms == -1
        assert p.revenue == pytest.approx(-80.0)


class TestStly:
    def test_shifts_both_the_as_of_and_the_stay_range_back_one_year(self):
        s = metrics.stly(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 25))
        assert s.rooms == 5
        assert s.revenue == pytest.approx(400.0)

    def test_is_zero_when_last_year_has_no_matching_snapshot(self):
        s = metrics.stly(AF_METRICS, date(2026, 8, 23), date(2026, 8, 26), date(2026, 8, 26))
        assert s.rooms == 0


class TestArr:
    def test_is_revenue_over_rooms(self):
        assert metrics.arr(440.0, 5) == pytest.approx(88.0)

    def test_zero_rooms_yields_zero_not_a_division_error(self):
        assert metrics.arr(440.0, 0) == 0

    def test_zero_revenue_and_zero_rooms_yields_zero(self):
        assert metrics.arr(0, 0) == 0


class TestOccupancy:
    def test_is_rooms_over_rooms_available(self):
        assert metrics.occupancy(50, 200) == pytest.approx(0.25)

    def test_zero_available_yields_zero(self):
        assert metrics.occupancy(50, 0) == 0


AVAIL = avail_metrics([
    ("2026-08-25", 5, 1, 0, 2, 1, 100, 8),
    ("2026-08-26", 4, 0, 1, 3, 0, 100, 6),
])


class TestRoomsAvailable:
    def test_is_total_stock_less_dfs_matching_the_workbook(self):
        assert metrics.rooms_available(AVAIL, date(2026, 8, 25), date(2026, 8, 25)) == 98

    def test_sums_across_a_date_range(self):
        assert metrics.rooms_available(AVAIL, date(2026, 8, 25), date(2026, 8, 26)) == 195

    def test_a_range_with_no_rows_is_zero(self):
        assert metrics.rooms_available(AVAIL, date(2026, 1, 1), date(2026, 1, 2)) == 0


class TestAvailMetric:
    def test_sums_any_availability_column_over_a_range(self):
        assert metrics.avail_metric(AVAIL, date(2026, 8, 25), date(2026, 8, 26), "dfs") == 5
        assert metrics.avail_metric(AVAIL, date(2026, 8, 25), date(2026, 8, 26), "roos") == 1

    def test_vacant_follows_the_schema_definition(self):
        # 100 - 5 - 1 - 0 - 2 - 1 = 91
        assert metrics.vacant(AVAIL, date(2026, 8, 25), date(2026, 8, 25)) == 91


BUD_METRICS = budget([
    ("2026-08-01", "DIRECT", 3100.0, 31.0, 3100.0),
    ("2026-08-01", "OTA", 6200.0, 62.0, 6200.0),
    ("2026-07-01", "DIRECT", 3000.0, 30.0, 3000.0),
])


class TestBudgetMonth:
    def test_sums_a_field_for_a_month_across_all_segments(self):
        assert metrics.budget_month(BUD_METRICS, date(2026, 8, 1), "monthly_budget_accom") == pytest.approx(9300.0)

    def test_filters_to_one_segment(self):
        assert metrics.budget_month(BUD_METRICS, date(2026, 8, 1), "monthly_budget_rns", segment="OTA") == pytest.approx(62.0)

    def test_accepts_any_day_in_the_month(self):
        assert metrics.budget_month(BUD_METRICS, date(2026, 8, 23), "monthly_budget_accom") == pytest.approx(9300.0)

    def test_a_month_with_no_budget_rows_is_zero(self):
        assert metrics.budget_month(BUD_METRICS, date(2026, 9, 1), "monthly_budget_accom") == 0

    def test_an_unknown_segment_is_zero(self):
        assert metrics.budget_month(BUD_METRICS, date(2026, 8, 1), "monthly_budget_accom", segment="NOPE") == 0

    def test_range_sums_whole_months_between_two_bounds(self):
        got = metrics.budget_range(BUD_METRICS, date(2026, 7, 1), date(2026, 8, 1), "monthly_budget_accom")
        assert got == pytest.approx(12300.0)


class TestBudgetDaily:
    def test_is_the_monthly_budget_divided_by_days_in_that_month(self):
        assert metrics.budget_daily(BUD_METRICS, date(2026, 8, 23), "monthly_budget_accom", segment="DIRECT") == pytest.approx(100.0)

    def test_prorated_multiplies_the_daily_rate_by_days_elapsed(self):
        got = metrics.budget_prorated(BUD_METRICS, date(2026, 8, 10), "monthly_budget_accom", segment="DIRECT")
        assert got == pytest.approx(1000.0)


class TestByGroup:
    def test_returns_rooms_and_revenue_per_segment(self):
        got = metrics.by_group(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26), by="ms_dor")
        assert got.loc["DIRECT", "rooms"] == 3
        assert got.loc["OTA", "revenue"] == pytest.approx(240.0)

    def test_reindexes_to_a_supplied_segment_list_filling_absent_segments_with_zero(self):
        got = metrics.by_group(
            AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26),
            by="ms_dor", index=["DIRECT", "OTA", "MICE"],
        )
        assert list(got.index) == ["DIRECT", "OTA", "MICE"]
        assert got.loc["MICE", "rooms"] == 0
        assert got.loc["MICE", "revenue"] == 0

    def test_groups_by_rate_plan_too(self):
        got = metrics.by_group(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26), by="rate_plan")
        assert got.loc["DIRBB", "rooms"] == 3


class TestDaily:
    def test_returns_one_row_per_stay_date_in_the_range(self):
        got = metrics.daily(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 27))
        assert list(got.index) == [date(2026, 8, 25), date(2026, 8, 26), date(2026, 8, 27)]

    def test_dates_with_no_bookings_are_zero_not_missing(self):
        got = metrics.daily(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 27))
        assert got.loc[date(2026, 8, 27), "rooms"] == 0
        assert got.loc[date(2026, 8, 27), "revenue"] == 0

    def test_aggregates_all_segments_for_a_date(self):
        got = metrics.daily(AF_METRICS, date(2026, 8, 23), date(2026, 8, 25), date(2026, 8, 26))
        assert got.loc[date(2026, 8, 25), "rooms"] == 5
        assert got.loc[date(2026, 8, 25), "revenue"] == pytest.approx(440.0)


class TestMovement:
    """The Cancellations split: negative day-over-day movement is a cancellation."""

    MOVE = af_metrics([
        # stay 25th: 100 -> 60  (a 40 cancellation)
        ("2026-08-22", "2026-08-25", "DIRECT", "R", 2, 100.0),
        ("2026-08-23", "2026-08-25", "DIRECT", "R", 1, 60.0),
        # stay 26th: 0 -> 90    (a 90 pickup)
        ("2026-08-23", "2026-08-26", "DIRECT", "R", 1, 90.0),
        # stay 27th: 50 -> 50   (no movement)
        ("2026-08-22", "2026-08-27", "OTA", "R", 1, 50.0),
        ("2026-08-23", "2026-08-27", "OTA", "R", 1, 50.0),
    ])

    def test_cancellations_are_the_sum_of_negative_daily_movements(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31))
        assert m.cancellations == pytest.approx(-40.0)

    def test_pickup_is_the_sum_of_positive_daily_movements(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31))
        assert m.pickup == pytest.approx(90.0)

    def test_net_is_cancellations_plus_pickup(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31))
        assert m.net == pytest.approx(50.0)

    def test_unchanged_stay_dates_contribute_nothing(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 27), date(2026, 8, 27))
        assert (m.cancellations, m.pickup, m.net) == (0, 0, 0)

    def test_splits_by_segment(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31), segment="OTA")
        assert (m.cancellations, m.pickup) == (0, 0)

    def test_cxl_pct_is_cancellations_over_pickup_as_a_magnitude(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31))
        assert m.cxl_pct == pytest.approx(40.0 / 90.0)

    def test_cxl_pct_falls_back_to_net_when_there_was_no_pickup(self):
        only_cxl = af_metrics([
            ("2026-08-22", "2026-08-25", "DIRECT", "R", 2, 100.0),
            ("2026-08-23", "2026-08-25", "DIRECT", "R", 1, 60.0),
        ])
        m = metrics.movement(only_cxl, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31))
        assert m.cxl_pct == pytest.approx(1.0)

    def test_rooms_movement_is_tracked_alongside_revenue(self):
        m = metrics.movement(self.MOVE, date(2026, 8, 23), date(2026, 8, 1), date(2026, 8, 31), measure="room_sold")
        assert m.cancellations == -1
        assert m.pickup == 1


class TestProductionAsOf:
    def test_a_closed_period_snapshots_at_its_own_end(self):
        got = metrics.production_as_of(date(2026, 7, 1), date(2026, 7, 31), date(2026, 8, 23))
        assert got == date(2026, 7, 31)

    def test_the_current_period_uses_the_selected_as_of(self):
        got = metrics.production_as_of(date(2026, 8, 1), date(2026, 8, 31), date(2026, 8, 23))
        assert got == date(2026, 8, 23)

    def test_a_future_period_uses_the_selected_as_of(self):
        got = metrics.production_as_of(date(2026, 9, 1), date(2026, 9, 30), date(2026, 8, 23))
        assert got == date(2026, 8, 23)

    def test_a_period_ending_exactly_on_the_as_of_is_treated_as_closed(self):
        got = metrics.production_as_of(date(2026, 8, 17), date(2026, 8, 23), date(2026, 8, 23))
        assert got == date(2026, 8, 23)

    def test_is_partial_flags_a_period_straddling_the_as_of(self):
        assert metrics.is_partial_period(date(2026, 8, 1), date(2026, 8, 31), date(2026, 8, 23)) is True
        assert metrics.is_partial_period(date(2026, 7, 1), date(2026, 7, 31), date(2026, 8, 23)) is False

    def test_a_period_ending_on_the_as_of_is_still_partial(self):
        assert metrics.is_partial_period(date(2026, 8, 17), date(2026, 8, 23), date(2026, 8, 23)) is True

    def test_a_period_starting_on_the_as_of_is_partial(self):
        assert metrics.is_partial_period(date(2026, 8, 23), date(2026, 8, 29), date(2026, 8, 23)) is True

    def test_a_wholly_future_period_is_not_partial_it_is_entirely_otb(self):
        assert metrics.is_partial_period(date(2026, 9, 1), date(2026, 9, 30), date(2026, 8, 23)) is False


class TestAvailDaily:
    def test_returns_one_row_per_date_in_the_range(self):
        got = metrics.avail_daily(AVAIL, date(2026, 8, 25), date(2026, 8, 27))
        assert list(got.index) == [date(2026, 8, 25), date(2026, 8, 26), date(2026, 8, 27)]

    def test_carries_the_availability_counts_per_day(self):
        got = metrics.avail_daily(AVAIL, date(2026, 8, 25), date(2026, 8, 26))
        assert got.loc[date(2026, 8, 25), "total_stock"] == 100
        assert got.loc[date(2026, 8, 26), "dfs"] == 3

    def test_derives_rooms_available_as_stock_less_dfs(self):
        got = metrics.avail_daily(AVAIL, date(2026, 8, 25), date(2026, 8, 26))
        assert got.loc[date(2026, 8, 25), "rooms_available"] == 98
        assert got.loc[date(2026, 8, 26), "rooms_available"] == 97

    def test_derives_vacant_per_the_schema(self):
        got = metrics.avail_daily(AVAIL, date(2026, 8, 25), date(2026, 8, 25))
        assert got.loc[date(2026, 8, 25), "vacant"] == 91

    def test_days_with_no_availability_row_are_zero(self):
        got = metrics.avail_daily(AVAIL, date(2026, 8, 25), date(2026, 8, 27))
        assert got.loc[date(2026, 8, 27), "total_stock"] == 0

    def test_an_empty_frame_still_returns_the_full_index(self):
        got = metrics.avail_daily(AVAIL.iloc[0:0], date(2026, 8, 25), date(2026, 8, 26))
        assert len(got) == 2
        assert got["total_stock"].sum() == 0


class TestShiftIndexToLastYear:
    def test_maps_each_date_to_its_same_time_last_year_counterpart(self):
        s = pd.Series([1.0, 2.0], index=[date(2025, 8, 25), date(2025, 8, 26)])
        got = metrics.align_from_last_year(s, [date(2026, 8, 25), date(2026, 8, 26)])
        assert list(got) == [1.0, 2.0]
        assert list(got.index) == [date(2026, 8, 25), date(2026, 8, 26)]

    def test_missing_last_year_dates_become_zero(self):
        s = pd.Series([1.0], index=[date(2025, 8, 25)])
        got = metrics.align_from_last_year(s, [date(2026, 8, 25), date(2026, 8, 26)])
        assert got.loc[date(2026, 8, 26)] == 0


# ---- dashboard_forecast ----
# Forecaster engine: month-end projection from per-segment rooms and ARR inputs.

AS_OF = date(2026, 8, 10)      # day 10 of 31
SEGMENTS = ["DIRECT", "OTA", "MICE"]
CFG = sc.SiteConfig(site_id="X", country="UK", show_vat=True, _vat_accom=0.20, _vat_other=0.20)


def af_forecast(rows):
    return pd.DataFrame([
        {"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
         "rate_plan": "R", "room_sold": rooms, "revenue_net": rev}
        for a, s, seg, rooms, rev in rows
    ])


def avail_forecast(rows):
    cols = ["stay_date", "room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    out = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    out["stay_date"] = pd.to_datetime(out["stay_date"])
    return out


AF_FORECAST = af_forecast([
    # MTD: stay 5 Aug, on the books at the as-of
    ("2026-08-10", "2026-08-05", "DIRECT", 30, 3000.0),
    ("2026-08-10", "2026-08-05", "OTA", 10, 800.0),
    # future OTB: stay 20 Aug
    ("2026-08-10", "2026-08-20", "DIRECT", 20, 2200.0),
    # ST-LY at last year's as-of
    ("2025-08-10", "2025-08-05", "DIRECT", 25, 2250.0),
    ("2025-08-10", "2025-08-20", "DIRECT", 15, 1350.0),
    # last year's full month, captured at last year's month end
    ("2025-08-31", "2025-08-05", "DIRECT", 28, 2520.0),
    ("2025-08-31", "2025-08-20", "DIRECT", 22, 1980.0),
])

# 100 rooms on two days only, so the month's stock is 200 and easy to check.
AV = avail_forecast([
    ("2026-08-05", 30, 0, 0, 0, 0, 100, 40),
    ("2026-08-20", 20, 0, 0, 0, 0, 100, 25),
    ("2025-08-05", 28, 0, 0, 0, 0, 100, 35),
    ("2025-08-20", 22, 0, 0, 0, 0, 100, 30),
])

BUD_FORECAST = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01")] * 2,
    "eod_segment": ["DIRECT", "OTA"],
    "monthly_budget_accom": [6200.0, 3100.0],
    "monthly_budget_rns": [62.0, 31.0],
    "monthly_budget": [6200.0, 3100.0],
})

INPUTS = {"DIRECT": {"rooms": 70.0, "arr": 110.0}, "OTA": {"rooms": 20.0, "arr": 80.0}}

FORECAST, MTD, OTB, TOTAL = "Forecast", "MTD", "Future OTB", "Total MTD + Future OTB"
ROOMS, ARR, REV = "Rooms Sold", "ARR", "Room Revenue"


def block(**kw):
    return forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, **kw)


class TestSegmentBlock:
    B = block()

    def test_each_segment_has_rooms_arr_and_revenue_rows(self):
        for measure in (ROOMS, ARR, REV):
            assert ("DIRECT", measure) in self.B.index

    def test_it_ends_with_a_total_group(self):
        assert ("TOTAL", ROOMS) in self.B.index

    def test_the_four_column_groups_are_present(self):
        groups = list(dict.fromkeys(c[0] for c in self.B.columns))
        assert groups == [FORECAST, MTD, OTB, TOTAL]

    def test_forecast_rooms_come_from_the_input(self):
        assert self.B.loc[("DIRECT", ROOMS), (FORECAST, "Forecast")] == pytest.approx(70.0)

    def test_forecast_revenue_is_rooms_times_arr(self):
        assert self.B.loc[("DIRECT", REV), (FORECAST, "Forecast")] == pytest.approx(7700.0)

    def test_a_segment_with_no_input_forecasts_zero(self):
        assert self.B.loc[("MICE", ROOMS), (FORECAST, "Forecast")] == 0

    def test_forecast_mix_is_the_share_of_the_forecast_total(self):
        assert self.B.loc[("DIRECT", ROOMS), (FORECAST, "F/C Mix")] == pytest.approx(70 / 90)

    def test_mtd_reads_the_books_to_the_as_of_date(self):
        assert self.B.loc[("DIRECT", ROOMS), (MTD, "Current")] == 30

    def test_future_otb_covers_stay_dates_after_the_as_of(self):
        assert self.B.loc[("DIRECT", ROOMS), (OTB, "Current")] == 20

    def test_total_is_mtd_plus_future_otb(self):
        assert self.B.loc[("DIRECT", ROOMS), (TOTAL, "Current")] == 50

    def test_arr_rows_are_derived_from_revenue_over_rooms(self):
        assert self.B.loc[("DIRECT", ARR), (MTD, "Current")] == pytest.approx(100.0)

    def test_mtd_budget_is_the_elapsed_share_of_the_month(self):
        assert self.B.loc[("DIRECT", ROOMS), (MTD, "Budget")] == pytest.approx(62 * 10 / 31)

    def test_future_budget_is_the_remaining_share(self):
        assert self.B.loc[("DIRECT", ROOMS), (OTB, "Budget")] == pytest.approx(62 * 21 / 31)

    def test_the_two_budget_shares_add_to_the_full_month(self):
        b = self.B.loc[("DIRECT", ROOMS)]
        assert b[(TOTAL, "Budget")] == pytest.approx(62.0)

    def test_forecast_variance_to_budget_uses_the_whole_month(self):
        assert self.B.loc[("DIRECT", ROOMS), (FORECAST, "∆Budget")] == pytest.approx(70 - 62)

    def test_stly_reads_last_years_as_of(self):
        assert self.B.loc[("DIRECT", ROOMS), (MTD, "ST-LY")] == 25

    def test_ly_total_uses_last_years_month_end_snapshot(self):
        assert self.B.loc[("DIRECT", ROOMS), (FORECAST, "LY Total")] == 50

    def test_total_row_sums_rooms_and_revenue(self):
        assert self.B.loc[("TOTAL", ROOMS), (FORECAST, "Forecast")] == pytest.approx(90.0)
        assert self.B.loc[("TOTAL", REV), (FORECAST, "Forecast")] == pytest.approx(9300.0)

    def test_total_arr_is_recomputed_from_the_totals(self):
        assert self.B.loc[("TOTAL", ARR), (FORECAST, "Forecast")] == pytest.approx(9300.0 / 90)


def overview(**kw):
    return forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, CFG, **kw)


class TestOverview:
    O = overview()

    def test_current_rooms_sold_is_the_months_book_at_the_as_of(self):
        assert self.O.loc["Current Total Rooms Sold", "Value"] == 60

    def test_forecast_rooms_to_sell_is_the_forecast_less_current(self):
        assert self.O.loc["Forecasted Rooms to Sell", "Value"] == pytest.approx(30.0)

    def test_rooms_available_to_sell_removes_the_future_book(self):
        # stock 200 * (31-10)/31, less the 20 already on the books after the as-of
        assert self.O.loc["Total Rooms Available to Sell", "Value"] == pytest.approx(
            200 * 21 / 31 - 20)

    def test_current_occupancy_is_over_the_months_stock(self):
        assert self.O.loc["Current Occupancy", "Value"] == pytest.approx(60 / 200)

    def test_forecast_month_end_occupancy_uses_the_forecast_total(self):
        assert self.O.loc["Forecasted Month-End Occupancy", "Value"] == pytest.approx(90 / 200)

    def test_forecast_arr_is_forecast_revenue_over_forecast_rooms(self):
        assert self.O.loc["Forecasted ARR", "Value"] == pytest.approx(9300.0 / 90)

    def test_current_arr_is_from_the_book(self):
        assert self.O.loc["Current ARR", "Value"] == pytest.approx(6000.0 / 60)

    def test_budgeted_occupancy_uses_the_room_nights_budget(self):
        assert self.O.loc["Budgeted Occupancy", "Value"] == pytest.approx(93 / 200)

    def test_budgeted_arr_is_the_accommodation_budget_over_room_nights(self):
        assert self.O.loc["Budgeted ARR", "Value"] == pytest.approx(9300.0 / 93)

    def test_revpar_is_occupancy_times_arr(self):
        o = self.O
        expected = o.loc["Forecasted Month-End Occupancy", "Value"] * o.loc["Forecasted ARR", "Value"]
        assert o.loc["Forecasted RevPAR", "Value"] == pytest.approx(expected)

    def test_last_year_occupancy_uses_last_years_room_stock(self):
        # LY month-end book is 50 rooms over 200 of LY stock
        assert self.O.loc["Last Year Total Occupancy", "Value"] == pytest.approx(50 / 200)

    def test_forecast_revenue_matches_the_segment_total(self):
        assert self.O.loc["Forecasted Room Revenue", "Value"] == pytest.approx(9300.0)

    def test_raising_the_forecast_arr_does_not_clear_the_required_figure(self):
        rich = {"DIRECT": {"rooms": 70.0, "arr": 400.0}}
        got = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, rich, CFG)
        assert got.loc["ARR Required at Forecasted Occ", "Value"] != "-"

    def test_arr_required_is_the_revenue_gap_over_the_rooms_left_to_sell(self):
        o = self.O
        gap = abs(o.loc["Room Revenue Forecast to Budget Variance", "Value"])
        assert o.loc["ARR Required at Forecasted Occ", "Value"] == pytest.approx(
            gap / o.loc["Forecasted Rooms to Sell", "Value"])

    def test_arr_required_is_zero_once_the_forecast_beats_budget(self):
        rich = {"DIRECT": {"rooms": 200.0, "arr": 400.0}}
        got = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, rich, CFG)
        assert got.loc["Room Revenue Forecast to Budget Variance", "Value"] > 0
        assert got.loc["ARR Required at Forecasted Occ", "Value"] == 0

    def test_forecasted_rooms_to_sell_is_the_forecast_less_what_is_already_sold(self):
        o = self.O
        assert o.loc["Forecasted Rooms to Sell", "Value"] == pytest.approx(
            90.0 - o.loc["Current Total Rooms Sold", "Value"])

    def test_nothing_forecast_leaves_no_rooms_to_sell(self):
        got = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, {}, CFG)
        assert got.loc["Forecasted Rooms to Sell", "Value"] == 0

    def test_month_end_occupancy_divides_by_stock_less_dfs(self):
        o = self.O
        assert o.loc["Forecasted Month-End Occupancy", "Value"] == pytest.approx(90 / 200)

    def test_each_forecast_variance_is_the_forecast_less_its_comparator(self):
        o = self.O
        pairs = [("Rooms Sold Forecast to Current Variance",
                  "Forecasted Month-End Occupancy", "Current Occupancy"),
                 ("ARR Forecast to LY Variance", "Forecasted ARR", "Last Year Total ARR"),
                 ("RevPAR Forecast to Budget Variance", "Forecasted RevPAR",
                  "Budgeted RevPAR"),
                 ("Room Revenue Forecast to Current Variance", "Forecasted Room Revenue",
                  "Current Room Revenue")]
        for row, forecast_row, other in pairs:
            assert o.loc[row, "Value"] == pytest.approx(
                o.loc[forecast_row, "Value"] - o.loc[other, "Value"]), row

    def test_the_arr_requirement_variance_compares_the_two_rates(self):
        o = self.O
        assert o.loc["Forecast to ARR Req Variance", "Value"] == pytest.approx(
            o.loc["Forecasted ARR", "Value"]
            - o.loc["ARR Required at Forecasted Occ", "Value"])

    def test_no_inputs_gives_a_zero_forecast_without_raising(self):
        got = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, {}, CFG)
        assert got.loc["Forecasted Room Revenue", "Value"] == 0
        assert got.loc["Forecasted ARR", "Value"] == 0

    def test_every_row_is_labelled_and_unique(self):
        labels = list(self.O.index)
        assert len(labels) == len(set(labels))


class TestPace:
    def test_pace_has_one_row_per_day_of_the_month(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF)
        assert len(pace) == 31

    def test_this_year_stops_at_the_as_of_date(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF)
        assert pd.isna(pace.loc[11, "This Year"])
        assert not pd.isna(pace.loc[10, "This Year"])

    def test_last_year_runs_the_whole_month(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF)
        assert pace["Last Year"].notna().sum() == 31

    def test_budget_accrues_pro_rata_across_the_month(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF)
        assert pace.loc[31, "Budget"] == pytest.approx(9300.0)
        assert pace.loc[10, "Budget"] == pytest.approx(9300.0 * 10 / 31)


SEP = date(2026, 9, 1)      # wholly ahead of the as-of
JUL = date(2026, 7, 1)      # wholly behind it


class TestAnyMonthCanBeForecast:
    """The tab now has its own Month/Year picker, so the month is no longer the as-of month."""

    def test_the_default_is_still_the_as_of_month(self):
        chosen = forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS,
                                         month=date(2026, 8, 1))
        assert chosen.equals(block())

    def test_a_future_month_has_no_month_to_date(self):
        out = forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, month=SEP)
        assert out.loc[("TOTAL", ROOMS), (MTD, "Current")] == 0

    def test_a_future_month_puts_the_whole_budget_in_future_otb(self):
        out = forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, month=SEP)
        assert out.loc[("TOTAL", ROOMS), (OTB, "Budget")] == pytest.approx(
            out.loc[("TOTAL", ROOMS), (TOTAL, "Budget")])

    def test_a_past_month_has_no_future_book(self):
        out = forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, month=JUL)
        assert out.loc[("TOTAL", ROOMS), (OTB, "Current")] == 0

    def test_a_past_month_puts_the_whole_budget_in_month_to_date(self):
        out = forecast.build_segments(AF_FORECAST, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, month=JUL)
        assert out.loc[("TOTAL", ROOMS), (MTD, "Budget")] == pytest.approx(
            out.loc[("TOTAL", ROOMS), (TOTAL, "Budget")])

    def test_the_overview_follows_the_same_month(self):
        out = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, CFG,
                                      month=date(2026, 8, 1))
        assert out.equals(overview())

    def test_a_month_with_no_stock_reads_zero_occupancy(self):
        out = forecast.build_overview(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, INPUTS, CFG, month=SEP)
        assert out.loc["Current Occupancy", "Value"] == 0


class TestPeriodOverview:
    """The right-hand table covers several months at once, from the first of this month."""

    ENTRIES = {date(2026, 8, 1): INPUTS}

    def test_three_months_starts_at_the_first_of_this_month(self):
        lo, hi = forecast.period_bounds(AS_OF, 3)
        assert lo == date(2026, 8, 1)
        assert hi == date(2026, 10, 31)

    def test_six_months_reaches_the_end_of_the_sixth(self):
        assert forecast.period_bounds(AS_OF, 6)[1] == date(2027, 1, 31)

    def test_a_year_covers_twelve_months(self):
        assert forecast.period_bounds(AS_OF, 12)[1] == date(2027, 7, 31)

    def test_it_returns_the_same_rows_as_the_month_table(self):
        out = forecast.build_overview_period(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, self.ENTRIES, 3)
        assert list(out.index) == forecast.OVERVIEW_ORDER

    def test_current_revenue_sums_every_month_in_the_range(self):
        out = forecast.build_overview_period(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, self.ENTRIES, 3)
        # only August has bookings in the fixture: 3000 + 800 + 2200
        assert out.loc["Current Room Revenue", "Value"] == pytest.approx(6000.0)

    def test_a_forecast_month_contributes_its_entry_not_its_actual(self):
        """An entry is the whole month, so adding the actual would count it twice."""
        out = forecast.build_overview_period(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, self.ENTRIES, 3)
        assert out.loc["Forecasted Room Revenue", "Value"] == pytest.approx(70 * 110 + 20 * 80)

    def test_budget_sums_the_months_in_range(self):
        out = forecast.build_overview_period(AF_FORECAST, AV, BUD_FORECAST, AS_OF, SEGMENTS, self.ENTRIES, 3)
        assert out.loc["Budgeted Room Revenue", "Value"] == pytest.approx(9300.0)


class TestPaceByMeasure:
    """Three charts now, one per measure, on the chosen month."""

    def test_revenue_is_still_the_default(self):
        assert forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF).equals(
            forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, measure="revenue"))

    def test_rooms_uses_the_rooms_on_the_books(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, measure="rooms")
        assert pace.loc[10, "This Year"] == pytest.approx(60.0)

    def test_rooms_budget_accrues_across_the_month(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, measure="rooms")
        assert pace.loc[31, "Budget"] == pytest.approx(93.0)

    def test_arr_is_revenue_over_rooms_at_each_snapshot(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, measure="arr")
        assert pace.loc[10, "This Year"] == pytest.approx(6000.0 / 60.0)

    def test_the_arr_budget_is_a_flat_rate_not_an_accrual(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, measure="arr")
        assert pace.loc[1, "Budget"] == pytest.approx(pace.loc[31, "Budget"])
        assert pace.loc[1, "Budget"] == pytest.approx(9300.0 / 93.0)

    def test_it_can_be_asked_for_another_month(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF, month=SEP)
        assert len(pace) == 30

    def test_days_after_the_as_of_are_blank_not_zero(self):
        pace = forecast.build_pace(AF_FORECAST, BUD_FORECAST, AS_OF)
        assert pd.isna(pace.loc[11, "This Year"])


class TestWholeHotelForecast:
    """`all ms` is the whole hotel: rooms add up and the rate is weighted by them."""

    ENTRIES = {"DIRECT": {"rooms": 70.0, "arr": 110.0},
               "OTA": {"rooms": 30.0, "arr": 60.0}}

    def test_rooms_add_up(self):
        rooms, _, _ = forecast.all_segments(self.ENTRIES)
        assert rooms == pytest.approx(100.0)

    def test_revenue_is_each_segment_priced_at_its_own_rate(self):
        _, revenue, _ = forecast.all_segments(self.ENTRIES)
        assert revenue == pytest.approx(70 * 110 + 30 * 60)

    def test_the_rate_is_weighted_not_averaged(self):
        _, _, arr = forecast.all_segments(self.ENTRIES)
        assert arr == pytest.approx((70 * 110 + 30 * 60) / 100)
        assert arr != pytest.approx((110 + 60) / 2)

    def test_rate_times_rooms_returns_the_revenue(self):
        rooms, revenue, arr = forecast.all_segments(self.ENTRIES)
        assert arr * rooms == pytest.approx(revenue)

    def test_nothing_entered_is_all_zeros(self):
        assert forecast.all_segments({}) == (0.0, 0.0, 0.0)

    def test_a_segment_with_rooms_but_no_rate_adds_no_revenue(self):
        rooms, revenue, _ = forecast.all_segments({"X": {"rooms": 5.0, "arr": 0.0}})
        assert rooms == 5.0 and revenue == 0.0


class TestFiscalYearReadsEveryMonth:
    """A year spans closed months, which live only at their own month end."""

    AS_OF = date(2026, 9, 16)
    FISCAL = date(2026, 4, 1)
    DATA = af_forecast([
        ("2026-04-30", "2026-04-10", "DIRECT", 10, 1000.0),   # closed
        ("2026-05-31", "2026-05-10", "DIRECT", 12, 1200.0),   # closed
        ("2026-09-16", "2026-09-10", "DIRECT", 5, 500.0),     # live
    ])
    STOCK = avail_forecast([(f"2026-{m:02d}-01", 0, 0, 0, 0, 0, 30, 0) for m in range(4, 13)])
    NO_BUDGET = pd.DataFrame({
        "month": [pd.Timestamp("2026-04-01")], "eod_segment": ["DIRECT"],
        "monthly_budget_accom": [0.0], "monthly_budget_rns": [0.0],
        "monthly_budget": [0.0]})

    def period(self, entries=None):
        return forecast.build_overview_period(
            self.DATA, self.STOCK, self.NO_BUDGET, self.AS_OF, ["DIRECT"],
            entries or {}, 12, start_month=self.FISCAL)

    def test_current_revenue_counts_the_closed_months(self):
        assert self.period().loc["Current Room Revenue", "Value"] == pytest.approx(2700.0)

    def test_current_rooms_counts_them_too(self):
        assert self.period().loc["Current Total Rooms Sold", "Value"] == 27

    def test_reading_the_year_at_one_snapshot_would_lose_them(self):
        """The live month alone is 500; anything near that means the rest was dropped."""
        assert self.period().loc["Current Room Revenue", "Value"] > 500.0

    def test_a_month_by_month_read_matches_the_span_read(self):
        rooms, revenue = forecast.book_over(self.DATA, self.AS_OF, self.FISCAL,
                                            date(2027, 3, 31), ["DIRECT"])
        assert (rooms, revenue) == (27, 2700.0)

    def test_with_no_forecast_the_forecast_is_the_actual(self):
        assert self.period().loc["Forecasted Room Revenue", "Value"] == pytest.approx(2700.0)

    def test_past_months_actual_plus_this_months_forecast(self):
        """April 1,000 and May 1,200 as they closed, then September's whole-month entry."""
        entries = {date(2026, 9, 1): {"DIRECT": {"rooms": 30.0, "arr": 100.0}}}
        assert self.period(entries).loc["Forecasted Room Revenue", "Value"] ==             pytest.approx(1000.0 + 1200.0 + 3000.0)

    def test_the_forecast_month_drops_its_own_part_month_actual(self):
        """September had 500 on the books; the entry replaces it, it does not add."""
        entries = {date(2026, 9, 1): {"DIRECT": {"rooms": 30.0, "arr": 100.0}}}
        got = self.period(entries).loc["Forecasted Room Revenue", "Value"]
        assert got != pytest.approx(1000.0 + 1200.0 + 500.0 + 3000.0)

    def test_a_later_month_forecast_also_replaces_its_book(self):
        entries = {date(2026, 10, 1): {"DIRECT": {"rooms": 4.0, "arr": 100.0}}}
        assert self.period(entries).loc["Forecasted Room Revenue", "Value"] ==             pytest.approx(2700.0 + 400.0)

    def test_the_months_helper_covers_the_whole_year(self):
        got = forecast.months_in(self.FISCAL, date(2027, 3, 31))
        assert len(got) == 12
        assert got[0] == self.FISCAL and got[-1] == date(2027, 3, 1)


class TestRoomsAvailableToSellOverAYear:
    """Across months, prorating by day of month is meaningless."""

    AS_OF = date(2026, 9, 16)
    FISCAL = date(2026, 4, 1)
    # one stocked day per fiscal month, 10 rooms each
    STOCK = avail_forecast([(d, 0, 0, 0, 0, 0, 10, 0) for d in
                   [f"2026-{m:02d}-01" for m in range(4, 13)]
                   + [f"2027-{m:02d}-01" for m in range(1, 4)]])
    BOOKED = af_forecast([("2026-09-16", "2026-10-01", "DIRECT", 4, 400.0)])
    NO_BUDGET = pd.DataFrame({
        "month": [pd.Timestamp("2026-04-01")], "eod_segment": ["DIRECT"],
        "monthly_budget_accom": [0.0], "monthly_budget_rns": [0.0],
        "monthly_budget": [0.0]})

    def period(self, data):
        return forecast.build_overview_period(
            data, self.STOCK, self.NO_BUDGET, self.AS_OF, ["DIRECT"], {}, 12,
            start_month=self.FISCAL)

    def test_it_counts_this_month_to_the_end_of_the_period(self):
        # September to March is seven stocked days at 10 rooms, less the 4 booked
        assert self.period(self.BOOKED).loc["Total Rooms Available to Sell", "Value"]             == pytest.approx(66.0)

    def test_months_already_closed_are_left_out(self):
        assert self.period(af_forecast([])).loc["Total Rooms Available to Sell", "Value"]             == pytest.approx(70.0)

    def test_the_whole_book_over_the_span_comes_off(self):
        more = af_forecast([("2026-09-16", "2026-10-01", "DIRECT", 4, 400.0),
                   ("2026-09-16", "2027-01-01", "DIRECT", 3, 300.0)])
        assert self.period(more).loc["Total Rooms Available to Sell", "Value"]             == pytest.approx(63.0)

    def test_elapsed_days_is_a_day_of_month_and_so_is_not_used_here(self):
        """It returns 16 for a 365-day span, which is why the span branch exists."""
        assert forecast.elapsed_days(self.AS_OF, self.FISCAL, date(2027, 3, 31)) == 16
