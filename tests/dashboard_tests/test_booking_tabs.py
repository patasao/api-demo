"""The cancellations, market segments, variance and production tabs."""

import pathlib
from datetime import date

import pandas as pd
import pytest

from dashboard.tabs import cancellations as cx
from dashboard.tabs import market_segments as ms
from dashboard.ui import tables
from dashboard.tabs import variance
from dashboard.tabs import production


# ---- dashboard_tab_cancellations ----
# Cancellations tab: the day-over-day movement split into cancellations and pickup.

MONTH_CX = date(2026, 8, 1)
AS_OF_CX = date(2026, 8, 4)
SEGMENTS_CX = ["DIRECT", "OTA", "MICE"]

CXL, PICK, NET, PCT = "Cancellations", "Pickup", "Net Pickup", "CXL (%) of Pickup"


def af_cx(rows):
    return pd.DataFrame(
        [{"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
          "rate_plan": "R", "room_sold": rooms, "revenue_net": rev}
         for a, s, seg, rooms, rev in rows]
    )


# DIRECT stay 20 Aug: 100 on the 1st, 100 on the 2nd, 60 on the 3rd (a 40 cancellation),
# 60 on the 4th. OTA stay 21 Aug: appears on the 3rd (a 90 pickup) and holds.
AF_CX = af_cx([
    ("2026-07-31", "2026-08-20", "DIRECT", 2, 100.0),
    ("2026-08-01", "2026-08-20", "DIRECT", 2, 100.0),
    ("2026-08-02", "2026-08-20", "DIRECT", 2, 100.0),
    ("2026-08-03", "2026-08-20", "DIRECT", 1, 60.0),
    ("2026-08-04", "2026-08-20", "DIRECT", 1, 60.0),
    ("2026-08-03", "2026-08-21", "OTA", 1, 90.0),
    ("2026-08-04", "2026-08-21", "OTA", 1, 90.0),
])


class TestDailyGrid:
    GRID = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX)

    def test_columns_span_the_as_of_month_plus_a_total(self):
        assert self.GRID.columns[0] == date(2026, 8, 1)
        assert self.GRID.columns[-1] == "Total MTD"
        assert self.GRID.columns[-2] == date(2026, 8, 31)

    def test_rows_are_each_segment_by_four_measures_plus_a_total_group(self):
        assert ("DIRECT", CXL) in self.GRID.index
        assert ("DIRECT", PCT) in self.GRID.index
        assert ("TOTAL", NET) in self.GRID.index

    def test_a_drop_between_consecutive_as_of_dates_is_a_cancellation(self):
        assert self.GRID.loc[("DIRECT", CXL), date(2026, 8, 3)] == pytest.approx(-40.0)

    def test_a_new_booking_is_a_pickup(self):
        assert self.GRID.loc[("OTA", PICK), date(2026, 8, 3)] == pytest.approx(90.0)

    def test_net_pickup_is_cancellations_plus_pickup(self):
        assert self.GRID.loc[("TOTAL", NET), date(2026, 8, 3)] == pytest.approx(50.0)

    def test_an_unchanged_day_shows_no_movement(self):
        assert self.GRID.loc[("DIRECT", CXL), date(2026, 8, 2)] == 0
        assert self.GRID.loc[("DIRECT", PICK), date(2026, 8, 2)] == 0

    def test_the_first_column_compares_against_the_day_before_the_month(self):
        assert self.GRID.loc[("DIRECT", NET), date(2026, 8, 1)] == 0

    def test_columns_after_the_as_of_date_are_zero(self):
        assert self.GRID.loc[("DIRECT", CXL), date(2026, 8, 10)] == 0
        assert self.GRID.loc[("TOTAL", NET), date(2026, 8, 20)] == 0

    def test_cxl_percent_is_cancellations_over_pickup(self):
        assert self.GRID.loc[("TOTAL", PCT), date(2026, 8, 3)] == pytest.approx(40.0 / 90.0)

    def test_cxl_percent_falls_back_to_net_when_nothing_was_picked_up(self):
        assert self.GRID.loc[("DIRECT", PCT), date(2026, 8, 3)] == pytest.approx(1.0)

    def test_total_mtd_sums_the_as_of_columns(self):
        assert self.GRID.loc[("DIRECT", CXL), "Total MTD"] == pytest.approx(-40.0)
        assert self.GRID.loc[("OTA", PICK), "Total MTD"] == pytest.approx(90.0)

    def test_total_mtd_percentage_is_recomputed_not_summed(self):
        assert self.GRID.loc[("TOTAL", PCT), "Total MTD"] == pytest.approx(40.0 / 90.0)

    def test_a_segment_with_no_movement_is_zero_throughout(self):
        assert self.GRID.loc[("MICE", CXL), "Total MTD"] == 0

    def test_total_row_sums_the_segments(self):
        assert self.GRID.loc[("TOTAL", CXL), "Total MTD"] == pytest.approx(-40.0)
        assert self.GRID.loc[("TOTAL", PICK), "Total MTD"] == pytest.approx(90.0)

    def test_rooms_measure_tracks_room_nights(self):
        grid = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="rooms")
        assert grid.loc[("DIRECT", CXL), date(2026, 8, 3)] == -1
        assert grid.loc[("OTA", PICK), date(2026, 8, 3)] == 1

    def test_an_empty_frame_still_produces_the_grid(self):
        grid = cx.build_daily_grid(AF_CX.iloc[0:0], AS_OF_CX, MONTH_CX, SEGMENTS_CX)
        assert grid.loc[("TOTAL", NET), "Total MTD"] == 0


class TestDistribution:
    DIST = cx.build_distribution(AF_CX, date(2026, 8, 3), MONTH_CX, SEGMENTS_CX)

    def test_columns_are_the_stay_dates_of_the_selected_month(self):
        assert self.DIST.columns[0] == date(2026, 8, 1)
        assert self.DIST.columns[-1] == date(2026, 8, 31)
        assert len(self.DIST.columns) == 31

    def test_places_the_cancellation_on_the_affected_stay_date(self):
        assert self.DIST.loc[("DIRECT", CXL), date(2026, 8, 20)] == pytest.approx(-40.0)

    def test_places_the_pickup_on_its_stay_date(self):
        assert self.DIST.loc[("OTA", PICK), date(2026, 8, 21)] == pytest.approx(90.0)

    def test_stay_dates_with_no_movement_are_zero(self):
        assert self.DIST.loc[("DIRECT", CXL), date(2026, 8, 15)] == 0

    def test_total_row_aggregates_the_segments(self):
        assert self.DIST.loc[("TOTAL", NET), date(2026, 8, 20)] == pytest.approx(-40.0)

    def test_a_different_as_of_shows_different_movement(self):
        quiet = cx.build_distribution(AF_CX, date(2026, 8, 2), MONTH_CX, SEGMENTS_CX)
        assert quiet.loc[("DIRECT", CXL), date(2026, 8, 20)] == 0


class TestTotalExcludesUnconfiguredSegments:
    """The workbook's TOTAL is SUMIF over the listed segment rows, so COMP drops out."""

    WITH_COMP = af_cx([
        ("2026-08-02", "2026-08-20", "DIRECT", 2, 100.0),
        ("2026-08-03", "2026-08-20", "DIRECT", 1, 60.0),
        ("2026-08-02", "2026-08-20", "COMP", 5, 500.0),
        ("2026-08-03", "2026-08-20", "COMP", 1, 100.0),
    ])

    def test_total_ignores_segments_outside_the_configured_list(self):
        grid = cx.build_daily_grid(self.WITH_COMP, AS_OF_CX, MONTH_CX, SEGMENTS_CX)
        assert grid.loc[("TOTAL", CXL), date(2026, 8, 3)] == pytest.approx(-40.0)

    def test_total_equals_the_sum_of_the_configured_segment_rows(self):
        grid = cx.build_daily_grid(self.WITH_COMP, AS_OF_CX, MONTH_CX, SEGMENTS_CX)
        rows = sum(grid.loc[(s, CXL), date(2026, 8, 3)] for s in SEGMENTS_CX)
        assert grid.loc[("TOTAL", CXL), date(2026, 8, 3)] == pytest.approx(rows)

    def test_the_distribution_total_also_excludes_them(self):
        dist = cx.build_distribution(self.WITH_COMP, date(2026, 8, 3), MONTH_CX, SEGMENTS_CX)
        assert dist.loc[("TOTAL", CXL), date(2026, 8, 20)] == pytest.approx(-40.0)


class TestRowPresentation:
    """1-3: a line per segment, the share as whole percents, movement signed."""

    GRID = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")

    def test_the_share_row_is_a_percentage(self):
        assert cx.row_formats(self.GRID)[("DIRECT", PCT)] == "pct0"

    def test_the_total_share_row_is_a_percentage_too(self):
        assert cx.row_formats(self.GRID)[("TOTAL", PCT)] == "pct0"

    def test_the_money_rows_keep_the_block_format(self):
        fmt = cx.row_formats(self.GRID)
        assert ("DIRECT", CXL) not in fmt and ("DIRECT", NET) not in fmt

    def test_all_three_movement_rows_are_signed(self):
        signed = cx.signed_rows(self.GRID)
        for measure in (CXL, PICK, NET):
            assert ("DIRECT", measure) in signed

    def test_the_total_rows_are_signed_too(self):
        assert ("TOTAL", NET) in cx.signed_rows(self.GRID)

    def test_the_share_row_is_never_signed(self):
        assert ("DIRECT", PCT) not in cx.signed_rows(self.GRID)

    def test_each_segment_starts_a_bordered_group(self):
        from dashboard.ui import tables
        body = tables.html_table(self.GRID, group_lines=True).split("<tbody>")[1]
        assert body.count("gtop") == len(SEGMENTS_CX) + 1   # segments plus TOTAL

    def test_the_distribution_table_gets_the_same_treatment(self):
        dist = cx.build_distribution(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")
        assert cx.row_formats(dist)[("OTA", PCT)] == "pct0"
        assert ("OTA", CXL) in cx.signed_rows(dist)

    def test_the_tab_asks_for_all_three_on_both_tables(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")
        assert src.count("group_lines=True") == 2
        assert src.count("row_formats=row_formats(") == 2
        assert src.count("signed_rows=signed_rows(") == 2


class TestGlanceCharts:
    """Four small bar charts summarising the month to date, before the daily tables."""

    GRID = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")

    def test_there_is_one_chart_per_movement(self):
        assert [m for m, _ in cx.GLANCE] == [CXL, PICK, NET, PCT]

    def test_they_are_titled_for_the_reader(self):
        assert [t for _, t in cx.GLANCE] == ["Cancellations", "Pickup",
                                             "Net Pickup", "CXL (%) of Pickup"]

    def test_a_chart_has_one_bar_per_segment(self):
        assert list(cx.glance_frame(self.GRID, CXL, SEGMENTS_CX).index) == SEGMENTS_CX

    def test_the_value_is_the_month_to_date_total(self):
        got = cx.glance_frame(self.GRID, NET, SEGMENTS_CX)
        assert got["DIRECT"] == self.GRID.loc[("DIRECT", NET), cx.TOTAL_MTD]

    def test_a_segment_with_no_movement_is_still_a_bar(self):
        assert "MICE" in cx.glance_frame(self.GRID, PICK, SEGMENTS_CX).index

    def test_they_are_laid_out_two_by_two(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")
        assert "for row in range(2)" in src
        assert "st.columns(2)" in src

    def test_they_come_before_the_daily_table(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")
        body = src.split("def render")[1]
        assert body.index("At a glance") < body.index("Daily Cancellations & Pickup")


class TestBothTablesArePinned:
    """Wide tables scroll sideways with the segment and measure columns held still."""

    def test_both_tables_freeze_their_first_two_columns(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")
        assert src.count("freeze_cols=2") == 2

    def test_the_renderer_pins_that_many_index_columns(self):
        from dashboard.ui import tables
        grid = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")
        html = tables.html_table(grid, freeze_cols=2)
        assert 'class="fz fz0"' in html and 'class="fz fz1"' in html

    def test_the_wrapper_scrolls_sideways_only_when_pinned(self):
        from dashboard.ui import tables
        grid = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")
        assert 'dor-wrap slide' in tables.html_table(grid, freeze_cols=2)
        assert 'dor-wrap slide' not in tables.html_table(grid)

    def test_nothing_is_pinned_by_default(self):
        from dashboard.ui import tables
        grid = cx.build_daily_grid(AF_CX, AS_OF_CX, MONTH_CX, SEGMENTS_CX, measure="revenue")
        assert 'class="fz' not in tables.html_table(grid)


# ---- dashboard_tab_market_segments ----
# Market Segments tab: day-of-week blocks for revenue, rooms sold and ARR.

AS_OF_MS = date(2026, 8, 23)
MONTH_MS = date(2026, 8, 1)
SEGMENTS_MS = ["DIRECT", "OTA", "MICE"]


def af_ms(rows):
    return pd.DataFrame(
        [{"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
          "rate_plan": "R", "room_sold": rooms, "revenue_net": rev}
         for a, s, seg, rooms, rev in rows]
    )


# 2026-08-03 and 2026-08-10 are Mondays; 2026-08-04 is a Tuesday.
# 2025-08-04 and 2025-08-11 are Mondays in the same month last year.
AF_MS = af_ms([
    ("2026-08-23", "2026-08-03", "DIRECT", 4, 400.0),
    ("2026-08-23", "2026-08-10", "DIRECT", 6, 600.0),
    ("2026-08-23", "2026-08-03", "OTA", 2, 160.0),
    ("2026-08-23", "2026-08-04", "DIRECT", 5, 500.0),
    ("2025-08-23", "2025-08-04", "DIRECT", 3, 240.0),
    ("2025-08-23", "2025-08-05", "OTA", 1, 70.0),
])

MON, TUE, TOTAL = "Monday", "Tuesday", "Segment Total"
TY, LY = "This Year", "ST-LY"


class TestRevenueBlock:
    BLOCK = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")

    def test_columns_are_seven_weekday_pairs_plus_a_segment_total(self):
        top = list(dict.fromkeys(c[0] for c in self.BLOCK.columns))
        assert top == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                       "Saturday", "Sunday", "Segment Total"]
        assert len(self.BLOCK.columns) == 17

    def test_each_segment_has_a_value_row_and_a_mix_row(self):
        assert (("DIRECT", "Value") in self.BLOCK.index)
        assert (("DIRECT", "Mix (%)") in self.BLOCK.index)

    def test_ends_with_a_weekday_total_group(self):
        assert self.BLOCK.index[-2] == ("Weekday Total", "Value")
        assert self.BLOCK.index[-1] == ("Weekday Total", "Mix (%)")

    def test_this_year_sums_every_matching_weekday_in_the_month(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (MON, TY)] == pytest.approx(1000.0)

    def test_a_different_weekday_is_kept_separate(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (TUE, TY)] == pytest.approx(500.0)

    def test_stly_matches_on_last_years_own_weekday(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (MON, LY)] == pytest.approx(240.0)

    def test_a_segment_with_no_activity_is_zero(self):
        assert self.BLOCK.loc[("MICE", "Value"), (MON, TY)] == 0

    def test_segment_total_sums_the_seven_weekdays(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (TOTAL, TY)] == pytest.approx(1500.0)

    def test_weekday_total_sums_the_segments(self):
        assert self.BLOCK.loc[("Weekday Total", "Value"), (MON, TY)] == pytest.approx(1160.0)

    def test_mix_is_the_segments_share_of_the_weekday_total(self):
        assert self.BLOCK.loc[("DIRECT", "Mix (%)"), (MON, TY)] == pytest.approx(1000.0 / 1160.0)

    def test_mix_uses_the_stly_total_for_the_stly_column(self):
        assert self.BLOCK.loc[("DIRECT", "Mix (%)"), (MON, LY)] == pytest.approx(1.0)

    def test_weekday_total_mix_is_that_weekdays_share_of_the_month(self):
        row = self.BLOCK.loc[("Weekday Total", "Mix (%)")]
        assert row[(MON, TY)] == pytest.approx(1160.0 / 1660.0)

    def test_a_weekday_with_no_revenue_has_a_zero_mix_not_an_error(self):
        assert self.BLOCK.loc[("DIRECT", "Mix (%)"), ("Friday", TY)] == 0


class TestRoomsBlock:
    BLOCK = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="rooms")

    def test_counts_room_nights(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (MON, TY)] == 10

    def test_segment_total_sums_the_week(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (TOTAL, TY)] == 15


class TestArrBlock:
    BLOCK = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="arr")

    def test_arr_is_revenue_over_rooms_for_that_weekday(self):
        assert self.BLOCK.loc[("DIRECT", "Value"), (MON, TY)] == pytest.approx(100.0)

    def test_second_row_is_a_yoy_variance_not_a_mix(self):
        assert ("DIRECT", "YoY Variance") in self.BLOCK.index

    def test_yoy_variance_is_this_year_less_last_year(self):
        assert self.BLOCK.loc[("DIRECT", "YoY Variance"), (MON, TY)] == pytest.approx(20.0)

    def test_the_variance_row_is_blank_in_the_stly_column(self):
        assert pd.isna(self.BLOCK.loc[("DIRECT", "YoY Variance"), (MON, LY)])

    def test_a_segment_with_no_rooms_is_zero(self):
        assert self.BLOCK.loc[("MICE", "Value"), (MON, TY)] == 0

    def test_weekday_total_arr_comes_from_the_totals(self):
        assert self.BLOCK.loc[("Weekday Total", "Value"), (MON, TY)] == pytest.approx(1160.0 / 12)


class TestEmptyInput_ms:
    def test_an_empty_frame_still_produces_the_full_grid(self):
        block = ms.build_block(AF_MS.iloc[0:0], AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
        assert len(block.columns) == 17
        assert block.loc[("DIRECT", "Value"), (MON, TY)] == 0


class TestSecondRowPresentation:
    """1-3: a line per segment, mix as whole percents, YoY signed and coloured."""

    REV = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
    ARR = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="arr")

    def test_mix_rows_are_formatted_as_percentages(self):
        fmt = ms.row_formats(self.REV, "revenue")
        assert fmt[("DIRECT", "Mix (%)")] == "pct0"

    def test_the_weekday_total_mix_row_is_a_percentage_too(self):
        assert ms.row_formats(self.REV, "revenue")[("Weekday Total", "Mix (%)")] == "pct0"

    def test_value_rows_keep_the_block_format(self):
        assert ("DIRECT", "Value") not in ms.row_formats(self.REV, "revenue")

    def test_a_whole_percent_is_what_the_reader_sees(self):
        from dashboard.ui import tables
        assert tables.FORMATS["pct0"].format(0.18) == "18%"

    def test_yoy_rows_are_signed_and_coloured(self):
        assert ("DIRECT", "YoY Variance") in ms.signed_rows(self.ARR, "arr")

    def test_the_yoy_weekday_total_is_signed_too(self):
        assert ("Weekday Total", "YoY Variance") in ms.signed_rows(self.ARR, "arr")

    def test_mix_rows_are_never_signed(self):
        assert ms.signed_rows(self.REV, "revenue") == set()

    def test_each_segment_starts_a_bordered_group(self):
        from dashboard.ui import tables
        body = tables.html_table(self.REV, group_lines=True).split("<tbody>")[1]
        assert body.count("gtop") == len(SEGMENTS_MS) + 1   # segments plus Weekday Total

    def test_the_group_line_is_the_dark_brand_colour(self):
        from dashboard.ui import tables
        rule = tables.HTML_CSS.split("tr.gtop")[-1].split("}")[0]
        assert "#1E2F45" in rule

    def test_group_lines_are_off_by_default(self):
        from dashboard.ui import tables
        assert "gtop" not in tables.html_table(self.REV).split("<tbody>")[1]

    def test_the_tab_asks_for_all_three(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")
        assert 'section_rows=shown.attrs["headers"]' in src
        assert "row_formats=stacked_formats" in src
        assert "signed_rows(block, measure)" in src


class TestHeatmapOverview:
    """Three small grids that show where the week is hot, before the detail tables."""

    REV = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
    H = ms.heatmap_frame(REV, "revenue")

    def test_there_is_one_heatmap_per_measure(self):
        assert ms.HEATMAPS == (("revenue", "Room Revenue"), ("rooms", "Room Sold"),
                               ("arr", "ARR"))

    def test_the_rows_are_the_market_segments(self):
        assert list(self.H.index) == SEGMENTS_MS

    def test_the_weekday_total_row_is_left_out(self):
        assert "Weekday Total" not in self.H.index

    def test_the_columns_are_the_seven_days_short(self):
        assert list(self.H.columns) == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    def test_the_values_are_this_year_not_last(self):
        assert self.H.loc["DIRECT", "Mon"] == self.REV.loc[("DIRECT", "Value"), (MON, TY)]

    def test_a_quiet_segment_reads_zero(self):
        assert self.H.loc["MICE", "Mon"] == 0

    def test_they_sit_in_one_row_of_three(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")
        assert "st.columns(len(HEATMAPS))" in src

    def test_they_come_before_the_detail_tables(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")
        body = src.split("def render")[1]
        assert body.index("At a glance") < body.index("OTB Room Revenue")


class TestHeatmapScalesEachSegmentSeparately:
    """Shared shading hid every small segment; each row is now scaled to its own week."""

    FRAME = pd.DataFrame([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]],
                         index=["BIG", "SMALL"], columns=["Mon", "Tue", "Wed"])
    SCALED = ms.scale_rows(FRAME)

    def test_each_row_runs_from_zero_to_one(self):
        assert list(self.SCALED["Mon"]) == [0.0, 0.0]
        assert list(self.SCALED["Wed"]) == [1.0, 1.0]

    def test_a_small_segment_is_no_longer_washed_out(self):
        assert self.SCALED.loc["SMALL", "Wed"] == 1.0

    def test_the_middle_day_sits_in_between(self):
        assert self.SCALED.loc["BIG", "Tue"] == pytest.approx(0.5)

    def test_a_flat_row_does_not_divide_by_zero(self):
        flat = pd.DataFrame([[5.0, 5.0]], index=["X"], columns=["Mon", "Tue"])
        assert list(ms.scale_rows(flat).loc["X"]) == [0.0, 0.0]

    def test_an_all_zero_row_is_safe(self):
        zero = pd.DataFrame([[0.0, 0.0]], index=["X"], columns=["Mon", "Tue"])
        assert list(ms.scale_rows(zero).loc["X"]) == [0.0, 0.0]

    def test_the_real_value_is_kept_for_the_hover(self):
        import pathlib
        src = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")
        assert "customdata=frame.values" in src
        assert "%{customdata" in src


class TestStackedIndex:
    """The segment and its categories share one label column."""

    BLOCK = ms.build_block(AF_MS, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
    SHOWN = ms.stack_index(BLOCK)

    def test_the_segment_names_its_own_row(self):
        assert "DIRECT" in self.SHOWN.index

    def test_its_categories_follow_indented(self):
        rows = list(self.SHOWN.index)
        i = rows.index("DIRECT")
        assert rows[i + 1:i + 3] == ["- Value", "- Mix (%)"]

    def test_the_header_row_carries_no_figures(self):
        assert self.SHOWN.loc["DIRECT"].isna().all()

    def test_the_values_survive_the_fold(self):
        assert self.SHOWN.loc["- Value"].iloc[0][(MON, TY)] ==             self.BLOCK.loc[("DIRECT", "Value"), (MON, TY)]

    def test_every_segment_gets_a_header(self):
        assert self.SHOWN.attrs["headers"] == SEGMENTS_MS + ["Weekday Total"]

    def test_the_columns_are_unchanged(self):
        assert list(self.SHOWN.columns) == list(self.BLOCK.columns)


class TestWeekdayTotalLyShare:
    def test_the_total_owns_all_of_last_years_month(self):
        # a row captured at last year month end, so LY Total is not empty
        data = af_ms(AF_MS.itertuples(index=False, name=None)) if False else af_ms([
            ("2026-08-23", "2026-08-03", "DIRECT", 4, 400.0),
            ("2025-08-31", "2025-08-04", "DIRECT", 3, 300.0),
        ])
        block = ms.build_block(data, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
        assert block.loc[("Weekday Total", "Mix (%)"), (TOTAL, ms.LY_TOTAL)] == 1.0

    def test_it_is_zero_when_last_year_had_nothing(self):
        import pandas as _pd
        empty = af_ms([("2026-08-23", "2026-08-03", "DIRECT", 1, 10.0)])
        block = ms.build_block(empty, AS_OF_MS, MONTH_MS, SEGMENTS_MS, measure="revenue")
        assert block.loc[("Weekday Total", "Mix (%)"), (TOTAL, ms.LY_TOTAL)] == 0


# ---- dashboard_tab_variance ----
# Variance tab frame builders: daily grid and the by-segment block.

AS_OF_VAR = date(2026, 8, 23)
MONTH_VAR = date(2026, 8, 1)


def af_var(rows):
    return pd.DataFrame(
        [{"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
          "rate_plan": "R", "room_sold": rooms, "revenue_net": rev}
         for a, s, seg, rooms, rev in rows]
    )


def avail(rows):
    cols = ["stay_date", "room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    out = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    out["stay_date"] = pd.to_datetime(out["stay_date"])
    return out


AF_VAR = af_var([
    ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
    ("2026-08-22", "2026-08-05", "DIRECT", 8, 780.0),
    ("2025-08-23", "2025-08-05", "DIRECT", 6, 540.0),
    ("2026-08-23", "2026-08-06", "OTA", 4, 360.0),
])

AV = avail([
    ("2026-08-05", 10, 0, 0, 2, 1, 100, 15),
    ("2026-08-06", 4, 0, 0, 0, 0, 100, 6),
    ("2025-08-05", 6, 0, 0, 5, 0, 100, 9),
])

REV, RMS, OCC, ARR = "Room Revenue", "Rooms Sold", "Occupancy", "ARR"


class TestBuildDaily:
    GRID = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)

    def test_has_one_row_per_day_of_the_selected_month_plus_a_total(self):
        assert len(self.GRID) == 32
        assert self.GRID.index[-1] == "Total"
        assert self.GRID.index[0] == date(2026, 8, 1)
        assert self.GRID.index[30] == date(2026, 8, 31)

    def test_revenue_today_is_the_on_the_books_figure_for_that_stay_date(self):
        assert self.GRID.loc[date(2026, 8, 5), (REV, "Today")] == pytest.approx(1000.0)

    def test_revenue_pickup_is_the_movement_since_the_previous_as_of(self):
        assert self.GRID.loc[date(2026, 8, 5), (REV, "Pickup")] == pytest.approx(220.0)

    def test_revenue_stly_reads_the_same_day_last_year_at_last_years_as_of(self):
        assert self.GRID.loc[date(2026, 8, 5), (REV, "ST-LY")] == pytest.approx(540.0)

    def test_revenue_yoy_is_today_less_stly(self):
        assert self.GRID.loc[date(2026, 8, 5), (REV, "YoY ∆")] == pytest.approx(460.0)

    def test_rooms_sold_follows_the_same_four_columns(self):
        row = self.GRID.loc[date(2026, 8, 5)]
        assert row[(RMS, "Today")] == 10
        assert row[(RMS, "Pickup")] == 2
        assert row[(RMS, "ST-LY")] == 6
        assert row[(RMS, "YoY ∆")] == 4

    def test_rooms_available_is_stock_less_dfs(self):
        assert self.GRID.loc[date(2026, 8, 5), ("Rooms Available", "Today")] == 98

    def test_dfs_and_roos_come_straight_from_availability(self):
        row = self.GRID.loc[date(2026, 8, 5)]
        assert row[("DFS", "Today")] == 2
        assert row[("ROOS", "Today")] == 1

    def test_rooms_available_stly_uses_last_years_availability(self):
        assert self.GRID.loc[date(2026, 8, 5), ("Rooms Available", "ST-LY")] == 95

    def test_occupancy_is_rooms_sold_over_rooms_available(self):
        assert self.GRID.loc[date(2026, 8, 5), (OCC, "Today")] == pytest.approx(10 / 98)

    def test_occupancy_stly_uses_last_years_denominator(self):
        assert self.GRID.loc[date(2026, 8, 5), (OCC, "ST-LY")] == pytest.approx(6 / 95)

    def test_arr_is_revenue_over_rooms_sold(self):
        assert self.GRID.loc[date(2026, 8, 5), (ARR, "Today")] == pytest.approx(100.0)

    def test_arr_pickup_is_todays_arr_less_yesterdays(self):
        # today 1000/10 = 100; yesterday 780/8 = 97.5
        assert self.GRID.loc[date(2026, 8, 5), (ARR, "Pickup")] == pytest.approx(2.5)

    def test_a_day_with_no_bookings_is_zero_not_missing(self):
        assert self.GRID.loc[date(2026, 8, 20), (REV, "Today")] == 0
        assert self.GRID.loc[date(2026, 8, 20), (ARR, "Today")] == 0

    def test_total_row_sums_the_additive_columns(self):
        assert self.GRID.loc["Total", (REV, "Today")] == pytest.approx(1360.0)
        assert self.GRID.loc["Total", (RMS, "Today")] == 14

    def test_total_arr_is_recomputed_from_totals_not_a_sum_of_daily_arrs(self):
        assert self.GRID.loc["Total", (ARR, "Today")] == pytest.approx(1360.0 / 14)

    def test_total_occupancy_is_recomputed_from_totals(self):
        total_avail = self.GRID.loc["Total", ("Rooms Available", "Today")]
        assert self.GRID.loc["Total", (OCC, "Today")] == pytest.approx(14 / total_avail)

    def test_an_empty_booking_frame_still_produces_the_full_month(self):
        grid = variance.build_daily(AF_VAR.iloc[0:0], AV, AS_OF_VAR, MONTH_VAR)
        assert len(grid) == 32
        assert grid.loc["Total", (REV, "Today")] == 0


BUD = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01")] * 2,
    "eod_segment": ["DIRECT", "OTA"],
    "monthly_budget_accom": [3100.0, 6200.0],
    "monthly_budget_rns": [31.0, 62.0],
    "monthly_budget": [3100.0, 6200.0],
})

SEGMENTS_VAR = ["DIRECT", "OTA", "MICE"]


class TestBuildSegments:
    BLOCK = variance.build_segments(AF_VAR, BUD, AS_OF_VAR, date(2026, 8, 5), SEGMENTS_VAR)

    def test_has_one_row_per_configured_segment_plus_a_total(self):
        assert list(self.BLOCK.index) == ["DIRECT", "OTA", "MICE", "Total"]

    def test_revenue_today_is_that_segments_otb_for_the_chosen_day(self):
        assert self.BLOCK.loc["DIRECT", (REV, "Today")] == pytest.approx(1000.0)

    def test_a_segment_with_no_bookings_is_zero(self):
        assert self.BLOCK.loc["MICE", (REV, "Today")] == 0

    def test_pickup_is_the_segment_movement_since_the_previous_as_of(self):
        assert self.BLOCK.loc["DIRECT", (REV, "Pickup")] == pytest.approx(220.0)

    def test_stly_reads_last_year_for_that_segment(self):
        assert self.BLOCK.loc["DIRECT", (REV, "ST-LY")] == pytest.approx(540.0)

    def test_arr_is_revenue_over_rooms_for_the_segment(self):
        assert self.BLOCK.loc["DIRECT", (ARR, "Today")] == pytest.approx(100.0)

    def test_budget_revenue_is_the_monthly_accom_budget_spread_over_the_month(self):
        assert self.BLOCK.loc["DIRECT", ("Budget", "Room Revenue")] == pytest.approx(100.0)

    def test_budget_rooms_is_the_monthly_room_nights_budget_spread_over_the_month(self):
        assert self.BLOCK.loc["DIRECT", ("Budget", "Room Sold")] == pytest.approx(1.0)

    def test_budget_arr_is_budget_revenue_over_budget_rooms(self):
        assert self.BLOCK.loc["DIRECT", ("Budget", "ARR")] == pytest.approx(100.0)

    def test_a_segment_with_no_budget_row_is_zero(self):
        assert self.BLOCK.loc["MICE", ("Budget", "Room Revenue")] == 0

    def test_total_row_sums_revenue_and_rooms(self):
        assert self.BLOCK.loc["Total", (REV, "Today")] == pytest.approx(1000.0)
        assert self.BLOCK.loc["Total", (RMS, "Today")] == 10

    def test_total_arr_is_recomputed_from_the_totals(self):
        assert self.BLOCK.loc["Total", (ARR, "Today")] == pytest.approx(100.0)


class TestTotalRowArrPickupIsAMovement:
    """Workbook Q37: P37 - ((D37-E37)/(H37-I37)) - today's ARR less yesterday's, not the
    ARR of the pickup itself."""

    GRID = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)

    def test_total_arr_pickup_is_the_change_in_arr_not_the_arr_of_the_pickup(self):
        g = self.GRID
        rev_today = g.loc["Total", (REV, "Today")]
        rev_pick = g.loc["Total", (REV, "Pickup")]
        rms_today = g.loc["Total", (RMS, "Today")]
        rms_pick = g.loc["Total", (RMS, "Pickup")]
        yesterday = (rev_today - rev_pick) / (rms_today - rms_pick)
        expected = (rev_today / rms_today) - yesterday
        assert g.loc["Total", (ARR, "Pickup")] == pytest.approx(expected)

    def test_it_is_not_the_arr_of_the_pickup_alone(self):
        g = self.GRID
        arr_of_pickup = g.loc["Total", (REV, "Pickup")] / g.loc["Total", (RMS, "Pickup")]
        assert g.loc["Total", (ARR, "Pickup")] != pytest.approx(arr_of_pickup)

    def test_zero_pickup_rooms_does_not_divide_by_zero(self):
        flat = af_var([("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
                   ("2026-08-22", "2026-08-05", "DIRECT", 10, 1000.0)])
        grid = variance.build_daily(flat, AV, AS_OF_VAR, MONTH_VAR)
        assert grid.loc["Total", (ARR, "Pickup")] == pytest.approx(0.0)


class TestSegmentTotalArrPickupIsAMovement:
    """Workbook M54 follows the same shape as M44."""

    def test_segment_total_arr_pickup_is_the_change_in_arr(self):
        block = variance.build_segments(AF_VAR, BUD, AS_OF_VAR, date(2026, 8, 5), SEGMENTS_VAR)
        rev_today = block.loc["Total", (REV, "Today")]
        rev_pick = block.loc["Total", (REV, "Pickup")]
        rms_today = block.loc["Total", (RMS, "Today")]
        rms_pick = block.loc["Total", (RMS, "Pickup")]
        yesterday = (rev_today - rev_pick) / (rms_today - rms_pick)
        expected = (rev_today / rms_today) - yesterday
        assert block.loc["Total", (ARR, "Pickup")] == pytest.approx(expected)


CAPACITY_GROUPS = ("Rooms Available", "DFS", "ROOS")


class TestDailyGridSplit:
    """The daily grid is split so the part read every day is not 23 columns wide."""

    GRID = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)
    MAIN = variance.split_daily(GRID, variance.MAIN_GROUPS)
    CAP = variance.split_daily(GRID, CAPACITY_GROUPS)

    def test_the_main_table_holds_the_four_metric_blocks(self):
        assert sorted({c[0] for c in self.MAIN.columns}) == \
            ["ARR", "Occupancy", "Room Revenue", "Rooms Sold"]

    def test_the_capacity_table_holds_the_room_counts(self):
        assert sorted({c[0] for c in self.CAP.columns}) == \
            ["DFS", "ROOS", "Rooms Available"]

    def test_the_split_loses_no_columns(self):
        assert len(self.MAIN.columns) + len(self.CAP.columns) == len(self.GRID.columns)

    def test_no_column_appears_in_both(self):
        assert not set(self.MAIN.columns) & set(self.CAP.columns)

    def test_both_tables_keep_every_day(self):
        assert len(self.MAIN) == len(self.CAP) == len(self.GRID)

    def test_both_tables_keep_the_total_row(self):
        assert self.MAIN.index[-1] == "Total"
        assert self.CAP.index[-1] == "Total"

    def test_the_rows_line_up_between_the_two(self):
        assert list(self.MAIN.index) == list(self.CAP.index)

    def test_the_values_are_unchanged_by_splitting(self):
        assert self.MAIN.loc[date(2026, 8, 5), (REV, "Today")] == pytest.approx(
            self.GRID.loc[date(2026, 8, 5), (REV, "Today")])
        assert self.CAP.loc[date(2026, 8, 5), ("DFS", "Today")] == \
            self.GRID.loc[date(2026, 8, 5), ("DFS", "Today")]

    def test_the_main_table_is_materially_narrower(self):
        assert len(self.MAIN.columns) < len(self.GRID.columns) * 0.8


VAR_COMP_AF = af_var([
    ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
    ("2026-08-23", "2026-08-05", "COMP", 3, 0.0),
    ("2026-08-23", "2026-08-05", "HOUSEUSE", 2, 0.0),
])


class TestVarianceExcludesOccupancyCategories:
    """The daily grid reports sellable business only."""

    GRID = variance.build_daily(VAR_COMP_AF, AV, AS_OF_VAR, MONTH_VAR, SEGMENTS_VAR)

    def test_rooms_sold_leaves_comp_and_house_use_out(self):
        assert self.GRID.loc[date(2026, 8, 5), (RMS, "Today")] == 10

    def test_the_total_row_leaves_them_out_too(self):
        assert self.GRID.loc["Total", (RMS, "Today")] == 10

    def test_occupancy_follows_the_smaller_room_count(self):
        row = self.GRID.loc[date(2026, 8, 5)]
        assert row[(OCC, "Today")] < 1.0

    def test_the_note_says_they_are_not_included(self):
        assert variance.NOTES_DAILY == (
            "Rooms Sold excludes complimentary rooms and house-use rooms.",)

    def test_the_segment_note_says_the_same(self):
        assert variance.NOTES_SEGMENT == (
            "Rooms Sold excludes complimentary rooms and house-use rooms.",)


# ---- dashboard_tab_production ----
# Production tabs: period x group grids at weekly, monthly and yearly granularity.

AS_OF_PROD = date(2026, 8, 23)
FY = 4
SEGMENTS_PROD = ["DIRECT", "OTA", "MICE"]


def af_prod(rows):
    return pd.DataFrame(
        [{"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp(s), "ms_dor": seg,
          "rate_plan": rp, "room_sold": rooms, "revenue_net": rev}
         for a, s, seg, rp, rooms, rev in rows]
    )


AF_PROD = af_prod([
    # closed month (May 2026) - snapshot is its own month end
    ("2026-05-31", "2026-05-10", "DIRECT", "DIRBB", 4, 400.0),
    ("2026-08-23", "2026-05-10", "DIRECT", "DIRBB", 99, 9900.0),
    # current month - snapshot is the selected as-of
    ("2026-08-23", "2026-08-18", "DIRECT", "DIRBB", 6, 600.0),
    ("2026-08-23", "2026-08-19", "OTA", "SFBB", 2, 160.0),
    ("2026-08-22", "2026-08-18", "DIRECT", "DIRBB", 5, 500.0),
    # last year, same time, for the comparison rows
    ("2025-08-23", "2025-08-19", "DIRECT", "DIRBB", 3, 240.0),
])


class TestPeriodLabels:
    def test_monthly_label(self):
        assert production.label(date(2026, 8, 1), "monthly", FY) == "Aug-2026"

    def test_weekly_label_names_the_week_commencing(self):
        assert production.label(date(2026, 8, 17), "weekly", FY) == "W/C 17 Aug 2026"

    def test_yearly_label_spans_the_fiscal_year(self):
        assert production.label(date(2026, 4, 1), "yearly", FY) == "FY2026/27"

    def test_yearly_label_for_a_january_fiscal_year_is_the_calendar_year(self):
        assert production.label(date(2026, 1, 1), "yearly", 1) == "2026"


class TestMonthlyBuild:
    GRID = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "ms_dor", "revenue", index=SEGMENTS_PROD)

    def test_columns_start_at_the_fiscal_year_start(self):
        assert list(self.GRID.columns)[0] == "Apr-2026"

    def test_rows_are_the_supplied_groups_plus_a_total(self):
        assert list(self.GRID.index) == ["DIRECT", "OTA", "MICE", "TOTAL"]

    def test_a_closed_month_uses_its_own_month_end_snapshot_not_the_as_of(self):
        assert self.GRID.loc["DIRECT", "May-2026"] == pytest.approx(400.0)

    def test_the_current_month_uses_the_selected_as_of(self):
        assert self.GRID.loc["DIRECT", "Aug-2026"] == pytest.approx(600.0)

    def test_total_row_sums_the_groups(self):
        assert self.GRID.loc["TOTAL", "Aug-2026"] == pytest.approx(760.0)

    def test_a_period_with_no_activity_is_zero(self):
        assert self.GRID.loc["DIRECT", "Jun-2026"] == 0

    def test_a_group_with_no_activity_is_zero(self):
        assert self.GRID.loc["MICE", "Aug-2026"] == 0

    def test_rooms_measure_counts_room_nights(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "ms_dor", "rooms", index=SEGMENTS_PROD)
        assert grid.loc["DIRECT", "Aug-2026"] == 6

    def test_arr_measure_is_revenue_over_rooms(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "ms_dor", "arr", index=SEGMENTS_PROD)
        assert grid.loc["DIRECT", "Aug-2026"] == pytest.approx(100.0)

    def test_arr_total_is_recomputed_from_the_totals(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "ms_dor", "arr", index=SEGMENTS_PROD)
        assert grid.loc["TOTAL", "Aug-2026"] == pytest.approx(760.0 / 8)


class TestWeeklyBuild:
    GRID = production.build(AF_PROD, AS_OF_PROD, FY, "weekly", "ms_dor", "revenue", index=SEGMENTS_PROD)

    def test_buckets_stay_dates_into_their_iso_week(self):
        assert self.GRID.loc["DIRECT", "W/C 17 Aug 2026"] == pytest.approx(600.0)

    def test_a_partial_week_is_flagged_without_altering_the_column_key(self):
        # the as-of falls inside the week commencing 17 Aug, so that period is part OTB
        assert "W/C 17 Aug 2026" in self.GRID.attrs["partial"]
        assert "W/C 17 Aug 2026" in self.GRID.columns

    def test_a_closed_week_snapshots_at_its_own_end(self):
        assert self.GRID.loc["DIRECT", "W/C 04 May 2026"] == pytest.approx(400.0)


class TestYearlyBuild:
    def test_groups_the_whole_fiscal_year_into_one_column(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "yearly", "ms_dor", "revenue", index=SEGMENTS_PROD)
        assert "FY2026/27" in grid.columns
        assert grid.loc["DIRECT", "FY2026/27"] == pytest.approx(1000.0)


class TestRatePlanBuild:
    def test_groups_by_rate_plan(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue")
        assert "DIRBB" in grid.index
        assert "SFBB" in grid.index

    def test_derives_its_row_list_from_the_data_when_none_is_supplied(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue")
        assert grid.index[-1] == "TOTAL"

    def test_top_n_keeps_the_largest_and_collapses_the_rest_into_others(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue", top_n=1)
        assert "DIRBB" in grid.index
        assert "Others" in grid.index
        assert "SFBB" not in grid.index

    def test_others_carries_the_collapsed_revenue(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue", top_n=1)
        assert grid.loc["Others", "Aug-2026"] == pytest.approx(160.0)

    def test_the_total_is_unchanged_by_collapsing(self):
        full = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue")
        cut = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue", top_n=1)
        assert cut.loc["TOTAL", "Aug-2026"] == pytest.approx(full.loc["TOTAL", "Aug-2026"])

    def test_top_n_larger_than_the_group_count_adds_no_others_row(self):
        grid = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "rate_plan", "revenue", top_n=99)
        assert "Others" not in grid.index


class TestComparison:
    GRID = production.build(AF_PROD, AS_OF_PROD, FY, "monthly", "ms_dor", "revenue",
                            index=SEGMENTS_PROD, compare=True)

    def test_each_group_gains_value_stly_variance_and_mix_rows(self):
        for row in ("Value", "ST-LY", "Variance", "Mix (%)"):
            assert ("DIRECT", row) in self.GRID.index

    def test_value_matches_the_simple_build(self):
        assert self.GRID.loc[("DIRECT", "Value"), "Aug-2026"] == pytest.approx(600.0)

    def test_stly_reads_the_equivalent_period_last_year(self):
        assert self.GRID.loc[("DIRECT", "ST-LY"), "Aug-2026"] == pytest.approx(240.0)

    def test_variance_is_value_less_stly(self):
        assert self.GRID.loc[("DIRECT", "Variance"), "Aug-2026"] == pytest.approx(360.0)

    def test_mix_is_the_share_of_the_period_total(self):
        assert self.GRID.loc[("DIRECT", "Mix (%)"), "Aug-2026"] == pytest.approx(600.0 / 760.0)

    def test_a_period_with_no_revenue_has_a_zero_mix(self):
        assert self.GRID.loc[("DIRECT", "Mix (%)"), "Jun-2026"] == 0


class TestEmptyInput_prod:
    def test_an_empty_frame_yields_a_total_only_grid_without_raising(self):
        grid = production.build(AF_PROD.iloc[0:0], AS_OF_PROD, FY, "monthly", "ms_dor", "revenue",
                                index=SEGMENTS_PROD)
        assert grid.loc["TOTAL"].sum() == 0


class TestTheVarianceRevenueHeadingNamesTheRooms:
    """Daily Variance and Breakdown By Date both read off the same group heading."""

    def test_the_group_heading_is_room_revenue(self):
        assert variance.REV == "Room Revenue"

    def test_the_daily_grid_carries_it(self):
        grid = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)
        assert "Room Revenue" in {c[0] for c in grid.columns}

    def test_the_daily_grid_drops_the_bare_revenue_heading(self):
        grid = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)
        assert "Revenue" not in {c[0] for c in grid.columns}

    def test_the_main_half_of_the_split_keeps_it(self):
        grid = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)
        main = variance.split_daily(grid, variance.MAIN_GROUPS)
        assert "Room Revenue" in {c[0] for c in main.columns}

    def test_the_breakdown_by_date_carries_it_too(self):
        assert "Room Revenue" in {c[0] for c in variance.SEGMENT_COLUMNS}

    def test_every_daily_column_still_has_a_format(self):
        grid = variance.build_daily(AF_VAR, AV, AS_OF_VAR, MONTH_VAR)
        fmt = variance._formats()
        assert all(c in fmt for c in grid.columns)

    def test_the_budget_sub_column_follows_it(self):
        assert ("Budget", "Room Revenue") in variance.SEGMENT_COLUMNS

    def test_no_bare_revenue_heading_is_left_in_the_breakdown(self):
        assert all("Revenue" not in str(c) or "Room Revenue" in str(c)
                   for group in variance.SEGMENT_COLUMNS for c in group)

    def test_the_budget_revenue_still_carries_its_number(self):
        block = variance.build_segments(AF_VAR, BUD, AS_OF_VAR, date(2026, 8, 5),
                                        SEGMENTS_VAR)
        assert ("Budget", "Room Revenue") in block.columns

    def test_the_budget_revenue_is_still_money(self):
        assert variance._segment_formats()[("Budget", "Room Revenue")] == "money"


class TestRevenueLabelsNameTheRooms:
    """These tabs report accommodation revenue only, so no heading says just Revenue."""

    MS = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")
    CX = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")

    def test_the_market_segment_heatmap_is_room_revenue(self):
        assert ms.HEATMAPS[0] == ("revenue", "Room Revenue")

    def test_the_market_segment_block_is_otb_room_revenue(self):
        assert '("revenue", "OTB Room Revenue")' in self.MS

    def test_no_bare_revenue_label_is_left_in_market_segments(self):
        assert '"Revenue"' not in self.MS and '"OTB Revenue"' not in self.MS

    def test_the_cancellation_measure_picker_says_room_revenue(self):
        assert '"Room Revenue" if m == "revenue"' in self.CX

    def test_the_cancellation_chart_axis_says_room_revenue(self):
        assert '"Room Revenue" if money' in self.CX

    def test_no_bare_revenue_label_is_left_in_cancellations(self):
        assert '"Revenue"' not in self.CX


class TestTheChartsAreFixed:
    """A scroll over a chart moved the chart, not the page. Both axes are pinned now."""

    CXL = pathlib.Path("dashboard/tabs/cancellations.py").read_text(encoding="utf8")
    MS = pathlib.Path("dashboard/tabs/market_segments.py").read_text(encoding="utf8")

    def test_every_chart_is_drawn_with_the_shared_settings(self):
        for src in (self.CXL, self.MS):
            assert src.count("tables.PLOTLY_CONFIG") == src.count("st.plotly_chart")

    def test_the_hover_menu_is_off(self):
        assert tables.PLOTLY_CONFIG["displayModeBar"] is False

    def test_a_scroll_does_not_zoom(self):
        assert tables.PLOTLY_CONFIG["scrollZoom"] is False

    def test_a_cancellation_chart_cannot_be_zoomed(self):
        fig = cx._glance_chart(pd.Series([2.0, -1.0], index=["A", "B"]),
                               "t", False, False)
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True

    def test_a_segment_chart_cannot_be_zoomed(self):
        frame = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["A", "B"],
                             columns=["Mon", "Tue"])
        fig = ms._heat_chart(frame, "t", False)
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True

    def test_a_chart_cannot_be_dragged(self):
        fig = cx._glance_chart(pd.Series([1.0], index=["A"]), "t", False, False)
        assert fig.layout.dragmode is False
