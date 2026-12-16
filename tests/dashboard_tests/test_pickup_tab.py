"""Pickup tab builders: headline block, segment blocks, 12-month and fiscal-month grids."""

from datetime import date
import pathlib

import pandas as pd
import pytest

from dashboard.tabs import pickup

AS_OF = date(2026, 8, 23)
MONTH = date(2026, 8, 1)
FY_START = 4


def af(rows):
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


AF = af([
    ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
    ("2026-08-23", "2026-08-25", "OTA", 5, 400.0),
    ("2026-08-22", "2026-08-05", "DIRECT", 8, 800.0),
    ("2025-08-23", "2025-08-05", "DIRECT", 6, 540.0),
    ("2025-08-31", "2025-08-05", "DIRECT", 9, 810.0),
    ("2026-09-30", "2026-09-10", "DIRECT", 3, 300.0),
    ("2026-08-23", "2026-09-10", "DIRECT", 2, 200.0),
])

# Two days of stock in the month keeps the arithmetic checkable by hand.
AV = avail([
    ("2026-08-05", 10, 0, 0, 0, 0, 100, 15),
    ("2026-08-25", 5, 0, 0, 0, 0, 100, 6),
])

BUD = pd.DataFrame({
    "month": [pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")],
    "eod_segment": ["DIRECT", "OTA", "DIRECT"],
    "monthly_budget_accom": [900.0, 300.0, 500.0],
    "monthly_budget_rns": [9.0, 3.0, 5.0],
    "monthly_budget": [900.0, 300.0, 500.0],
})

SEGMENTS = ["DIRECT", "OTA", "MICE"]
COLS = ["Room Revenue", "RNs", "Occ %", "ARR"]


class TestHeadline:
    HL = pickup.build_headline(AF, AV, BUD, AS_OF, MONTH, SEGMENTS)

    def test_rows_follow_the_workbook_order(self):
        assert list(self.HL.index) == [
            "OTB Today", "Today's Pickup", "Budget", "Variance to Budget",
            "STLY", "Variance to STLY", "Aug Total Last Year",
        ]

    def test_columns_are_revenue_rns_occupancy_and_arr(self):
        assert list(self.HL.columns) == COLS

    def test_otb_today_totals_the_month(self):
        assert self.HL.loc["OTB Today", "Room Revenue"] == pytest.approx(1400.0)
        assert self.HL.loc["OTB Today", "RNs"] == 15

    def test_occupancy_denominator_is_the_months_total_stock(self):
        assert self.HL.loc["OTB Today", "Occ %"] == pytest.approx(15 / 200)

    def test_arr_is_revenue_over_room_nights(self):
        assert self.HL.loc["OTB Today", "ARR"] == pytest.approx(1400.0 / 15)

    def test_pickup_is_the_movement_since_the_previous_as_of(self):
        assert self.HL.loc["Today's Pickup", "Room Revenue"] == pytest.approx(600.0)
        assert self.HL.loc["Today's Pickup", "RNs"] == 7

    def test_pickup_arr_is_todays_arr_less_yesterdays(self):
        yesterday = 800.0 / 8
        assert self.HL.loc["Today's Pickup", "ARR"] == pytest.approx(1400.0 / 15 - yesterday)

    def test_budget_sums_the_configured_segments_only(self):
        assert self.HL.loc["Budget", "Room Revenue"] == pytest.approx(1200.0)
        assert self.HL.loc["Budget", "RNs"] == pytest.approx(12.0)

    def test_variance_to_budget_is_otb_less_budget(self):
        assert self.HL.loc["Variance to Budget", "Room Revenue"] == pytest.approx(200.0)

    def test_stly_reads_last_year_at_last_years_as_of(self):
        assert self.HL.loc["STLY", "Room Revenue"] == pytest.approx(540.0)

    def test_stly_occupancy_uses_this_years_stock_matching_the_workbook(self):
        assert self.HL.loc["STLY", "Occ %"] == pytest.approx(6 / 200)

    def test_variance_to_stly_is_otb_less_stly(self):
        assert self.HL.loc["Variance to STLY", "Room Revenue"] == pytest.approx(860.0)

    def test_month_total_last_year_uses_last_years_month_end_snapshot(self):
        assert self.HL.loc["Aug Total Last Year", "Room Revenue"] == pytest.approx(810.0)


class TestHeadlineExtras:
    EX = pickup.build_extras(AF, AV, BUD, AS_OF, MONTH, SEGMENTS)

    def test_reports_the_months_total_room_stock(self):
        assert self.EX["total_stock"] == 200

    def test_revenue_budget_achieved_is_otb_over_budget(self):
        assert self.EX["revenue_pct"] == pytest.approx(1400.0 / 1200.0)

    def test_room_budget_achieved_is_otb_rooms_over_budget_rooms(self):
        assert self.EX["rooms_pct"] == pytest.approx(15 / 12)

    def test_shortfall_is_zero_once_budget_is_beaten(self):
        assert self.EX["revenue_shortfall"] == 0

    def test_rooms_available_reads_the_days_still_to_come(self):
        # only the 25th falls after the as-of: 100 stock less the 5 already sold
        assert self.EX["rooms_available"] == pytest.approx(95)

    def test_minimum_arr_required_is_a_dash_when_budget_is_already_met(self):
        assert self.EX["min_arr"] == "-"

    def test_minimum_arr_required_is_the_gap_over_rooms_available_when_behind(self):
        lean = BUD.assign(monthly_budget_accom=[5000.0, 300.0, 500.0])
        ex = pickup.build_extras(AF, AV, lean, AS_OF, MONTH, SEGMENTS)
        gap = 5300.0 - 1400.0
        assert ex["min_arr"] == pytest.approx(gap / ex["rooms_available"])


class TestBySegment:
    BLOCK = pickup.build_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS, measure="revenue")

    def test_has_a_row_per_segment_plus_a_total(self):
        assert list(self.BLOCK.index) == ["DIRECT", "OTA", "MICE", "TOTAL"]

    def test_columns_match_the_workbook(self):
        assert list(self.BLOCK.columns) == [
            "(%)", "Today", "Variance", "Budget", "Variance to Budget",
            "ST-LY", "Variance to ST-LY", "Aug Total LY",
        ]

    def test_today_is_the_segments_otb_for_the_month(self):
        assert self.BLOCK.loc["DIRECT", "Today"] == pytest.approx(1000.0)

    def test_mix_percent_is_the_share_of_the_total(self):
        assert self.BLOCK.loc["DIRECT", "(%)"] == pytest.approx(1000.0 / 1400.0)

    def test_variance_column_is_the_pickup(self):
        assert self.BLOCK.loc["DIRECT", "Variance"] == pytest.approx(200.0)

    def test_budget_is_the_segments_monthly_accommodation_budget(self):
        assert self.BLOCK.loc["DIRECT", "Budget"] == pytest.approx(900.0)

    def test_a_segment_with_no_activity_is_zero_throughout(self):
        assert self.BLOCK.loc["MICE", "Today"] == 0
        assert self.BLOCK.loc["MICE", "Budget"] == 0

    def test_rooms_measure_uses_room_nights_and_the_room_budget(self):
        rooms = pickup.build_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS, measure="rooms")
        assert rooms.loc["DIRECT", "Today"] == 10
        assert rooms.loc["DIRECT", "Budget"] == pytest.approx(9.0)

    def test_total_row_sums_the_segments(self):
        assert self.BLOCK.loc["TOTAL", "Today"] == pytest.approx(1400.0)


class TestArrBySegment:
    def test_derives_arr_from_the_revenue_and_rooms_blocks(self):
        block = pickup.build_arr_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS)
        assert block.loc["DIRECT", "Today"] == pytest.approx(100.0)
        assert block.loc["OTA", "Today"] == pytest.approx(80.0)

    def test_budget_arr_is_budget_revenue_over_budget_rooms(self):
        block = pickup.build_arr_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS)
        assert block.loc["DIRECT", "Budget"] == pytest.approx(100.0)

    def test_a_segment_with_no_rooms_is_zero_not_an_error(self):
        block = pickup.build_arr_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS)
        assert block.loc["MICE", "Today"] == 0

    def test_total_arr_comes_from_the_totals(self):
        block = pickup.build_arr_by_segment(AF, BUD, AS_OF, MONTH, SEGMENTS)
        assert block.loc["TOTAL", "Today"] == pytest.approx(1400.0 / 15)


class TestTwelveMonths:
    GRID = pickup.build_twelve_months(AF, BUD, AS_OF, MONTH, measure="revenue")

    def test_has_twelve_month_rows_starting_at_the_current_month(self):
        assert len(self.GRID) == 12
        assert self.GRID.index[0] == "Aug-2026"
        assert self.GRID.index[-1] == "Jul-2027"

    def test_otb_is_the_months_total_at_the_selected_as_of(self):
        assert self.GRID.loc["Aug-2026", "OTB"] == pytest.approx(1400.0)

    def test_pickup_is_the_movement_since_the_previous_as_of(self):
        assert self.GRID.loc["Aug-2026", "Pickup"] == pytest.approx(600.0)

    def test_budget_comes_from_the_monthly_budget(self):
        assert self.GRID.loc["Aug-2026", "Budget"] == pytest.approx(1200.0)
        assert self.GRID.loc["Sep-2026", "Budget"] == pytest.approx(500.0)

    def test_stly_uses_last_years_as_of_and_last_years_month(self):
        assert self.GRID.loc["Aug-2026", "STLY"] == pytest.approx(540.0)

    def test_total_ly_uses_last_years_month_end_snapshot(self):
        assert self.GRID.loc["Aug-2026", "Total LY"] == pytest.approx(810.0)

    def test_a_future_month_with_bookings_is_picked_up(self):
        assert self.GRID.loc["Sep-2026", "OTB"] == pytest.approx(200.0)

    def test_rooms_measure_switches_to_room_nights(self):
        grid = pickup.build_twelve_months(AF, BUD, AS_OF, MONTH, measure="rooms")
        assert grid.loc["Aug-2026", "OTB"] == 15
        assert grid.loc["Aug-2026", "Budget"] == pytest.approx(12.0)


class TestOnlineOffline:
    GRID = pickup.build_online_offline(AF, AS_OF, MONTH)

    def test_has_twelve_month_rows(self):
        assert len(self.GRID) == 12

    def test_online_covers_the_ota_and_cro_segments(self):
        assert self.GRID.loc["Aug-2026", "Online"] == pytest.approx(400.0)

    def test_offline_is_the_remainder_of_the_month(self):
        assert self.GRID.loc["Aug-2026", "Offline"] == pytest.approx(1000.0)

    def test_shares_sum_to_one_when_there_is_revenue(self):
        row = self.GRID.loc["Aug-2026"]
        assert row["Online %"] + row["Offline %"] == pytest.approx(1.0)

    def test_a_month_with_no_revenue_has_zero_shares(self):
        row = self.GRID.loc["Dec-2026"]
        assert row["Online %"] == 0
        assert row["Offline %"] == 0


class TestFiscalMonths:
    GRID = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS, measure="revenue")

    def test_columns_run_the_fiscal_year_from_april(self):
        assert list(self.GRID.columns)[0] == "Apr-2026"
        assert list(self.GRID.columns)[-1] == "Mar-2027"
        assert len(self.GRID.columns) == 12

    def test_rows_are_the_segments_plus_a_total(self):
        assert list(self.GRID.index) == ["DIRECT", "OTA", "MICE", "TOTAL"]

    def test_the_current_month_uses_the_selected_as_of(self):
        assert self.GRID.loc["DIRECT", "Aug-2026"] == pytest.approx(1000.0)

    def test_a_closed_month_uses_its_own_month_end_snapshot(self):
        assert self.GRID.loc["DIRECT", "Sep-2026"] == pytest.approx(200.0)

    def test_total_row_sums_the_segments(self):
        assert self.GRID.loc["TOTAL", "Aug-2026"] == pytest.approx(1400.0)

    def test_ytd_variant_caps_the_current_month_at_the_as_of_date(self):
        ytd = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS,
                                         measure="revenue", to_date=True)
        # the 25 Aug booking falls after the 23 Aug as-of, so it drops out
        assert ytd.loc["OTA", "Aug-2026"] == 0
        assert ytd.loc["DIRECT", "Aug-2026"] == pytest.approx(1000.0)


class TestHeadlineExcludesOccupancyCategories:
    """The headline reports sellable business, so it agrees with the segment blocks."""

    WITH_COMP = af([
        ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
        ("2026-08-23", "2026-08-05", "COMP", 3, 0.0),
        ("2026-08-23", "2026-08-05", "HOUSEUSE", 2, 0.0),
    ])

    def test_headline_rooms_leave_comp_and_house_use_out(self):
        hl = pickup.build_headline(self.WITH_COMP, AV, BUD, AS_OF, MONTH, SEGMENTS)
        assert hl.loc["OTB Today", "RNs"] == 10

    def test_the_segment_block_excludes_them_as_it_always_did(self):
        seg = pickup.build_by_segment(self.WITH_COMP, BUD, AS_OF, MONTH, SEGMENTS,
                                      measure="rooms")
        assert seg.loc["TOTAL", "Today"] == 10

    def test_the_headline_and_the_segment_total_now_agree(self):
        hl = pickup.build_headline(self.WITH_COMP, AV, BUD, AS_OF, MONTH, SEGMENTS)
        seg = pickup.build_by_segment(self.WITH_COMP, BUD, AS_OF, MONTH, SEGMENTS,
                                      measure="rooms")
        assert hl.loc["OTB Today", "RNs"] == seg.loc["TOTAL", "Today"]

    def test_occupancy_counts_only_the_rooms_that_were_sold(self):
        hl = pickup.build_headline(self.WITH_COMP, AV, BUD, AS_OF, MONTH, SEGMENTS)
        assert hl.loc["OTB Today", "Occ %"] == pytest.approx(10 / 200)

    def test_the_twelve_month_block_excludes_them_too(self):
        grid = pickup.build_twelve_months(self.WITH_COMP, BUD, AS_OF, MONTH,
                                          measure="rooms", segments=SEGMENTS)
        assert grid.loc["Aug-2026", "OTB"] == 10

class TestPickupLayout:
    """Items 1-4: donuts and capacity on top, then the summary, then the two cards."""

    import pathlib
    SRC = pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")
    BODY = SRC.split("def render")[1]

    def test_the_comp_and_house_use_note_is_gone(self):
        assert "included here" not in self.SRC

    def test_both_budget_percentages_are_donuts(self):
        assert "tables.donut(ex[\"revenue_pct\"]" in self.SRC
        assert "tables.donut(ex[\"rooms_pct\"]" in self.SRC

    def test_the_donuts_sit_beside_the_capacity_cards(self):
        assert self.BODY.index("tables.donut") < self.BODY.index("capacity_cards")

    def test_the_donuts_come_before_the_summary_table(self):
        assert self.BODY.index("tables.donut") < self.BODY.index("Pickup Overview")

    def test_the_movement_rows_are_sub_rows(self):
        assert pickup.HEADLINE_SUBS == {"Today's Pickup", "Variance to Budget",
                                        "Variance to STLY"}
        assert "sub_rows=HEADLINE_SUBS" in self.SRC

    def test_only_the_movement_rows_are_signed(self):
        assert "signed_rows=HEADLINE_SUBS" in self.SRC
        assert "variance=[\"Revenue\", \"RNs\"" not in self.SRC

    def test_rooms_available_lost_the_word_required(self):
        assert "Rooms Available Required" not in self.SRC
        assert "Rooms Available to Sell" in self.SRC

    def test_the_last_two_figures_are_cards_below_the_summary(self):
        assert self.BODY.index("Pickup Overview") < self.BODY.index("Minimum ARR Required")

    def test_the_old_st_metric_calls_are_gone(self):
        assert "st.metric" not in self.SRC


class TestPickupPolish:
    """15-20: column width, card wording, colours and card order."""

    import pathlib
    SRC = pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")
    BODY = SRC.split("def render")[1]

    def test_the_overview_first_column_is_held_to_its_text(self):
        """Auto table width does this on its own; no per-column width is needed."""
        assert "narrow_index" not in self.SRC

    def test_the_rooms_card_says_available_to_sell(self):
        assert "Rooms Available to Sell" in self.SRC
        assert '"label": "Rooms Available"' not in self.SRC

    def test_the_rooms_card_is_a_whole_number(self):
        assert "fmt=tables.INT" in self.SRC

    def test_the_capacity_cards_sit_below_the_overview_table(self):
        assert self.BODY.index("Pickup Overview") < self.BODY.index("capacity_cards")

    def test_the_capacity_cards_sit_above_the_two_requirement_cards(self):
        assert self.BODY.index("capacity_cards") < self.BODY.index("Minimum ARR Required")

    def test_the_budget_columns_carry_no_highlight(self):
        assert "Budget" not in pickup.SEG_SHADE
        assert "Variance to Budget" not in pickup.SEG_SHADE
        assert "Budget" not in pickup.MONTH_SHADE
        assert "Variance" not in pickup.MONTH_SHADE

    def test_the_last_year_columns_keep_their_grey(self):
        assert pickup.SEG_SHADE["ST-LY"] == "shade"
        assert pickup.MONTH_SHADE["STLY"] == "shade"


class TestEveryPickupTableIsEvenlySpaced:
    """The whole tab reads with one column rhythm."""

    import pathlib
    SRC = pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")

    def test_every_table_asks_for_equal_columns(self):
        calls = self.SRC.count("tables.show_html(")
        assert calls and self.SRC.count("equal_cols=True") == calls


class TestYtdBudgetComparison:
    """Workbook Pickup!O:Q - the YTD blocks close with total, budget and variance.

    Budget is every whole month from the fiscal start up to last month, plus the
    current month pro-rated by days elapsed (the workbook's DAY($E$2)/DAY($M$6)).
    """

    # April and May whole, August pro-rated at 23/31 of the month.
    BUD = pd.DataFrame({
        "month": pd.to_datetime(["2026-04-01", "2026-05-01", "2026-08-01"]),
        "eod_segment": ["DIRECT", "DIRECT", "DIRECT"],
        "monthly_budget_accom": [1000.0, 500.0, 3100.0],
        "monthly_budget_rns": [10.0, 5.0, 31.0],
    })
    GRID = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS, measure="revenue",
                                      to_date=True, bud=BUD)

    def test_the_three_columns_close_the_block(self):
        assert list(self.GRID.columns)[-3:] == ["YTD", "Budget", "Variance"]

    def test_the_ytd_column_sums_the_months(self):
        months = [c for c in self.GRID.columns if c not in ("YTD", "Budget", "Variance")]
        assert self.GRID.loc["DIRECT", "YTD"] == pytest.approx(
            self.GRID.loc["DIRECT", months].sum())

    def test_whole_months_before_this_one_count_in_full(self):
        # 1000 (Apr) + 500 (May) + 3100 x 23/31 (Aug) = 3800
        assert self.GRID.loc["DIRECT", "Budget"] == pytest.approx(3800.0)

    def test_the_current_month_is_pro_rated_by_days_elapsed(self):
        only_august = self.BUD[self.BUD["month"] == pd.Timestamp("2026-08-01")]
        grid = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS,
                                          measure="revenue", to_date=True, bud=only_august)
        assert grid.loc["DIRECT", "Budget"] == pytest.approx(3100.0 * 23 / 31)

    def test_variance_is_actual_less_budget(self):
        row = self.GRID.loc["DIRECT"]
        assert row["Variance"] == pytest.approx(row["YTD"] - row["Budget"])

    def test_a_segment_with_no_budget_reads_zero(self):
        assert self.GRID.loc["MICE", "Budget"] == 0

    def test_the_total_row_sums_the_new_columns(self):
        for col in ("YTD", "Budget", "Variance"):
            assert self.GRID.loc["TOTAL", col] == pytest.approx(
                self.GRID.loc[["DIRECT", "OTA", "MICE"], col].sum())

    def test_rooms_use_the_rooms_budget_field(self):
        grid = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS,
                                          measure="rooms", to_date=True, bud=self.BUD)
        assert grid.loc["DIRECT", "Budget"] == pytest.approx(10 + 5 + 31 * 23 / 31)

    def test_the_actual_plus_otb_block_keeps_the_months_only(self):
        """Only the YTD blocks carry the comparison; Actual + OTB has no budget columns."""
        grid = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS,
                                          measure="revenue", bud=self.BUD)
        assert "Budget" not in grid.columns

    def test_no_budget_frame_leaves_the_grid_unchanged(self):
        grid = pickup.build_fiscal_months(AF, AS_OF, FY_START, SEGMENTS,
                                          measure="revenue", to_date=True)
        assert len(grid.columns) == 12


COMP_AF = af([
    ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
    ("2026-08-23", "2026-08-05", "COMP", 3, 0.0),
    ("2026-08-23", "2026-08-05", "HOUSEUSE", 2, 0.0),
    ("2026-08-23", "2026-08-05", "OTA", 4, 320.0),
])


class TestCompIsExcludedFromTheseBlocks:
    """These four blocks report sellable business, so the occupancy categories drop out."""

    def test_twelve_months_counts_only_the_reporting_segments(self):
        grid = pickup.build_twelve_months(COMP_AF, BUD, AS_OF, MONTH, measure="rooms",
                                          segments=SEGMENTS)
        assert grid.loc["Aug-2026", "OTB"] == 14      # 10 + 4, not 19

    def test_twelve_months_revenue_is_unaffected_by_the_zero_rated_rows(self):
        grid = pickup.build_twelve_months(COMP_AF, BUD, AS_OF, MONTH, measure="revenue",
                                          segments=SEGMENTS)
        assert grid.loc["Aug-2026", "OTB"] == pytest.approx(1320.0)

    def test_online_offline_splits_only_the_reporting_segments(self):
        oo = pickup.build_online_offline(COMP_AF, AS_OF, MONTH, segments=SEGMENTS)
        assert oo.loc["Aug-2026", "Online"] + oo.loc["Aug-2026", "Offline"] == \
            pytest.approx(1320.0)

    def test_the_fiscal_grids_already_exclude_them(self):
        """by_group reindexes to the reporting segments, so comp never enters."""
        grid = pickup.build_fiscal_months(COMP_AF, AS_OF, FY_START, SEGMENTS,
                                          measure="rooms")
        assert grid.loc["TOTAL", "Aug-2026"] == 14

    def test_the_ytd_grid_excludes_them_too(self):
        grid = pickup.build_fiscal_months(COMP_AF, AS_OF, FY_START, SEGMENTS,
                                          measure="rooms", to_date=True)
        assert grid.loc["TOTAL", "Aug-2026"] == 14


class TestExtrasExcludeOccupancyCategories:
    """The donuts and the two cards measure sellable business against budget."""

    WITH_COMP = af([
        ("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0),
        ("2026-08-23", "2026-08-05", "COMP", 3, 0.0),
        ("2026-08-23", "2026-08-05", "HOUSEUSE", 2, 0.0),
    ])
    EX = pickup.build_extras(WITH_COMP, AV, BUD, AS_OF, MONTH, SEGMENTS)

    def test_the_room_budget_donut_counts_only_sold_rooms(self):
        assert self.EX["rooms_pct"] == pytest.approx(10 / 12)

    def test_a_free_room_cannot_push_the_donut_over_budget(self):
        assert self.EX["rooms_pct"] < 1

    def test_the_revenue_donut_is_unchanged_by_zero_rated_rooms(self):
        assert self.EX["revenue_pct"] == pytest.approx(1000.0 / 1200.0)

    def test_the_shortfall_follows_the_corrected_percentage(self):
        assert self.EX["rooms_shortfall"] == pytest.approx(1 - 10 / 12)

    def test_rooms_available_to_sell_ignores_the_free_rooms(self):
        """A comp room in the future book must not reduce what is left to sell."""
        clean = af([("2026-08-23", "2026-08-05", "DIRECT", 10, 1000.0)])
        assert pickup.build_extras(self.WITH_COMP, AV, BUD, AS_OF, MONTH,
                                   SEGMENTS)["rooms_available"] ==             pickup.build_extras(clean, AV, BUD, AS_OF, MONTH, SEGMENTS)["rooms_available"]


class TestCapacityCards:
    """Group 1: the whole stock, then what it breaks down into."""

    # 31 days of: 100 stock, 2 dfs, 1 roos, 3 comp, 1 house-use.
    AV_MONTH = avail(
        [(f"2026-08-{d:02d}", 10, 3, 1, 2, 1, 100, 12) for d in range(1, 32)]
        + [(f"2025-08-{d:02d}", 9, 1, 1, 5, 0, 100, 11) for d in range(1, 32)])

    STOCK = pickup.stock_card(AV_MONTH, MONTH)
    CARDS = pickup.capacity_cards(AV_MONTH, MONTH)

    def test_the_stock_card_stands_on_its_own(self):
        assert [c["label"] for c in self.STOCK] == ["Total Stock"]

    def test_total_stock_sums_the_month(self):
        assert self.STOCK[0]["value"] == pytest.approx(3100.0)      # 31 x 100

    def test_the_breakdown_has_five_cards(self):
        assert [c["label"] for c in self.CARDS] == [
            "Total Rooms Available", "Total DFS", "Total ROOS",
            "Total Complimentary Room", "Total House Use Room"]

    def test_rooms_available_takes_out_every_blocked_room(self):
        # 31 x (100 - 2 dfs - 1 roos - 3 comp - 1 house-use) = 31 x 93
        assert self.CARDS[0]["value"] == pytest.approx(2883.0)

    def test_dfs_roos_comp_and_house_use_are_their_own_sums(self):
        assert self.CARDS[1]["value"] == pytest.approx(62.0)        # 31 x 2
        assert self.CARDS[2]["value"] == pytest.approx(31.0)        # 31 x 1
        assert self.CARDS[3]["value"] == pytest.approx(93.0)        # 31 x 3
        assert self.CARDS[4]["value"] == pytest.approx(31.0)        # 31 x 1

    def test_the_parts_add_back_up_to_the_stock(self):
        assert sum(c["value"] for c in self.CARDS) == pytest.approx(
            self.STOCK[0]["value"])

    def test_last_year_is_the_same_month_a_year_back(self):
        assert self.CARDS[1]["sub"] == pytest.approx(155.0)         # 31 x 5

    def test_every_card_carries_a_note(self):
        for card in self.STOCK + self.CARDS:
            assert card["note"]

    def test_an_empty_month_reads_zero(self):
        assert pickup.stock_card(AV.iloc[0:0], MONTH)[0]["value"] == 0
        assert [c["value"] for c in pickup.capacity_cards(AV.iloc[0:0], MONTH)] == \
            [0, 0, 0, 0, 0]

    def test_the_note_reaches_the_rendered_card(self):
        from dashboard.ui import tables
        html = tables.kpi_cards(self.STOCK)
        assert 'class="info"' in html and "Sum of rooms available" in html

    def test_a_card_with_no_note_renders_no_marker(self):
        from dashboard.ui import tables
        assert 'class="info"' not in tables.kpi_cards([{"label": "x", "value": 1.0}])


class TestRoomsAvailableToSell:
    """Read from availability: it already records what each day has sold or blocked."""

    # 10 stock a day, 2 already sold, 1 comp, 1 dfs - so 6 a day are still sellable.
    AV_MONTH = avail([(f"2026-08-{d:02d}", 2, 1, 0, 1, 0, 10, 0) for d in range(1, 32)])

    def test_inside_the_month_it_counts_only_the_days_still_to_come(self):
        ex = pickup.build_extras(af([]), self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["rooms_available"] == pytest.approx(6 * 8)      # 24 to 31 August

    def test_it_takes_out_sold_comp_house_use_dfs_and_roos(self):
        clear = avail([(f"2026-08-{d:02d}", 0, 0, 0, 0, 0, 10, 0) for d in range(1, 32)])
        assert pickup.build_extras(af([]), clear, BUD, AS_OF, MONTH,
                                   SEGMENTS)["rooms_available"] == pytest.approx(10 * 8)

    def test_another_month_counts_the_whole_month(self):
        sep = avail([(f"2026-09-{d:02d}", 2, 0, 0, 0, 0, 10, 0) for d in range(1, 31)])
        ex = pickup.build_extras(af([]), sep, BUD, AS_OF, date(2026, 9, 1), SEGMENTS)
        assert ex["rooms_available"] == pytest.approx(8 * 30)

    def test_a_month_with_no_stock_reads_zero(self):
        ex = pickup.build_extras(af([]), AV.iloc[0:0], BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["rooms_available"] == 0

    def test_the_booking_table_is_not_double_counted(self):
        """Availability already holds the sold rooms, so the book must not come off twice."""
        booked = af([("2026-08-23", "2026-08-25", "DIRECT", 12, 1200.0)])
        with_book = pickup.build_extras(booked, self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        without = pickup.build_extras(af([]), self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        assert with_book["rooms_available"] == without["rooms_available"]

    def test_minimum_arr_is_the_budget_gap_over_the_rooms_left(self):
        ex = pickup.build_extras(af([]), self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["min_arr"] == pytest.approx(1200.0 / ex["rooms_available"])

    def test_a_dash_once_budget_is_met(self):
        beat = af([("2026-08-23", "2026-08-05", "DIRECT", 20, 9000.0)])
        ex = pickup.build_extras(beat, self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["min_arr"] == "-"

    def test_a_dash_when_there_is_nothing_left_to_sell(self):
        full = avail([(f"2026-08-{d:02d}", 10, 0, 0, 0, 0, 10, 0) for d in range(1, 32)])
        ex = pickup.build_extras(af([]), full, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["rooms_available"] == 0
        assert ex["min_arr"] == "-"

    def test_it_is_never_a_negative_rate(self):
        over = avail([(f"2026-08-{d:02d}", 12, 0, 0, 0, 0, 10, 0) for d in range(1, 32)])
        ex = pickup.build_extras(af([]), over, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["rooms_available"] < 0
        assert ex["min_arr"] == "-"

    def test_a_real_requirement_is_always_above_zero(self):
        ex = pickup.build_extras(af([]), self.AV_MONTH, BUD, AS_OF, MONTH, SEGMENTS)
        assert ex["min_arr"] > 0


class TestOnlineOfflineSplitStaysWhole:
    """Both sides must be counted on the same basis, or the split breaks 100%."""

    MIXED = af([("2026-08-23", "2026-08-05", "OTA", 1, 1000.0),
                ("2026-08-23", "2026-08-06", "CRO", 1, 200.0),
                ("2026-08-23", "2026-08-07", "DIRECT", 1, 800.0)])

    def split(self, segs):
        return pickup.build_online_offline(self.MIXED, AS_OF, MONTH,
                                           segments=segs).loc["Aug-2026"]

    def test_a_channel_the_site_does_not_report_is_left_out(self):
        row = self.split(["OTA", "DIRECT"])
        assert row["Online"] == pytest.approx(1000.0)

    def test_offline_never_goes_negative(self):
        assert self.split(["OTA"])["Offline"] >= 0

    def test_online_never_passes_one_hundred_percent(self):
        assert self.split(["OTA"])["Online %"] <= 1.0

    def test_the_two_shares_always_add_to_one(self):
        for segs in (["OTA"], ["OTA", "CRO"], ["OTA", "CRO", "DIRECT"]):
            row = self.split(segs)
            assert row["Online %"] + row["Offline %"] == pytest.approx(1.0)

    def test_the_two_figures_add_to_the_month_total(self):
        row = self.split(["OTA", "CRO", "DIRECT"])
        assert row["Online"] + row["Offline"] == pytest.approx(2000.0)

    def test_a_site_with_no_online_channel_is_all_offline(self):
        row = self.split(["DIRECT"])
        assert row["Online"] == 0
        assert row["Offline %"] == pytest.approx(1.0)


class TestOnlineBarHasAnOutline:
    """Both fills are pale, so a small share needs an edge to be visible."""

    OO = pd.DataFrame({"Online": [31247.0], "Online %": [0.362],
                       "Offline": [55037.0], "Offline %": [0.638]},
                      index=["Sep-2026"])
    CSS = pickup.ONLINE_CSS

    def test_the_bar_segments_are_outlined(self):
        rule = self.CSS.split("td.split span {")[1].split("}")[0]
        assert "border:1px solid #1E2F45" in rule

    def test_the_outline_is_inside_the_width(self):
        """Without border-box the two edges would push the bar past 100%."""
        rule = self.CSS.split("td.split span {")[1].split("}")[0]
        assert "box-sizing:border-box" in rule

    def test_the_two_segments_share_one_middle_edge(self):
        assert "span + span { border-left:none; }" in self.CSS

    def test_the_row_still_renders_both_shares(self):
        body = pickup.online_rows(self.OO).split("<tbody>")[1]
        assert "36.20%" in body and "63.80%" in body


class TestOnlineSplitRefusesToDrawNonsense:
    """A bar can only be drawn when the two shares make a whole."""

    def frame(self, on, on_pct, off, off_pct):
        return pd.DataFrame({"Online": [on], "Online %": [on_pct],
                             "Offline": [off], "Offline %": [off_pct]},
                            index=["Sep-2026"])

    def body(self, frame):
        return pickup.online_rows(frame).split("<tbody>")[1]

    def test_a_sound_split_is_drawn(self):
        assert "split err" not in self.body(self.frame(600.0, 0.6, 400.0, 0.4))

    def test_a_share_over_one_hundred_shows_error(self):
        assert "Error" in self.body(self.frame(1200.0, 1.2, -200.0, -0.2))

    def test_a_negative_share_shows_error(self):
        assert "Error" in self.body(self.frame(1200.0, 1.2, -200.0, -0.2))

    def test_shares_that_miss_one_hundred_show_error(self):
        assert "Error" in self.body(self.frame(300.0, 0.3, 300.0, 0.3))

    def test_a_month_with_no_revenue_is_not_an_error(self):
        """Nothing booked is an empty month, not broken data."""
        assert "split err" not in self.body(self.frame(0.0, 0.0, 0.0, 0.0))

    def test_the_figures_are_still_shown_beside_the_error(self):
        body = self.body(self.frame(1200.0, 1.2, -200.0, -0.2))
        assert "1,200" in body and "-200" in body

    def test_the_guard_accepts_a_rounding_crumb(self):
        assert pickup.split_is_sound(0.3620001, 0.6379999)

    def test_the_guard_rejects_a_real_gap(self):
        assert not pickup.split_is_sound(0.30, 0.30)

    def test_the_guard_rejects_a_missing_share(self):
        assert not pickup.split_is_sound(float("nan"), 0.5)


class TestTheRevenueHeadingNamesTheRooms:
    """Every Revenue heading on this tab is accommodation revenue, so it says so."""

    SRC = pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")

    def test_the_overview_heading_is_room_revenue(self):
        assert pickup.HEADLINE_COLUMNS[0] == "Room Revenue"

    def test_the_overview_table_carries_that_heading(self):
        hl = pickup.build_headline(AF, AV, BUD, AS_OF, MONTH, SEGMENTS)
        assert "Room Revenue" in hl.columns and "Revenue" not in hl.columns

    def test_the_overview_heading_is_still_formatted_as_money(self):
        assert pickup._headline_formats()["Room Revenue"] == "money"

    def test_every_overview_heading_has_a_format(self):
        assert set(pickup._headline_formats()) == set(pickup.HEADLINE_COLUMNS)

    def test_the_market_segment_title_names_the_rooms(self):
        assert '"Room Revenue"), ("rooms", "Rooms Sold")' in self.SRC

    def test_the_twelve_month_title_names_the_rooms(self):
        head = self.SRC[:self.SRC.index("Overall 12 Months")]
        assert head.rsplit("for measure, title in ", 1)[1].startswith(
            '(("revenue", "Room Revenue"), ("rooms", "Room Sold"))')

    def test_no_bare_revenue_title_is_left_on_the_tab(self):
        assert '("revenue", "Revenue")' not in self.SRC


class TestEveryPickupRevenueLabelNamesTheRooms:
    SRC = pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")

    def test_the_online_offline_axis_names_the_rooms(self):
        assert '"Room Revenue (%)"' in self.SRC

    def test_the_budget_donut_names_the_rooms(self):
        assert '"(%) Room Revenue Budget Achieved"' in self.SRC

    def test_no_label_starts_with_a_bare_revenue(self):
        assert '"Revenue' not in self.SRC

    def test_the_fb_forecast_lines_keep_their_names(self):
        assert pickup.FB_FORECAST_LINES["Food"] == "Food Revenue"
