"""DOR report engine: row structure, actual lookups, budget rules, reconciliation."""

from datetime import date

import pandas as pd
import pytest

from dashboard.core import dor, site_config as sc

AS_OF = date(2026, 8, 10)      # day 10 of a 31-day month
FY = 4


def eod(rows):
    """(stay_date, major_segment, segment, net, tax, gross)"""
    return pd.DataFrame([
        {"stay_date": pd.Timestamp(d), "code": "X", "major_segment": maj, "segment": seg,
         "net": net, "tax": tax, "gross": gross}
        for d, maj, seg, net, tax, gross in rows
    ])


def avail(rows):
    cols = ["stay_date", "room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    out = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    out["stay_date"] = pd.to_datetime(out["stay_date"])
    return out


def budget(rows):
    return pd.DataFrame([
        {"month": pd.Timestamp(m), "eod_segment": seg, "monthly_budget_accom": a,
         "monthly_budget_rns": r, "monthly_budget": t} for m, seg, a, r, t in rows
    ])


CFG = sc.SiteConfig(site_id="X", country="UK", is_long_stay=False, show_vat=True,
                    _vat_accom=0.20, _vat_other=0.20)

EOD = eod([
    ("2026-08-10", "Room Revenues", "Rooms Charge", 1000.0, 200.0, 1200.0),
    ("2026-08-09", "Room Revenues", "Rooms Charge", 500.0, 100.0, 600.0),
    ("2026-07-15", "Room Revenues", "Rooms Charge", 300.0, 60.0, 360.0),
    ("2026-08-10", "Food Revenues", "Food (Breakfast)", 200.0, 40.0, 240.0),
    ("2026-08-10", "Miscellaneous Revenues", "Car Park", 50.0, 10.0, 60.0),
    ("2026-08-10", "Collections", "Cash", -900.0, 0.0, -1100.0),
    ("2026-08-10", "Tips & Service Charge", "Accrued Tips", 15.0, 0.0, 20.0),
])

AV = avail([
    ("2026-08-09", 40, 1, 2, 3, 1, 100, 55),
    ("2026-08-10", 50, 2, 1, 4, 2, 100, 70),
])

BUD = budget([
    ("2026-08-01", "DIRECT", 3100.0, 62.0, 3100.0),
    ("2026-08-01", "Room Available", 0.0, 0.0, 2790.0),
    ("2026-08-01", "No. Guests In-House", 0.0, 0.0, 1550.0),
    ("2026-08-01", "Car Park", 0.0, 0.0, 620.0),
    ("2026-07-01", "DIRECT", 3000.0, 60.0, 3000.0),
    ("2026-07-01", "Car Park", 0.0, 0.0, 600.0),
])


def build(**kw):
    return dor.build(EOD, AV, BUD, AS_OF, FY, CFG, **kw)


class TestStructure:
    def test_every_row_has_a_label_and_a_kind(self):
        for row in dor.ROWS:
            assert row.label
            assert row.kind in dor.KINDS

    def test_labels_are_unique_so_sum_references_are_unambiguous(self):
        labels = [r.label for r in dor.ROWS if r.kind != dor.SECTION]
        assert len(labels) == len(set(labels)), [l for l in labels if labels.count(l) > 1]

    def test_every_sum_reference_points_at_a_real_row(self):
        known = {r.label for r in dor.ROWS}
        for row in dor.ROWS:
            for ref in list(row.plus) + list(row.minus):
                assert ref in known, f"{row.label} references missing row {ref}"

    def test_every_ratio_reference_points_at_a_real_row(self):
        known = {r.label for r in dor.ROWS}
        for row in dor.ROWS:
            if row.kind != dor.RATIO:
                continue
            for ref in list(row.plus) + list(row.over):
                assert ref in known, f"{row.label} references missing row {ref}"

    def test_a_reference_never_points_forward(self):
        seen = set()
        for row in dor.ROWS:
            for ref in list(row.plus) + list(row.minus) + list(row.over):
                assert ref in seen, f"{row.label} references {ref} before it is computed"
            seen.add(row.label)

    def test_the_expected_section_headers_are_present(self):
        sections = [r.label for r in dor.ROWS if r.kind == dor.SECTION]
        for name in ("Room Revenues", "Food & Beverage Revenues", "Telephones",
                     "Business Centre", "Spa Revenues", "Collections (Gross)"):
            assert name in sections


class TestRoomStatistics:
    GRID = build()

    def test_rooms_occupied_reads_availability_for_the_as_of_date(self):
        assert self.GRID.loc["Rooms Occupied", ("Today", "Actual")] == 50

    def test_total_is_the_room_stock(self):
        assert self.GRID.loc["Total rooms", ("Today", "Actual")] == 100

    def test_out_of_order_is_dfs_plus_roos(self):
        assert self.GRID.loc["Out of Order (OOO)", ("Today", "Actual")] == 6

    def test_vacant_is_the_stock_less_everything_else(self):
        # 100 - 50 sold - 2 comp - 1 house-use - 6 OOO = 41
        assert self.GRID.loc["Vacant", ("Today", "Actual")] == 41

    def test_room_available_is_stock_less_out_of_order(self):
        assert self.GRID.loc["Room Available", ("Today", "Actual")] == 94

    def test_guests_in_house_reads_sleepers(self):
        assert self.GRID.loc["No. Guests In-House", ("Today", "Actual")] == 70

    def test_mtd_sums_from_the_first_of_the_month(self):
        assert self.GRID.loc["Rooms Occupied", ("MTD", "Actual")] == 90

    def test_ytd_sums_from_the_fiscal_year_start(self):
        # fiscal starts 1 Apr, so the July row counts too
        assert self.GRID.loc["Rooms Occupied", ("YTD", "Actual")] == 90


class TestRevenueLookups:
    GRID = build()

    def test_a_revenue_line_sums_net_for_its_segment(self):
        assert self.GRID.loc["Rooms Charge", ("Today", "Actual")] == pytest.approx(1000.0)

    def test_mtd_covers_the_month_to_the_as_of_date(self):
        assert self.GRID.loc["Rooms Charge", ("MTD", "Actual")] == pytest.approx(1500.0)

    def test_ytd_reaches_back_to_the_fiscal_year_start(self):
        assert self.GRID.loc["Rooms Charge", ("YTD", "Actual")] == pytest.approx(1800.0)

    def test_a_segment_with_no_transactions_is_zero(self):
        assert self.GRID.loc["Extra Bed", ("Today", "Actual")] == 0

    def test_collections_use_gross_not_net(self):
        assert self.GRID.loc["Cash", ("Today", "Actual")] == pytest.approx(-1100.0)

    def test_tips_use_gross_not_net(self):
        assert self.GRID.loc["Accrued Tips", ("Today", "Actual")] == pytest.approx(20.0)


class TestComputedTotals:
    GRID = build()

    def test_a_total_sums_its_member_rows(self):
        assert self.GRID.loc["Total Room Charge", ("Today", "Actual")] == pytest.approx(1000.0)

    def test_total_room_revenues_subtracts_the_discount_row(self):
        assert self.GRID.loc["Total Room Revenues", ("Today", "Actual")] == pytest.approx(1000.0)

    def test_sub_total_revenue_adds_the_department_totals(self):
        # rooms 1000 + food 200 + car park 50
        assert self.GRID.loc["Sub Total Revenue", ("Today", "Actual")] == pytest.approx(1250.0)

    def test_grand_total_adds_taxes_to_the_sub_total(self):
        g = self.GRID
        expected = (g.loc["Sub Total Revenue", ("Today", "Actual")]
                    + g.loc["Total Taxes & VAT", ("Today", "Actual")])
        assert g.loc["Grand Total Revenue (Inc. SVC & Tax)", ("Today", "Actual")] == pytest.approx(expected)


class TestTaxSplit:
    GRID = build()

    def test_room_tax_covers_the_room_major_segments(self):
        assert self.GRID.loc["Taxes & VAT (Rooms)", ("Today", "Actual")] == pytest.approx(200.0)

    def test_other_tax_covers_everything_else(self):
        assert self.GRID.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")] == pytest.approx(50.0)

    def test_the_two_add_up_to_the_total(self):
        assert self.GRID.loc["Total Taxes & VAT", ("Today", "Actual")] == pytest.approx(250.0)

    def test_the_room_major_segments_are_the_three_confirmed_ones(self):
        assert dor.ROOMS_MAJORS == ("Room Revenues", "Other Room Revenues", "Day Use Room")


class TestRatios:
    GRID = build()

    def test_arr_is_room_revenue_over_rooms_occupied(self):
        assert self.GRID.loc["ARR W/O Service Charge", ("Today", "Actual")] == pytest.approx(20.0)

    def test_arr_with_service_charge_adds_the_room_service_charge(self):
        g = self.GRID
        rev = g.loc["Total Room Revenues", ("Today", "Actual")]
        svc = g.loc["Service Charge (Rooms)", ("Today", "Actual")]
        assert g.loc["ARR With Service Charge", ("Today", "Actual")] == pytest.approx((rev + svc) / 50)

    def test_a_ratio_with_a_zero_denominator_is_zero(self):
        empty = dor.build(EOD.iloc[0:0], AV.iloc[0:0], BUD, AS_OF, FY, CFG)
        assert empty.loc["ARR W/O Service Charge", ("Today", "Actual")] == 0


class TestBudget:
    GRID = build()

    def test_rooms_occupied_budget_is_the_room_nights_budget_over_the_month(self):
        # 62 room nights / 31 days
        assert self.GRID.loc["Rooms Occupied", ("Today", "Budget")] == pytest.approx(2.0)

    def test_total_rooms_budget_reads_the_room_available_line(self):
        assert self.GRID.loc["Total rooms", ("Today", "Budget")] == pytest.approx(90.0)

    def test_rooms_charge_budget_uses_the_whole_accommodation_budget(self):
        assert self.GRID.loc["Rooms Charge", ("Today", "Budget")] == pytest.approx(100.0)

    def test_a_line_matched_by_name_uses_its_own_budget_row(self):
        assert self.GRID.loc["Car Park", ("Today", "Budget")] == pytest.approx(20.0)

    def test_a_line_with_no_budget_row_is_blank_not_zero(self):
        assert pd.isna(self.GRID.loc["Extra Bed", ("Today", "Budget")])

    def test_comp_and_house_use_have_no_budget(self):
        assert pd.isna(self.GRID.loc["Complimentary", ("Today", "Budget")])
        assert pd.isna(self.GRID.loc["House-use", ("Today", "Budget")])

    def test_collections_have_no_budget(self):
        assert pd.isna(self.GRID.loc["Cash", ("Today", "Budget")])

    def test_mtd_budget_is_the_daily_rate_times_days_elapsed(self):
        assert self.GRID.loc["Car Park", ("MTD", "Budget")] == pytest.approx(200.0)

    def test_ytd_budget_adds_the_earlier_months_in_full(self):
        # MTD 200 + July's full 600
        assert self.GRID.loc["Car Park", ("YTD", "Budget")] == pytest.approx(800.0)

    def test_a_blank_budget_stays_blank_across_all_three_periods(self):
        for period in ("Today", "MTD", "YTD"):
            assert pd.isna(self.GRID.loc["Extra Bed", (period, "Budget")])

    def test_room_tax_budget_is_the_room_revenue_budget_times_the_vat_rate(self):
        g = self.GRID
        expected = g.loc["Total Room Revenues", ("Today", "Budget")] * 0.20
        assert g.loc["Taxes & VAT (Rooms)", ("Today", "Budget")] == pytest.approx(expected)

    def test_show_vat_off_removes_the_tax_budget(self):
        cfg = sc.SiteConfig(site_id="X", country="UK", show_vat=False,
                            _vat_accom=0.20, _vat_other=0.20)
        grid = dor.build(EOD, AV, BUD, AS_OF, FY, cfg)
        assert grid.loc["Taxes & VAT (Rooms)", ("Today", "Budget")] == pytest.approx(0.0)


class TestVariance:
    GRID = build()

    def test_variance_is_actual_less_budget(self):
        g = self.GRID
        expected = (g.loc["Car Park", ("Today", "Actual")]
                    - g.loc["Car Park", ("Today", "Budget")])
        assert g.loc["Car Park", ("Today", "Variance")] == pytest.approx(expected)

    def test_variance_is_blank_where_there_is_no_budget(self):
        assert pd.isna(self.GRID.loc["Extra Bed", ("Today", "Variance")])


class TestInputRow:
    def test_changes_in_advance_deposit_defaults_to_zero(self):
        assert build().loc["Changes in Advance Deposit", ("Today", "Actual")] == 0

    def test_a_supplied_value_is_used(self):
        grid = build(advance_deposit={"Today": 250.0})
        assert grid.loc["Changes in Advance Deposit", ("Today", "Actual")] == pytest.approx(250.0)

    def test_it_feeds_the_guest_ledger_line(self):
        grid = build(advance_deposit={"Today": 250.0})
        posting = grid.loc["Changes in Posting Journal", ("Today", "Actual")]
        assert grid.loc["Changes in Guest Ledger", ("Today", "Actual")] == pytest.approx(posting + 250.0)


class TestReconciliation:
    def test_nothing_is_unaccounted_for_when_every_segment_maps(self):
        assert dor.unaccounted(EOD, AS_OF, FY) == []

    def test_a_segment_no_row_displays_is_reported(self):
        stray = pd.concat([EOD, eod([
            ("2026-08-10", "Telephone Revenues", "Telephone Revenue", 75.0, 15.0, 90.0),
        ])], ignore_index=True)
        got = dor.unaccounted(stray, AS_OF, FY)
        assert len(got) == 1
        assert got[0]["segment"] == "Telephone Revenue"
        assert got[0]["net"] == pytest.approx(75.0)

    def test_a_stray_segment_with_no_money_is_not_reported(self):
        stray = pd.concat([EOD, eod([
            ("2026-08-10", "Telephone Revenues", "Telephone Revenue", 0.0, 0.0, 0.0),
        ])], ignore_index=True)
        assert dor.unaccounted(stray, AS_OF, FY) == []

    def test_an_unmapped_segment_is_reported(self):
        stray = pd.concat([EOD, eod([
            ("2026-08-10", None, None, 12.0, 0.0, 12.0),
        ])], ignore_index=True)
        got = dor.unaccounted(stray, AS_OF, FY)
        assert any(g["net"] == pytest.approx(12.0) for g in got)


class TestSummary:
    def test_the_department_roll_up_covers_the_expected_lines(self):
        summary = dor.build_summary(build())
        for label in ("Total Room Revenue", "Total F&B Revenue", "Grand Total Revenue"):
            assert label in summary.index

    def test_total_room_revenue_matches_the_detail(self):
        grid = build()
        summary = dor.build_summary(grid)
        assert summary.loc["Total Room Revenue", ("Today", "Actual")] == pytest.approx(
            grid.loc["Total Room Revenues", ("Today", "Actual")])


class TestDisplayOrder:
    """ARR must compute after Total Room Revenues but display just after the room stats."""

    def test_arr_appears_directly_after_the_room_statistics(self):
        order = dor.DISPLAY_ORDER
        assert order.index("ARR W/O Service Charge") == order.index("No. Guests In-House") + 1
        assert order.index("ARR With Service Charge") == order.index("ARR W/O Service Charge") + 1

    def test_arr_displays_before_the_room_revenues_section(self):
        order = dor.DISPLAY_ORDER
        assert order.index("ARR With Service Charge") < order.index("Room Revenues")

    def test_the_section_header_matches_the_eod_major_segment_name(self):
        # eod_segment.major_segment is "Room Revenues", so the header must match
        assert "Room Revenues" in dor.DISPLAY_ORDER
        assert "Rooms Revenue" not in dor.DISPLAY_ORDER

    def test_vacant_displays_between_complimentary_and_house_use(self):
        order = dor.DISPLAY_ORDER
        assert order.index("Vacant") == order.index("Complimentary") + 1
        assert order.index("House-use") == order.index("Vacant") + 1

    def test_room_available_displays_after_house_use(self):
        order = dor.DISPLAY_ORDER
        assert order.index("Room Available") == order.index("House-use") + 1

    def test_vacant_computes_after_total_rooms(self):
        compute = [r.label for r in dor.ROWS]
        assert compute.index("Vacant") > compute.index("Total rooms")

    def test_arr_still_computes_after_total_room_revenues(self):
        compute = [r.label for r in dor.ROWS]
        assert compute.index("ARR W/O Service Charge") > compute.index("Total Room Revenues")

    def test_display_order_holds_every_row_exactly_once(self):
        assert sorted(dor.DISPLAY_ORDER) == sorted(r.label for r in dor.ROWS)

    def test_the_grid_is_returned_in_display_order(self):
        assert list(build().index) == dor.DISPLAY_ORDER

    def test_day_use_average_rate_sits_in_the_day_use_section(self):
        order = dor.DISPLAY_ORDER
        assert order.index("Avg. Day Use Rate") > order.index("Day Use Rooms")

    def test_arr_with_day_use_follows_the_day_use_block(self):
        order = dor.DISPLAY_ORDER
        assert order.index("ARR With Day Use") > order.index("Avg. Day Use Rate")


class TestTaxSplitExcludesNonRevenue:
    """Collections and Tips are not revenue, so their tax must not land in the F&B split."""

    WITH_LEDGER = eod([
        ("2026-08-10", "Room Revenues", "Rooms Charge", 1000.0, 200.0, 1200.0),
        ("2026-08-10", "Food Revenues", "Food (Breakfast)", 500.0, 100.0, 600.0),
        ("2026-08-10", "Collections", "Cash", -1400.0, -280.0, -1680.0),
        ("2026-08-10", "Tips & Service Charge", "Accrued Tips", 20.0, -5.0, 15.0),
    ])

    def test_other_tax_ignores_collections(self):
        grid = dor.build(self.WITH_LEDGER, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")] == pytest.approx(100.0)

    def test_other_tax_is_not_negative_when_collections_dominate(self):
        grid = dor.build(self.WITH_LEDGER, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")] > 0

    def test_room_tax_is_unaffected(self):
        grid = dor.build(self.WITH_LEDGER, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Taxes & VAT (Rooms)", ("Today", "Actual")] == pytest.approx(200.0)

    def test_the_non_revenue_majors_are_named_explicitly(self):
        assert "Collections" in dor.NON_REVENUE_MAJORS
        assert "Tips & Service Charge" in dor.NON_REVENUE_MAJORS


class TestSegmentWhitespace:
    """eod_segment config carries labels with stray spaces; matching must not care."""

    PADDED = eod([
        ("2026-08-10", "Other Income", "Miscellaneous Others ", 1295.27, 0.0, 1554.32),
        ("2026-08-10", "Miscellaneous Revenues", " Car Park", 50.0, 10.0, 60.0),
    ])

    def test_a_trailing_space_still_matches_its_row(self):
        grid = dor.build(self.PADDED, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Miscellaneous Others", ("Today", "Actual")] == pytest.approx(1295.27)

    def test_a_leading_space_still_matches_its_row(self):
        grid = dor.build(self.PADDED, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Car Park", ("Today", "Actual")] == pytest.approx(50.0)

    def test_such_rows_are_not_reported_as_unaccounted_for(self):
        assert dor.unaccounted(self.PADDED, AS_OF, FY) == []

    def test_the_padded_value_reaches_the_department_total(self):
        grid = dor.build(self.PADDED, AV, BUD, AS_OF, FY, CFG)
        assert grid.loc["Total Other Revenues", ("Today", "Actual")] == pytest.approx(1295.27)


class TestRatioRowsHaveABudget:
    """Workbook E14 = E37/E5: ARR has a budget, derived from the budget numerator
    and denominator, not left blank."""

    GRID = build()

    def test_arr_budget_is_budget_revenue_over_budget_rooms(self):
        g = self.GRID
        rev = g.loc["Total Room Revenues", ("Today", "Budget")]
        rooms = g.loc["Rooms Occupied", ("Today", "Budget")]
        assert g.loc["ARR W/O Service Charge", ("Today", "Budget")] == pytest.approx(rev / rooms)

    def test_arr_with_service_charge_adds_the_service_charge_budget(self):
        g = self.GRID
        rev = g.loc["Total Room Revenues", ("Today", "Budget")]
        svc = g.loc["Service Charge (Rooms)", ("Today", "Budget")] or 0
        rooms = g.loc["Rooms Occupied", ("Today", "Budget")]
        assert g.loc["ARR With Service Charge", ("Today", "Budget")] == pytest.approx(
            (rev + svc) / rooms)

    def test_arr_gross_includes_the_tax_budget(self):
        g = self.GRID
        parts = sum(g.loc[r, ("Today", "Budget")] or 0 for r in
                    ("Total Room Revenues", "Taxes & VAT (Rooms)", "Service Charge (Rooms)"))
        rooms = g.loc["Rooms Occupied", ("Today", "Budget")]
        assert g.loc["ARR Gross (With SVC & Tax)", ("Today", "Budget")] == pytest.approx(
            parts / rooms)

    def test_it_holds_for_every_period(self):
        for period in ("Today", "MTD", "YTD"):
            assert pd.notna(self.GRID.loc["ARR W/O Service Charge", (period, "Budget")])

    def test_a_ratio_with_no_denominator_budget_is_zero_not_an_error(self):
        thin = budget([("2026-08-01", "Car Park", 0.0, 0.0, 620.0)])
        grid = dor.build(EOD, AV, thin, AS_OF, FY, CFG)
        assert grid.loc["ARR W/O Service Charge", ("Today", "Budget")] == 0

    def test_the_arr_variance_follows(self):
        g = self.GRID
        expected = (g.loc["ARR W/O Service Charge", ("Today", "Actual")]
                    - g.loc["ARR W/O Service Charge", ("Today", "Budget")])
        assert g.loc["ARR W/O Service Charge", ("Today", "Variance")] == pytest.approx(expected)


class TestLedgerRowsHaveNoBudget:
    """The ledger reconciliation rows are movements, not budgeted lines. The workbook
    hard-codes 0; per the blank-where-no-budget rule they read blank."""

    GRID = build()

    def test_changes_in_posting_journal_has_no_budget(self):
        assert pd.isna(self.GRID.loc["Changes in Posting Journal", ("Today", "Budget")])

    def test_changes_in_guest_ledger_has_no_budget(self):
        assert pd.isna(self.GRID.loc["Changes in Guest Ledger", ("YTD", "Budget")])

    def test_net_movement_has_no_budget(self):
        assert pd.isna(self.GRID.loc["Net Movement", ("MTD", "Budget")])

    def test_total_collections_has_no_budget(self):
        assert pd.isna(self.GRID.loc["Total Collections", ("YTD", "Budget")])

    def test_they_do_not_inherit_the_revenue_budget(self):
        g = self.GRID
        grand = g.loc["Grand Total Revenue (Inc. SVC & Tax)", ("YTD", "Budget")]
        assert pd.notna(grand) and grand > 0
        assert pd.isna(g.loc["Changes in Posting Journal", ("YTD", "Budget")])

    def test_their_variance_is_blank_too(self):
        for label in ("Changes in Posting Journal", "Changes in Guest Ledger", "Net Movement"):
            assert pd.isna(self.GRID.loc[label, ("Today", "Variance")])

    def test_their_actuals_are_still_computed(self):
        assert self.GRID.loc["Changes in Posting Journal", ("Today", "Actual")] != 0


class TestMissingBudgetAsZero:
    """DOR Detail asks for 0 rather than blank, so a variance can always be computed.
    The engine keeps the distinction; the caller chooses."""

    ZEROED = dor.build(EOD, AV, BUD, AS_OF, FY, CFG, missing_budget_as_zero=True)

    def test_a_line_with_no_budget_row_reads_zero(self):
        assert self.ZEROED.loc["Extra Bed", ("Today", "Budget")] == 0

    def test_its_variance_is_then_the_actual(self):
        g = self.ZEROED
        assert g.loc["Extra Bed", ("Today", "Variance")] == pytest.approx(
            g.loc["Extra Bed", ("Today", "Actual")])

    def test_ledger_rows_read_zero_too(self):
        assert self.ZEROED.loc["Total Collections", ("YTD", "Budget")] == 0

    def test_a_ledger_variance_becomes_its_actual(self):
        g = self.ZEROED
        assert g.loc["Total Collections", ("YTD", "Variance")] == pytest.approx(
            g.loc["Total Collections", ("YTD", "Actual")])

    def test_real_budgets_are_untouched(self):
        assert self.ZEROED.loc["Car Park", ("Today", "Budget")] == pytest.approx(20.0)

    def test_the_default_still_leaves_them_blank(self):
        assert pd.isna(build().loc["Extra Bed", ("Today", "Budget")])

    def test_no_data_row_is_blank_when_zeroed(self):
        sections = set(self.ZEROED.attrs["sections"])
        data = self.ZEROED[[l not in sections for l in self.ZEROED.index]]
        cols = [(p, m) for p in dor.PERIODS for m in ("Budget", "Variance")]
        assert not data[cols].isna().any().any()

    def test_section_headers_stay_blank_so_they_never_read_none(self):
        sections = self.ZEROED.attrs["sections"]
        assert sections
        assert self.ZEROED.loc[sections].isna().all().all()

    def test_actuals_are_unaffected_by_the_option(self):
        plain = build()
        for label in ("Rooms Charge", "Total Room Revenues", "Cash"):
            assert self.ZEROED.loc[label, ("YTD", "Actual")] == pytest.approx(
                plain.loc[label, ("YTD", "Actual")])


class TestVatSwitchedOff:
    """Unticking Show VAT means no tax anywhere, not a hidden row that still counts."""

    ON = sc.SiteConfig(site_id="X", country="UK", is_long_stay=False, show_vat=True,
                       _vat_accom=0.20, _vat_other=0.20)
    OFF = sc.SiteConfig(site_id="X", country="UK", is_long_stay=False, show_vat=False,
                        _vat_accom=0.20, _vat_other=0.20)

    def grid(self, cfg):
        return dor.build(EOD, AV, BUD, AS_OF, FY, cfg)

    def test_with_vat_on_the_actual_tax_is_real(self):
        got = self.grid(self.ON)
        assert got.loc["Total Taxes & VAT", ("Today", "Actual")] != 0

    def test_with_vat_off_the_actual_tax_is_zero(self):
        got = self.grid(self.OFF)
        assert got.loc["Total Taxes & VAT", ("Today", "Actual")] == 0

    def test_with_vat_off_the_budget_tax_is_zero(self):
        got = self.grid(self.OFF)
        assert got.loc["Total Taxes & VAT", ("Today", "Budget")] == 0

    def test_the_grand_total_then_equals_sub_total(self):
        got = self.grid(self.OFF)
        for period in dor.PERIODS:
            for measure in ("Actual", "Budget"):
                assert got.loc["Grand Total Revenue (Inc. SVC & Tax)", (period, measure)]                     == got.loc["Sub Total Revenue", (period, measure)]

    def test_with_vat_on_the_grand_total_is_larger(self):
        got = self.grid(self.ON)
        assert got.loc["Grand Total Revenue (Inc. SVC & Tax)", ("Today", "Actual")] >             got.loc["Sub Total Revenue", ("Today", "Actual")]


class TestSpaDepositSection:
    """A gross block of its own, sitting under Collections."""

    # gross is what this block reports, so net and tax do not matter here
    SPA_EOD = eod([
        ("2026-08-10", "Spa Deposit", "Future Payment Deposit", 150.0, 0.0, 150.0),
        ("2026-08-10", "Spa Deposit", "Gift Voucher Purchase", 90.0, 0.0, 90.0),
        ("2026-08-10", "Spa Deposit", "Spa Deposit Redeemed", -40.0, 0.0, -40.0),
    ])
    GRID = dor.build(SPA_EOD, AV, BUD, AS_OF, FY, CFG)

    def test_the_four_lines_are_listed(self):
        assert dor.SPA_DEPOSIT == ["Future Payment Deposit", "Gift Voucher Purchase",
                                   "Spa Deposit Redeemed", "Spa Gift Voucher Redeemed"]

    def test_it_is_its_own_section(self):
        sections = [r.label for r in dor.ROWS if r.kind == dor.SECTION]
        assert "Spa Deposit (Gross)" in sections

    def test_it_follows_the_collections_block(self):
        order = dor.DISPLAY_ORDER
        assert order.index("Total Collections") < order.index("Spa Deposit (Gross)")

    def test_its_lines_come_after_its_heading(self):
        order = dor.DISPLAY_ORDER
        for line in dor.SPA_DEPOSIT:
            assert order.index("Spa Deposit (Gross)") < order.index(line)
            assert order.index(line) < order.index("Total Spa Deposit")

    def test_a_posting_reaches_its_line(self):
        assert self.GRID.loc["Future Payment Deposit", ("Today", "Actual")] ==             pytest.approx(150.0)

    def test_the_total_adds_the_four_lines(self):
        assert self.GRID.loc["Total Spa Deposit", ("Today", "Actual")] ==             pytest.approx(200.0)

    def test_a_line_with_no_posting_reads_zero(self):
        assert self.GRID.loc["Spa Gift Voucher Redeemed", ("Today", "Actual")] == 0

    def test_it_has_no_budget(self):
        assert "Total Spa Deposit" in dor.NO_BUDGET_ROWS

    def test_it_does_not_change_the_collections_total(self):
        assert self.GRID.loc["Total Collections", ("Today", "Actual")] == 0

    def test_it_stays_out_of_net_movement(self):
        """Adding spa deposits to the same ledger must not move Net Movement."""
        both = pd.concat([EOD, self.SPA_EOD], ignore_index=True)
        with_spa = dor.build(both, AV, BUD, AS_OF, FY, CFG)
        without = dor.build(EOD, AV, BUD, AS_OF, FY, CFG)
        assert with_spa.loc["Net Movement", ("Today", "Actual")] ==             pytest.approx(without.loc["Net Movement", ("Today", "Actual")])

    def test_but_the_spa_lines_still_show_on_that_grid(self):
        both = pd.concat([EOD, self.SPA_EOD], ignore_index=True)
        with_spa = dor.build(both, AV, BUD, AS_OF, FY, CFG)
        assert with_spa.loc["Total Spa Deposit", ("Today", "Actual")] ==             pytest.approx(200.0)


class TestOtherFbRevenueOnTheSummary:
    """Food plus Beverage never reached Total F&B; the Other F&B part was invisible."""

    FB_EOD = eod([
        ("2026-08-10", "Food Revenues", "Food (Breakfast)", 500.0, 0.0, 500.0),
        ("2026-08-10", "Beverage Revenues", "Beverage (Dinner)", 300.0, 0.0, 300.0),
        ("2026-08-10", "Other F&B Revenues", "Room Service & Minibar", 120.0, 0.0, 120.0),
        ("2026-08-10", "Other F&B Revenues", "Room Hire", 80.0, 0.0, 80.0),
    ])
    GRID = dor.build(FB_EOD, AV, BUD, AS_OF, FY, CFG)
    SUMMARY = dor.build_summary(GRID)

    def test_the_summary_has_the_row(self):
        assert "Other F&B Revenue" in self.SUMMARY.index

    def test_it_carries_a_figure(self):
        assert self.SUMMARY.loc["Other F&B Revenue", ("Today", "Actual")] ==             pytest.approx(200.0)

    def test_it_sits_between_beverage_and_the_total(self):
        rows = list(self.SUMMARY.index)
        assert rows.index("Beverage Revenues") < rows.index("Other F&B Revenue")
        assert rows.index("Other F&B Revenue") < rows.index("Total F&B Revenue")

    def test_the_three_lines_now_add_to_the_total(self):
        col = ("Today", "Actual")
        parts = self.SUMMARY.loc[["Food Revenues", "Beverage Revenues",
                                 "Other F&B Revenue"], col].sum()
        assert self.SUMMARY.loc["Total F&B Revenue", col] == pytest.approx(parts)

    def test_the_detail_gained_the_matching_total(self):
        assert "Total Other F&B Revenues" in self.GRID.index

    def test_that_total_covers_every_other_fb_line(self):
        col = ("Today", "Actual")
        lines = sum(self.GRID.loc[x, col] for x in dor.OTHER_FB if x in self.GRID.index)
        assert self.GRID.loc["Total Other F&B Revenues", col] == pytest.approx(lines)

    def test_the_fb_total_is_unchanged_by_the_new_row(self):
        assert self.GRID.loc["Total F&B Revenues", ("Today", "Actual")] ==             pytest.approx(1000.0)


class TestSpaDepositTaxStaysOut:
    """A deposit is not revenue, so its tax never joins the two VAT lines."""

    MIXED = eod([
        ("2026-08-10", "Food Revenues", "Food (Breakfast)", 500.0, 100.0, 600.0),
        ("2026-08-10", "Spa Deposit", "Future Payment Deposit", 300.0, 60.0, 360.0),
    ])
    GRID = dor.build(MIXED, AV, BUD, AS_OF, FY, CFG)

    def test_spa_deposit_is_listed_as_non_revenue(self):
        assert "Spa Deposit" in dor.NON_REVENUE_MAJORS

    def test_the_other_vat_line_counts_only_revenue_tax(self):
        assert self.GRID.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")] ==             pytest.approx(100.0)

    def test_the_deposit_tax_is_not_in_the_rooms_vat_line_either(self):
        assert self.GRID.loc["Taxes & VAT (Rooms)", ("Today", "Actual")] == 0

    def test_the_deposit_keeps_its_gross_in_its_own_section(self):
        assert self.GRID.loc["Total Spa Deposit", ("Today", "Actual")] ==             pytest.approx(360.0)

    def test_adding_a_deposit_does_not_move_the_vat_line(self):
        without = dor.build(
            eod([("2026-08-10", "Food Revenues", "Food (Breakfast)",
                  500.0, 100.0, 600.0)]), AV, BUD, AS_OF, FY, CFG)
        assert self.GRID.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")] ==             pytest.approx(without.loc["Taxes & VAT (F&B & Others)", ("Today", "Actual")])

    def test_collections_and_tips_are_still_excluded(self):
        for major in ("Collections", "Tips & Service Charge"):
            assert major in dor.NON_REVENUE_MAJORS


class TestGrandTotalCarriesServiceChargeNotTips:
    """Service charge is earned revenue; tips are collected for staff."""

    LEDGER = eod([
        ("2026-08-10", "Food Revenues", "Food (Breakfast)", 500.0, 100.0, 600.0),
        ("2026-08-10", "Tips & Service Charge", "Accrued Tips", 70.0, 0.0, 70.0),
        ("2026-08-10", "Tips & Service Charge", "Service Charge (Others)",
         30.0, 0.0, 30.0),
    ])
    GRID = dor.build(LEDGER, AV, BUD, AS_OF, FY, CFG)

    def value(self, row):
        return float(self.GRID.loc[row, ("Today", "Actual")])

    def test_it_is_sub_total_plus_tax_plus_service_charge(self):
        assert self.value("Grand Total Revenue (Inc. SVC & Tax)") == pytest.approx(
            self.value("Sub Total Revenue") + self.value("Total Taxes & VAT")
            + self.value("Service Charge (Rooms)")
            + self.value("Service Charge (Others)"))

    def test_service_charge_reaches_it(self):
        assert self.value("Service Charge (Others)") == pytest.approx(30.0)
        assert self.value("Grand Total Revenue (Inc. SVC & Tax)") == pytest.approx(630.0)

    def test_tips_do_not_reach_it(self):
        no_tips = dor.build(
            eod([("2026-08-10", "Food Revenues", "Food (Breakfast)", 500.0, 100.0, 600.0),
                 ("2026-08-10", "Tips & Service Charge", "Service Charge (Others)",
                  30.0, 0.0, 30.0)]), AV, BUD, AS_OF, FY, CFG)
        assert self.value("Grand Total Revenue (Inc. SVC & Tax)") == pytest.approx(
            no_tips.loc["Grand Total Revenue (Inc. SVC & Tax)", ("Today", "Actual")])

    def test_the_tips_line_still_reports_them(self):
        assert self.value("Total Tips & Service Charge") == pytest.approx(100.0)

    def test_the_label_matches_what_it_contains(self):
        labels = [r.label for r in dor.ROWS]
        assert "Grand Total Revenue (Inc. SVC & Tax)" in labels
