"""dashboard/core periods and site_config, and the as_of picker."""

from datetime import date
import pytest
import pandas as pd

from dashboard.core import periods
from dashboard.core import site_config as sc
from dashboard.ui import filters


# ---- dashboard_periods ----
# Dashboard date maths: fiscal boundaries, MTD/YTD ranges, ST-LY, dropdown options.

FY_APR = 4


class TestFiscalYearStart:
    def test_month_at_or_after_fy_start_uses_current_calendar_year(self):
        assert periods.fiscal_year_start(date(2026, 8, 23), FY_APR) == date(2026, 4, 1)

    def test_month_before_fy_start_uses_previous_calendar_year(self):
        assert periods.fiscal_year_start(date(2026, 2, 15), FY_APR) == date(2025, 4, 1)

    def test_fy_start_month_itself_is_inclusive(self):
        assert periods.fiscal_year_start(date(2026, 4, 1), FY_APR) == date(2026, 4, 1)

    def test_january_fiscal_year_is_the_calendar_year(self):
        assert periods.fiscal_year_start(date(2026, 8, 23), 1) == date(2026, 1, 1)


class TestLastFiscalYearStart:
    def test_is_exactly_one_year_before_this_fiscal(self):
        assert periods.last_fiscal_year_start(date(2026, 8, 23), FY_APR) == date(2025, 4, 1)


class TestMonthBounds:
    def test_returns_first_and_last_day_of_the_month(self):
        assert periods.month_bounds(date(2026, 8, 1)) == (date(2026, 8, 1), date(2026, 8, 31))

    def test_uses_the_month_of_any_day_given_not_just_the_first(self):
        assert periods.month_bounds(date(2026, 8, 23)) == (date(2026, 8, 1), date(2026, 8, 31))

    def test_handles_february_in_a_leap_year(self):
        assert periods.month_bounds(date(2024, 2, 10)) == (date(2024, 2, 1), date(2024, 2, 29))

    def test_handles_february_in_a_non_leap_year(self):
        assert periods.month_bounds(date(2026, 2, 10)) == (date(2026, 2, 1), date(2026, 2, 28))


class TestDaysInMonth:
    def test_counts_days_in_the_month_of_the_given_date(self):
        assert periods.days_in_month(date(2026, 8, 23)) == 31
        assert periods.days_in_month(date(2026, 2, 1)) == 28


class TestMtdRange:
    def test_runs_from_the_first_of_the_month_to_the_as_of_date(self):
        assert periods.mtd_range(date(2026, 8, 23)) == (date(2026, 8, 1), date(2026, 8, 23))

    def test_on_the_first_of_the_month_is_a_single_day(self):
        assert periods.mtd_range(date(2026, 8, 1)) == (date(2026, 8, 1), date(2026, 8, 1))


class TestYtdRange:
    def test_runs_from_the_fiscal_year_start_to_the_as_of_date(self):
        assert periods.ytd_range(date(2026, 8, 23), FY_APR) == (date(2026, 4, 1), date(2026, 8, 23))

    def test_before_the_fiscal_start_month_reaches_back_to_last_calendar_year(self):
        assert periods.ytd_range(date(2026, 2, 15), FY_APR) == (date(2025, 4, 1), date(2026, 2, 15))


class TestSameTimeLastYear:
    def test_shifts_back_one_year_keeping_month_and_day(self):
        assert periods.same_time_last_year(date(2026, 8, 23)) == date(2025, 8, 23)

    def test_leap_day_rolls_to_first_of_march_matching_excel_DATE(self):
        # Excel DATE(2023,2,29) overflows to 2023-03-01. Kept for workbook parity.
        assert periods.same_time_last_year(date(2024, 2, 29)) == date(2023, 3, 1)

    def test_leap_day_target_year_keeps_the_leap_day(self):
        assert periods.same_time_last_year(date(2025, 2, 28)) == date(2024, 2, 28)


class TestLastYearMonth:
    def test_shifts_a_month_start_back_one_year(self):
        assert periods.last_year_month(date(2026, 8, 1)) == date(2025, 8, 1)

    def test_normalises_to_the_first_of_the_month(self):
        assert periods.last_year_month(date(2026, 8, 23)) == date(2025, 8, 1)


class TestMonthOptions:
    def test_returns_twelve_consecutive_month_starts_beginning_at_this_month(self):
        opts = periods.month_options(date(2026, 8, 1))
        assert len(opts) == 12
        assert opts[0] == date(2026, 8, 1)
        assert opts[-1] == date(2027, 7, 1)

    def test_crosses_the_year_boundary_correctly(self):
        opts = periods.month_options(date(2026, 8, 1))
        assert date(2027, 1, 1) in opts

    def test_count_is_configurable(self):
        assert len(periods.month_options(date(2026, 8, 1), n=3)) == 3


class TestAsOfOptions:
    def test_runs_from_the_month_start_to_the_as_of_date_inclusive(self):
        opts = periods.as_of_options(date(2026, 8, 1), date(2026, 8, 5))
        assert opts == [date(2026, 8, d) for d in range(1, 6)]

    def test_a_single_day_month_start_equal_to_as_of_yields_one_option(self):
        assert periods.as_of_options(date(2026, 8, 1), date(2026, 8, 1)) == [date(2026, 8, 1)]

    def test_as_of_before_month_start_yields_no_options(self):
        assert periods.as_of_options(date(2026, 8, 1), date(2026, 7, 31)) == []


class TestPeriodKey:
    """Grouping keys for the Production tabs."""

    def test_monthly_key_is_the_month_start(self):
        assert periods.period_start(date(2026, 8, 23), "monthly") == date(2026, 8, 1)

    def test_weekly_key_is_the_monday_of_that_iso_week(self):
        # 2026-08-23 is a Sunday; its ISO week begins Monday 2026-08-17.
        assert periods.period_start(date(2026, 8, 23), "weekly") == date(2026, 8, 17)

    def test_weekly_key_of_a_monday_is_that_monday(self):
        assert periods.period_start(date(2026, 8, 17), "weekly") == date(2026, 8, 17)

    def test_yearly_key_is_the_fiscal_year_start(self):
        assert periods.period_start(date(2026, 8, 23), "yearly", fy_start_month=FY_APR) == date(2026, 4, 1)

    def test_yearly_key_before_fiscal_start_is_the_previous_fiscal_year(self):
        assert periods.period_start(date(2026, 2, 15), "yearly", fy_start_month=FY_APR) == date(2025, 4, 1)

    def test_unknown_granularity_is_rejected(self):
        with pytest.raises(ValueError, match="granularity"):
            periods.period_start(date(2026, 8, 23), "fortnightly")


class TestPeriodEnd:
    def test_monthly_period_ends_on_the_month_end(self):
        assert periods.period_end(date(2026, 8, 1), "monthly") == date(2026, 8, 31)

    def test_weekly_period_ends_six_days_after_the_start(self):
        assert periods.period_end(date(2026, 8, 17), "weekly") == date(2026, 8, 23)

    def test_yearly_period_ends_the_day_before_the_next_fiscal_year(self):
        assert periods.period_end(date(2026, 4, 1), "yearly") == date(2027, 3, 31)


# ---- dashboard_site_config ----
# Site configuration: VAT by country, service charge by category, reporting segments.

def hotels(rows):
    return pd.DataFrame([{"country": c, "site_id": s, "hotel_name": n,
                          "status": "active", "is_long_stay": ls, "fiscal_month": fm}
                         for c, s, n, ls, fm in rows])


def vat(rows):
    return pd.DataFrame([{"country": c, "is_long_stay": ls,
                          "vat_accom": a, "vat_other": o} for c, ls, a, o in rows])


def svc(rows):
    return pd.DataFrame([{"site_id": s, "eod_segment": e, "svc_rate": r} for s, e, r in rows])


def ms_frame(rows):
    return pd.DataFrame([{"site_id": s, "code": c, "ms_dor": m} for s, c, m in rows])


HOTELS = hotels([
    ("UK", "FSRIVER", "Fablestay Riverside", False, 4),
    ("UK", "FSHARBOUR", "Fablestay Harbour", True, 1),
    ("TH", "FSBEACH", "Fablestay Beach Resort", False, 1),
    ("MY", "FSCITY", "Fablestay City", False, 1),
])

VAT = vat([
    ("UK", False, 0.20, 0.20),
    ("UK", True, 0.04, 0.20),
    ("TH", False, 0.07, 0.07),
    ("MY", False, 0.06, 0.06),
])

SVC_TH = svc([
    ("FSBEACH", "Actual&Forecast Revenue", 0.10),
    ("FSBEACH", "Room Budget", 0.10),
    ("FSBEACH", "Rooms Charge", 0.10),
    ("FSBEACH", "Food (Breakfast)", 0.10),
])


def cfg(site_id, *, show_svc=False, show_vat=True, svc_df=None):
    return sc.SiteConfig.build(site_id, HOTELS, VAT, svc_df if svc_df is not None else SVC_TH,
                               show_svc=show_svc, show_vat=show_vat)


class TestCountryLookup:
    def test_country_and_long_stay_come_from_all_hotel(self):
        c = cfg("FSHARBOUR")
        assert c.country == "UK"
        assert c.is_long_stay is True

    def test_a_non_long_stay_site_is_flagged_false(self):
        assert cfg("FSRIVER").is_long_stay is False

    def test_an_unknown_site_falls_back_without_raising(self):
        c = cfg("NOPE")
        assert c.country == ""
        assert c.vat_accom == 0
        assert c.is_fallback is True

    def test_a_known_site_is_not_a_fallback(self):
        assert cfg("FSRIVER").is_fallback is False


class TestVat:
    def test_uk_non_long_stay_is_twenty_percent_on_both(self):
        c = cfg("FSRIVER")
        assert c.vat_accom == pytest.approx(0.20)
        assert c.vat_other == pytest.approx(0.20)

    def test_uk_long_stay_has_the_reduced_accommodation_rate_only(self):
        c = cfg("FSHARBOUR")
        assert c.vat_accom == pytest.approx(0.04)
        assert c.vat_other == pytest.approx(0.20)

    def test_thailand_and_malaysia_rates(self):
        assert cfg("FSBEACH").vat_accom == pytest.approx(0.07)
        assert cfg("FSCITY").vat_accom == pytest.approx(0.06)

    def test_show_vat_unticked_zeroes_the_effective_rates(self):
        c = cfg("FSRIVER", show_vat=False)
        assert c.vat_accom == 0
        assert c.vat_other == 0

    def test_a_country_absent_from_vat_config_is_zero_rated(self):
        c = sc.SiteConfig.build("FSRIVER", HOTELS, vat([("TH", False, 0.07, 0.07)]), SVC_TH)
        assert c.vat_accom == 0
        assert c.is_vat_missing is True

    def test_a_present_country_is_not_flagged_as_missing(self):
        assert cfg("FSRIVER").is_vat_missing is False

    def test_long_stay_falls_back_to_the_countrys_standard_row(self):
        only_standard = vat([("UK", False, 0.20, 0.20)])
        c = sc.SiteConfig.build("FSHARBOUR", HOTELS, only_standard, SVC_TH)
        assert c.vat_accom == pytest.approx(0.20)

    def test_boolean_columns_written_as_text_are_understood(self):
        as_text = VAT.assign(is_long_stay=["False", "True", "False", "False"])
        c = sc.SiteConfig.build("FSHARBOUR", HOTELS, as_text, SVC_TH)
        assert c.vat_accom == pytest.approx(0.04)


class TestServiceChargeForOtherTabs:
    """SVCforRev and SVCforBG are gated by the show_svc tick box."""

    def test_unticked_is_neutral_even_when_a_rate_exists(self):
        c = cfg("FSBEACH", show_svc=False)
        assert c.svc_for_rev == pytest.approx(1.0)
        assert c.svc_for_bg == pytest.approx(1.0)

    def test_ticked_adds_the_configured_rate(self):
        c = cfg("FSBEACH", show_svc=True)
        assert c.svc_for_rev == pytest.approx(1.10)
        assert c.svc_for_bg == pytest.approx(1.10)

    def test_the_two_lines_can_carry_different_rates(self):
        df = svc([("FSBEACH", "Actual&Forecast Revenue", 0.10),
                  ("FSBEACH", "Room Budget", 0.05)])
        c = cfg("FSBEACH", show_svc=True, svc_df=df)
        assert c.svc_for_rev == pytest.approx(1.10)
        assert c.svc_for_bg == pytest.approx(1.05)

    def test_a_site_with_no_svc_rows_is_neutral_even_when_ticked(self):
        c = cfg("FSRIVER", show_svc=True)
        assert c.svc_for_rev == pytest.approx(1.0)
        assert c.svc_for_bg == pytest.approx(1.0)

    def test_an_empty_svc_config_is_neutral(self):
        c = cfg("FSBEACH", show_svc=True, svc_df=svc([]))
        assert c.svc_for_rev == pytest.approx(1.0)


class TestServiceChargeForDorDetail:
    """Per-line rates drive DOR Detail only and ignore the tick box entirely."""

    def test_a_configured_line_applies_its_rate_with_the_box_unticked(self):
        c = cfg("FSBEACH", show_svc=False)
        assert c.dor_line_multiplier("Rooms Charge") == pytest.approx(1.10)

    def test_the_same_line_is_unchanged_by_ticking_the_box(self):
        assert cfg("FSBEACH", show_svc=True).dor_line_multiplier("Rooms Charge") == pytest.approx(1.10)

    def test_a_line_with_no_row_carries_no_service_charge(self):
        assert cfg("FSBEACH").dor_line_multiplier("Car Park") == pytest.approx(1.0)

    def test_a_site_with_no_rows_at_all_is_neutral(self):
        assert cfg("FSRIVER").dor_line_multiplier("Rooms Charge") == pytest.approx(1.0)

    def test_the_rate_itself_is_readable(self):
        assert cfg("FSBEACH").svc_rate_for("Food (Breakfast)") == pytest.approx(0.10)
        assert cfg("FSBEACH").svc_rate_for("Car Park") == 0

    def test_rows_for_other_sites_are_ignored(self):
        df = svc([("OTHER", "Rooms Charge", 0.25)])
        assert cfg("FSBEACH", svc_df=df).dor_line_multiplier("Rooms Charge") == pytest.approx(1.0)


class TestVatOnServiceCharge:
    """VAT applies to revenue plus service charge."""

    def test_accommodation_vat_compounds_over_the_service_charge(self):
        c = cfg("FSBEACH")
        # 1000 -> +10% svc = 1100 -> 7% VAT = 77
        assert c.vat_amount(1000.0, "Rooms Charge", kind="accom") == pytest.approx(77.0)

    def test_other_revenue_uses_the_other_rate(self):
        c = cfg("FSHARBOUR", svc_df=svc([]))
        assert c.vat_amount(1000.0, "Car Park", kind="other") == pytest.approx(200.0)

    def test_a_line_without_service_charge_is_taxed_on_revenue_alone(self):
        c = cfg("FSBEACH")
        assert c.vat_amount(1000.0, "Car Park", kind="accom") == pytest.approx(70.0)

    def test_show_vat_unticked_yields_no_vat(self):
        c = cfg("FSBEACH", show_vat=False)
        assert c.vat_amount(1000.0, "Rooms Charge", kind="accom") == 0

    def test_the_taxable_base_is_exposed_for_display(self):
        assert cfg("FSBEACH").taxable(1000.0, "Rooms Charge") == pytest.approx(1100.0)

    def test_uk_has_no_service_charge_so_the_base_is_unchanged(self):
        assert cfg("FSRIVER").taxable(1000.0, "Rooms Charge") == pytest.approx(1000.0)


MS = ms_frame([
    ("FSRIVER", "DIRECTNC", "DIRECT"),
    ("FSRIVER", "DIRBB", "DIRECT"),
    ("FSRIVER", "SFIND", "OTA"),
    ("FSRIVER", "COMP", "COMP"),
    ("FSRIVER", "HOUSEUSE", "HOUSEUSE"),
    ("FSRIVER", "CORP1", "CORPORATE"),
    ("OTHER", "X", "SHOULD NOT APPEAR"),
])


class TestSegments:
    def test_returns_the_reporting_market_segments_for_the_site(self):
        """Sorted A-Z, so every table on every tab lists them the same way."""
        assert sc.segments("FSRIVER", MS) == ["CORPORATE", "DIRECT", "OTA"]

    def test_comp_and_house_use_are_not_market_segments(self):
        got = sc.segments("FSRIVER", MS)
        assert "COMP" not in got
        assert "HOUSEUSE" not in got

    def test_the_excluded_labels_are_reported_so_the_omission_is_visible(self):
        assert sc.non_segment_labels("FSRIVER", MS) == ["COMP", "HOUSEUSE"]

    def test_nothing_is_reported_when_a_site_has_no_such_categories(self):
        clean = ms_frame([("FSRIVER", "A", "DIRECT")])
        assert sc.non_segment_labels("FSRIVER", clean) == []

    def test_excludes_other_sites(self):
        assert "SHOULD NOT APPEAR" not in sc.segments("FSRIVER", MS)

    def test_matching_is_case_insensitive_and_ignores_spacing(self):
        odd = ms_frame([("FSRIVER", "A", "DIRECT"), ("FSRIVER", "B", " comp "),
                        ("FSRIVER", "C", "House Use")])
        assert sc.segments("FSRIVER", odd) == ["DIRECT"]

    def test_an_empty_frame_yields_no_segments(self):
        assert sc.segments("FSRIVER", ms_frame([])) == []

    def test_blank_labels_are_dropped(self):
        frame = ms_frame([("FSRIVER", "A", "DIRECT"), ("FSRIVER", "B", None), ("FSRIVER", "C", "")])
        assert sc.segments("FSRIVER", frame) == ["DIRECT"]

    def test_duplicates_appear_once(self):
        assert sc.segments("FSRIVER", MS).count("DIRECT") == 1


# ---- dashboard_as_of_availability ----
# The as-of dropdown must not offer a date the pipeline has not reached yet.

def af(as_ofs):
    return pd.DataFrame([
        {"as_of": pd.Timestamp(a), "stay_date": pd.Timestamp("2026-08-20"),
         "ms_dor": "DIRECT", "rate_plan": "R", "room_sold": 1, "revenue_net": 100.0}
        for a in as_ofs
    ])


THIS_MONTH = date(2026, 8, 1)
CONFIG_AS_OF = date(2026, 8, 24)


class TestDefaultAsOf:
    """The pipeline lands late morning, so today-1 is not a reliable as-of.
    The newest date actually in the data is the source of truth."""

    def test_uses_the_newest_date_the_data_holds(self):
        got = filters.default_as_of(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 8, 23))
        assert got == date(2026, 8, 23)

    def test_uses_the_data_even_when_it_runs_ahead_of_today_minus_one(self):
        got = filters.default_as_of(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 8, 25))
        assert got == date(2026, 8, 25)

    def test_before_the_morning_refresh_it_sits_on_yesterdays_snapshot(self):
        # Early on the 25th: config says 24th, the pipeline still holds the 23rd
        got = filters.default_as_of(THIS_MONTH, date(2026, 8, 24), latest=date(2026, 8, 23))
        assert got == date(2026, 8, 23)

    def test_after_the_refresh_it_moves_on_by_itself(self):
        got = filters.default_as_of(THIS_MONTH, date(2026, 8, 24), latest=date(2026, 8, 24))
        assert got == date(2026, 8, 24)

    def test_with_no_data_it_falls_back_to_the_configured_date(self):
        assert filters.default_as_of(THIS_MONTH, CONFIG_AS_OF, latest=None) == CONFIG_AS_OF

    def test_a_latest_before_the_month_start_is_clamped_to_the_month_start(self):
        got = filters.default_as_of(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 7, 15))
        assert got == THIS_MONTH


class TestSelectableRange:
    """A date with no snapshot should not be offerable at all."""

    def test_options_end_at_the_newest_date_in_the_data(self):
        opts = filters.as_of_choices(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 8, 23))
        assert opts[-1] == date(2026, 8, 23)
        assert date(2026, 8, 24) not in opts

    def test_options_start_at_the_month_start(self):
        opts = filters.as_of_choices(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 8, 23))
        assert opts[0] == THIS_MONTH

    def test_options_extend_when_the_data_runs_ahead(self):
        opts = filters.as_of_choices(THIS_MONTH, CONFIG_AS_OF, latest=date(2026, 8, 26))
        assert opts[-1] == date(2026, 8, 26)

    def test_with_no_data_it_offers_up_to_the_configured_date(self):
        opts = filters.as_of_choices(THIS_MONTH, CONFIG_AS_OF, latest=None)
        assert opts[-1] == CONFIG_AS_OF

    def test_the_default_is_always_selectable(self):
        for latest in (date(2026, 8, 23), date(2026, 8, 26), None):
            opts = filters.as_of_choices(THIS_MONTH, CONFIG_AS_OF, latest)
            assert filters.default_as_of(THIS_MONTH, CONFIG_AS_OF, latest) in opts


class TestLatestAsOf:
    def test_reports_the_newest_snapshot_in_the_frame(self):
        assert filters.latest_as_of(af(["2026-08-21", "2026-08-23", "2026-08-22"])) == date(2026, 8, 23)

    def test_an_empty_frame_reports_nothing(self):
        assert filters.latest_as_of(af([]).iloc[0:0]) is None

    def test_none_reports_nothing(self):
        assert filters.latest_as_of(None) is None


class TestStaleness:
    def test_data_behind_the_configured_date_is_flagged(self):
        assert filters.is_stale(date(2026, 8, 23), CONFIG_AS_OF) is True

    def test_data_level_with_the_configured_date_is_not_flagged(self):
        assert filters.is_stale(date(2026, 8, 24), CONFIG_AS_OF) is False

    def test_unknown_latest_is_not_flagged(self):
        assert filters.is_stale(None, CONFIG_AS_OF) is False
