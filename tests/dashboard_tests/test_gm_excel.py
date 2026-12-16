"""The one-sheet GM Email workbook built from the master template."""

from datetime import date
from io import BytesIO
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from dashboard.core import gm_excel


TITLE = "GM's Weekly Report for Riverside House for Week Ending 18 November 2026"
AS_OF = date(2026, 11, 18)

OVERVIEW = pd.DataFrame(
    {"MTD": [1400.0, 15.0, 93.33, 550.0, 140.0, 2090.0],
     "OTB": [900.0, 8.0, 112.5, 200.0, 50.0, 1150.0],
     "Total": [2300.0, 23.0, 100.0, 750.0, 190.0, 3240.0],
     "Budget": [3100.0, 62.0, 50.0, 930.0, 355.0, 4385.0],
     "∆ Budget": [-800.0, -39.0, 50.0, -180.0, -165.0, -1145.0]},
    index=["Rooms Revenue", "Rooms Sold", "ARR", "F&B Revenue", "MOD Revenue",
           "Total Revenue"])

FORECASTS = pd.DataFrame(
    {"Forecast": [7000.0, 1200.0, 440.0, 950.0, 9590.0],
     "Budget": [3100.0, 930.0, 355.0, 900.0, 5285.0],
     "Variance": [3900.0, 270.0, 85.0, 50.0, 4305.0]},
    index=["Rooms", "F&B", "MOD", "Spa", "Total"])

WEEK = pd.DataFrame(
    {"Occupancy (%)": [0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.65],
     "ARR": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 103.0]},
    index=["Mon 12 Nov", "Tue 13 Nov", "Wed 14 Nov", "Thu 15 Nov", "Fri 16 Nov",
           "Sat 17 Nov", "Sun 18 Nov", "Week Average"])

PICKUP = pd.DataFrame(
    {"Rooms Revenue": [500.0, -120.0, 380.0, 2100.0, -400.0, 1700.0, 0.19],
     "Rooms Sold": [6.0, -2.0, 4.0, 24.0, -5.0, 19.0, 0.21]},
    index=["This Week Pickup", "This Week CXLs", "Net Pickup", "MTD Pickup",
           "MTD Cancellations", "MTD Net Pickup", "MTD CXL (%) of Pickup"])


def load(data: bytes):
    return openpyxl.load_workbook(BytesIO(data))


class TestTheDownloadedWorkbook:
    BOOK = load(gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                        AS_OF))
    SHEET = BOOK["GMEmail"]

    def test_it_holds_one_sheet(self):
        assert self.BOOK.sheetnames == ["GMEmail"]

    def test_the_title_is_written_out_not_left_as_a_formula(self):
        assert self.SHEET["B4"].value == TITLE

    def test_the_first_section_heading_survives(self):
        assert self.SHEET["B6"].value == "1. Top Line Overview"

    def test_the_last_section_heading_survives(self):
        assert self.SHEET["B125"].value == "10. Other Issues & AOB"

    def test_rooms_revenue_mtd_is_a_number(self):
        assert self.SHEET["C9"].value == pytest.approx(1400.0)

    def test_rooms_revenue_otb_is_a_number(self):
        assert self.SHEET["D9"].value == pytest.approx(900.0)

    def test_rooms_sold_lands_on_its_own_row(self):
        assert self.SHEET["C10"].value == pytest.approx(15.0)

    def test_arr_lands_on_its_own_row(self):
        assert self.SHEET["E11"].value == pytest.approx(100.0)

    def test_the_new_fnb_otb_lands_in_d13(self):
        assert self.SHEET["D13"].value == pytest.approx(200.0)

    def test_the_new_mod_otb_lands_in_d14(self):
        assert self.SHEET["D14"].value == pytest.approx(50.0)

    def test_the_total_formula_beside_it_is_kept(self):
        assert self.SHEET["E13"].value == "=SUM(C13:D13)"

    def test_the_total_revenues_row_is_still_a_formula(self):
        assert str(self.SHEET["C15"].value).startswith("=SUM(")

    def test_the_month_end_forecast_lands_in_section_two(self):
        assert self.SHEET["C25"].value == pytest.approx(7000.0)

    def test_the_spa_forecast_lands_on_the_fourth_row(self):
        assert self.SHEET["C28"].value == pytest.approx(950.0)

    def test_the_forecast_variance_is_still_a_formula(self):
        assert str(self.SHEET["E25"].value).startswith("=")

    def test_the_first_week_day_lands_in_section_three(self):
        assert self.SHEET["B39"].value == "Mon 12 Nov"

    def test_the_week_average_row_is_last(self):
        assert self.SHEET["B46"].value == "Week Average"
        assert self.SHEET["D46"].value == pytest.approx(103.0)

    def test_the_pickup_rows_land_in_section_four(self):
        assert self.SHEET["C56"].value == pytest.approx(500.0)
        assert self.SHEET["D62"].value == pytest.approx(0.21)

    def test_the_commentary_cells_are_empty(self):
        for cell in ("B18", "B32", "B49", "B65", "B126"):
            assert self.SHEET[cell].value in (None, "")

    def test_section_five_keeps_its_variance_formula(self):
        assert str(self.SHEET["F72"].value).startswith("=IF(")

    def test_section_five_has_no_numbers_in_it(self):
        assert self.SHEET["C72"].value is None

    def test_the_aged_debtor_formula_no_longer_points_at_another_sheet(self):
        assert "Pickup!" not in str(self.SHEET["J113"].value)

    def test_the_aged_debtor_formula_counts_from_the_as_of_date(self):
        assert "2026,11,18" in str(self.SHEET["J113"].value)

    def test_every_formula_left_on_the_sheet_stays_on_the_sheet(self):
        for row in self.SHEET.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    assert "!" not in cell.value, cell.coordinate


class TestAMissingTemplate:
    def test_it_says_so_rather_than_raising_a_file_error(self):
        with pytest.raises(gm_excel.TemplateMissing):
            gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                    AS_OF, template=Path("no-such-template.xlsm"))

    def test_the_message_names_the_file(self):
        with pytest.raises(gm_excel.TemplateMissing, match="no-such-template"):
            gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                    AS_OF, template=Path("no-such-template.xlsm"))


class TestABlankTable:
    """A hotel with nothing booked still gets a workbook, not an exception."""

    EMPTY = pd.DataFrame()

    def test_an_empty_overview_still_builds(self):
        data = gm_excel.build_workbook(TITLE, self.EMPTY, FORECASTS, WEEK, PICKUP,
                                       AS_OF)
        assert load(data)["GMEmail"]["B6"].value == "1. Top Line Overview"

    def test_a_missing_value_leaves_the_cell_empty(self):
        overview = OVERVIEW.copy()
        overview.loc["ARR", "Total"] = pd.NA
        data = gm_excel.build_workbook(TITLE, overview, FORECASTS, WEEK, PICKUP,
                                       AS_OF)
        assert load(data)["GMEmail"]["E11"].value is None


class TestItOpensAsAnOrdinarySpreadsheet:
    """Excel refused the first build: a macro warning, then a window off the screen."""

    BOOK = load(gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                        AS_OF))

    def test_the_workbook_has_no_vba_code_name(self):
        # "macro-free file but contains macro-enabled content" comes from this
        assert self.BOOK.code_name in (None, "")

    def test_the_sheet_has_no_vba_code_name(self):
        assert self.BOOK["GMEmail"].sheet_properties.codeName in (None, "")

    def test_no_defined_name_survives_to_point_at_a_deleted_sheet(self):
        assert list(self.BOOK.defined_names) == []

    def test_the_window_opens_on_screen(self):
        for view in self.BOOK.views:
            assert view.xWindow >= 0
            assert view.yWindow >= 0

    def test_the_one_sheet_is_visible(self):
        assert self.BOOK["GMEmail"].sheet_state == "visible"

    def test_the_file_is_a_plain_xlsx(self):
        import io
        import zipfile
        data = gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                       AS_OF)
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        assert not [n for n in names if "vba" in n.lower()]


class TestTheSheetCarriesNothingMeantForTheMasterWorkbook:
    """The template shades cells to type into and explains how to use itself."""

    SHEET = load(gm_excel.build_workbook(TITLE, OVERVIEW, FORECASTS, WEEK, PICKUP,
                                         AS_OF))["GMEmail"]

    def test_the_fnb_otb_cell_lost_its_input_shading(self):
        assert self.SHEET["D13"].fill.fill_type is None

    def test_the_mod_otb_cell_lost_its_input_shading(self):
        assert self.SHEET["D14"].fill.fill_type is None

    def test_it_matches_the_cell_beside_it(self):
        assert self.SHEET["D13"].fill.fill_type == self.SHEET["C13"].fill.fill_type

    def test_the_otb_figures_are_still_there(self):
        assert self.SHEET["D13"].value == pytest.approx(200.0)
        assert self.SHEET["D14"].value == pytest.approx(50.0)

    def test_the_do_not_edit_note_is_gone(self):
        assert self.SHEET["B1"].value in (None, "")

    def test_the_where_to_type_forecasts_note_is_gone(self):
        assert self.SHEET["B2"].value in (None, "")

    def test_the_report_title_below_them_is_untouched(self):
        assert self.SHEET["B4"].value == TITLE


class TestAMissingRowLeavesNoBrokenFormula:
    """A row the dashboard cannot build must not leave the template's own formula
    behind: it points at a sheet that is gone, so it would open as #REF!."""

    def sheet(self, **kwargs):
        frames = {"overview": OVERVIEW, "forecasts": FORECASTS, "week": WEEK,
                  "pickup": PICKUP}
        frames.update(kwargs)
        return load(gm_excel.build_workbook(
            TITLE, frames["overview"], frames["forecasts"], frames["week"],
            frames["pickup"], AS_OF))["GMEmail"]

    def test_a_missing_overview_row_is_blank_not_a_formula(self):
        ws = self.sheet(overview=OVERVIEW.drop(index=["MOD Revenue"]))
        assert ws["C14"].value is None
        assert ws["D14"].value is None

    def test_a_missing_forecast_row_is_blank_not_a_formula(self):
        ws = self.sheet(forecasts=FORECASTS.drop(index=["Spa"]))
        assert ws["C28"].value is None

    def test_a_short_week_leaves_the_rest_of_the_block_blank(self):
        ws = self.sheet(week=WEEK.iloc[:3])
        assert ws["B43"].value is None
        assert ws["C46"].value is None

    def test_a_short_pickup_leaves_the_rest_of_the_block_blank(self):
        ws = self.sheet(pickup=PICKUP.iloc[:2])
        assert ws["C62"].value is None

    def test_an_empty_overview_leaves_no_formula_behind(self):
        ws = self.sheet(overview=pd.DataFrame())
        assert ws["C9"].value is None
        assert ws["C13"].value is None

    def test_the_rows_that_did_arrive_are_still_written(self):
        ws = self.sheet(overview=OVERVIEW.drop(index=["MOD Revenue"]))
        assert ws["C9"].value == pytest.approx(1400.0)

    def test_the_sheet_s_own_formulas_are_not_touched(self):
        ws = self.sheet(overview=pd.DataFrame())
        assert ws["E13"].value == "=SUM(C13:D13)"
        assert str(ws["F72"].value).startswith("=IF(")
