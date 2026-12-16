"""DOR Detail layout rules from the UX review."""

import pathlib
from datetime import date

import pandas as pd
import pytest

from dashboard.core import dor, site_config as sc
from dashboard.tabs import dor_detail as dd
from dashboard.ui import tables

AS_OF = date(2026, 8, 10)
CFG = sc.SiteConfig(site_id="X", country="UK", show_vat=True, _vat_accom=0.2, _vat_other=0.2)

EOD = pd.DataFrame([
    {"stay_date": pd.Timestamp("2026-08-10"), "code": "X", "major_segment": "Room Revenues",
     "segment": "Rooms Charge", "net": 1000.0, "tax": 200.0, "gross": 1200.0},
    {"stay_date": pd.Timestamp("2026-08-10"), "code": "F", "major_segment": "Food Revenues",
     "segment": "Food (Breakfast)", "net": 300.0, "tax": 60.0, "gross": 360.0},
])
AV = pd.DataFrame({"stay_date": [pd.Timestamp("2026-08-10")], "room_sold": [50], "comp": [2],
                   "house_use": [1], "dfs": [4], "roos": [2], "total_stock": [100],
                   "sleepers": [70]})
BUD = pd.DataFrame({"month": [pd.Timestamp("2026-08-01")] * 2,
                    "eod_segment": ["DIRECT", "Room Available"],
                    "monthly_budget_accom": [3100.0, 0.0],
                    "monthly_budget_rns": [62.0, 0.0],
                    "monthly_budget": [3100.0, 2790.0]})

GRID = dor.build(EOD, AV, BUD, AS_OF, 4, CFG, missing_budget_as_zero=True)


class TestSummaryLayout:
    def test_room_statistics_list_every_stat_row(self):
        stats = dd._stats_table(GRID)
        assert list(stats.index) == dd.STAT_ROWS

    def test_room_statistics_no_longer_carry_a_percent_column(self):
        stats = dd._stats_table(GRID)
        assert not any(c[1] == "%" for c in stats.columns)

    def test_arr_rows_are_available_for_the_summary(self):
        for row in dd.ARR_ROWS:
            assert row in GRID.index

    def test_the_summary_has_no_percent_column(self):
        summary = dd._drop_percent(dor.build_summary(GRID))
        assert not any(c[1] == "%" for c in summary.columns)

    def test_the_four_key_rows_exist_to_be_highlighted(self):
        summary = dor.build_summary(GRID)
        for row in dd.SUMMARY_KEY_ROWS:
            assert row in summary.index


class TestDetailLayout:
    DETAIL = dd._detail_table(GRID)

    def test_it_has_no_percent_column(self):
        assert not any(c[1] == "%" for c in self.DETAIL.columns)

    def test_room_statistics_are_not_repeated_here(self):
        assert not set(dd.STAT_ROWS) & set(self.DETAIL.index)

    def test_arr_rows_are_not_repeated_here(self):
        assert not set(dd.ARR_ROWS) & set(self.DETAIL.index)

    def test_it_still_carries_the_revenue_hierarchy(self):
        for row in ("Rooms Charge", "Total Room Revenues", "Sub Total Revenue",
                    "Total Taxes & VAT", "Total Collections"):
            assert row in self.DETAIL.index

    def test_section_headers_survive_for_highlighting(self):
        sections = [s for s in GRID.attrs["sections"] if s in self.DETAIL.index]
        assert "Room Revenues" in sections
        assert "Other Room Revenues" in sections

    def test_total_rows_are_identified(self):
        totals = dd._total_rows(self.DETAIL.index)
        assert "Total Room Revenues" in totals
        assert "Sub Total Revenue" in totals
        assert "Grand Total Revenue (Inc. SVC & Tax)" in totals

    def test_no_data_row_has_a_blank_budget(self):
        sections = set(GRID.attrs["sections"])
        rows = [r for r in self.DETAIL.index if r not in sections]
        cols = [(p, "Budget") for p in dor.PERIODS]
        assert not self.DETAIL.loc[rows, cols].isna().any().any()


class TestRenderedHtml:
    HTML = tables.html_table(
        dd._detail_table(GRID), default="money",
        variance=[(p, "Variance") for p in dor.PERIODS],
        section_rows=[s for s in GRID.attrs["sections"] if s in dd._detail_table(GRID).index],
        total_rows=dd._total_rows(dd._detail_table(GRID).index),
    )

    def test_headers_are_centred(self):
        assert "text-align:center" in self.HTML

    def test_section_rows_carry_the_highlight_class(self):
        assert 'class="sect"' in self.HTML

    def test_total_rows_carry_the_highlight_class(self):
        assert 'class="tot"' in self.HTML

    def test_empty_cells_render_as_a_space_never_as_none(self):
        assert "&nbsp;" in self.HTML
        assert ">None<" not in self.HTML
        assert ">nan<" not in self.HTML

    def test_no_streamlit_stock_red_appears(self):
        assert "#FF4B4B" not in self.HTML.upper()

    def test_the_table_has_no_fixed_height_so_it_renders_in_full(self):
        assert "max-height" not in self.HTML
        assert "overflow-y" not in self.HTML

    def test_negative_variances_are_coloured(self):
        assert 'class="neg"' in self.HTML or 'class="pos"' in self.HTML


class TestThemeColour:
    def test_the_streamlit_config_replaces_the_stock_accent(self):
        from pathlib import Path
        cfg = Path("dashboard").resolve().parent / ".streamlit" / "config.toml"
        text = cfg.read_text(encoding="utf8")
        assert "#1E2F45" in text
        assert "FF4B4B" not in text.upper()

    def test_no_source_file_hardcodes_the_stock_accent(self):
        from pathlib import Path
        for path in Path("dashboard").rglob("*.py"):
            assert "FF4B4B" not in path.read_text(encoding="utf8").upper(), path


class TestReviewRoundTwo:
    """Items 7-10 of the UX review."""

    HTML = tables.html_table(pd.DataFrame({"A": [1.0], "B": [2.0]},
                                          index=["Total Room Revenue"]),
                             total_rows=["Total Room Revenue"])

    def test_the_table_header_is_brand_blue_with_white_text(self):
        assert "background:#2F5D8A" in self.HTML
        assert "color:#FFFFFF" in self.HTML

    def test_total_rows_use_the_brand_light_blue(self):
        assert "tr.tot th, table.dor tr.tot td { background:#E3EAF2" in self.HTML

    def test_total_rows_are_no_longer_brand_sand(self):
        # brand sand now marks budget columns, so check the totals rule specifically
        rule = self.HTML.split("tr.tot th, table.dor tr.tot td {")[1].split("}")[0]
        assert "#F2E3C6" not in rule
        assert "#E3EAF2" in rule

    def test_the_header_takes_the_hotel_name(self):
        from dashboard.ui import theme
        import inspect
        assert "hotel_name" in inspect.signature(theme.header).parameters

    def test_the_header_does_not_print_an_as_of_date(self):
        from dashboard.ui import theme
        import inspect
        assert "as_of" not in inspect.getsource(theme.header)


class TestCoversRowsRemoved:
    """No number is tracked under the cover segments, so the rows are gone."""

    GONE = ["Total Breakfast Cover", "Total Lunch Cover", "Total Dinner Cover",
            "Total No. Covers"]

    def test_they_are_not_in_the_row_structure(self):
        labels = {r.label for r in dor.ROWS}
        assert not set(self.GONE) & labels

    def test_they_are_not_in_the_display_order(self):
        assert not set(self.GONE) & set(dor.DISPLAY_ORDER)

    def test_they_are_not_in_a_built_grid(self):
        assert not set(self.GONE) & set(GRID.index)

    def test_nothing_still_references_them(self):
        for row in dor.ROWS:
            refs = list(row.plus) + list(row.minus) + list(row.over)
            assert not set(self.GONE) & set(refs), row.label

    def test_food_and_beverage_totals_are_unaffected(self):
        assert "Total Food Revenues" in GRID.index
        assert "Total Beverage Revenues" in GRID.index
        assert "Total F&B Revenues" in GRID.index

    def test_the_fb_total_still_adds_up(self):
        g = GRID
        expected = (g.loc["Total Food Revenues", ("Today", "Actual")]
                    + g.loc["Total Beverage Revenues", ("Today", "Actual")])
        assert g.loc["Total F&B Revenues", ("Today", "Actual")] == pytest.approx(expected)


class TestSectionRowColour:
    """Major segment rows in the detail use brand blue with white text."""

    HTML = tables.html_table(pd.DataFrame({"A": [1.0]}, index=["Rooms Revenue"]),
                             section_rows=["Rooms Revenue"])

    def test_section_rows_are_brand_blue(self):
        assert "tr.sect th, table.dor tr.sect td { background:#2F5D8A" in self.HTML

    def test_section_rows_have_white_text(self):
        block = self.HTML.split("tr.sect th, table.dor tr.sect td {")[1].split("}")[0]
        assert "#FFFFFF" in block

    def test_the_old_brand_navy_is_no_longer_used_for_sections(self):
        block = self.HTML.split("tr.sect th, table.dor tr.sect td {")[1].split("}")[0]
        assert "#1E2F45" not in block

    def test_the_rule_is_marked_important_so_the_theme_cannot_override_it(self):
        block = self.HTML.split("tr.sect th, table.dor tr.sect td {")[1].split("}")[0]
        assert block.count("!important") >= 2


class TestGroupedColumnBorders:
    """Today / MTD / YTD are boxed by a brand navy divider."""

    COLS = pd.MultiIndex.from_tuples(
        [(p, m) for p in ("Today", "MTD", "YTD") for m in ("Actual", "Budget", "Variance")])
    HTML = tables.html_table(
        pd.DataFrame([[1.0] * 9, [2.0] * 9], index=["Rooms Charge", "Total Room Charge"],
                     columns=COLS),
        total_rows=["Total Room Charge"])

    def test_each_period_spans_its_three_measures(self):
        assert self.HTML.count('colspan="3"') == 3

    def test_the_group_labels_appear_once_each(self):
        for period in ("Today", "MTD", "YTD"):
            assert self.HTML.count(f">{period}</th>") == 1

    def test_a_divider_starts_each_group(self):
        # three sub-headers plus three cells per body row
        assert self.HTML.count('class="gl"') == 3 + 3 * 2

    def test_the_divider_is_brand_navy(self):
        assert "border-left:1px solid #1E2F45" in self.HTML

    def test_the_table_carries_an_outer_box_in_the_same_colour(self):
        assert "border:1px solid #1E2F45" in self.HTML

    def test_the_divider_is_marked_important(self):
        block = self.HTML.split("th.gl, table.dor td.gl {")[1].split("}")[0]
        assert "!important" in block

    def test_a_four_column_group_still_gets_one_divider_each(self):
        cols = pd.MultiIndex.from_tuples(
            [(p, m) for p in ("Today", "MTD", "YTD")
             for m in ("Actual", "%", "Budget", "Variance")])
        html = tables.html_table(pd.DataFrame([[1.0] * 12], index=["Rooms Occupied"],
                                              columns=cols))
        assert html.count('colspan="4"') == 3
        assert html.count('class="gl"') == 3 + 3

    def test_a_flat_table_has_no_dividers(self):
        html = tables.html_table(pd.DataFrame({"A": [1.0]}, index=["x"]))
        assert 'class="gl"' not in html


class TestDividersSurviveZoomOut:
    """Below 100% zoom a collapsed 2px border rounds down to the pale grid's width and
    loses the tie, so each brand navy line is repeated as a shadow of the same weight."""

    COLS = pd.MultiIndex.from_tuples(
        [(p, m) for p in ("Today", "MTD") for m in ("Actual", "Budget")])
    ROWS = pd.MultiIndex.from_tuples(
        [("Rooms", "Sold"), ("Rooms", "Occ"), ("Revenue", "Accom")])
    HTML = tables.html_table(pd.DataFrame([[1.0] * 4] * 3, index=ROWS, columns=COLS),
                             group_lines=True, freeze_cols=2)

    def _rule(self, selector: str) -> str:
        return self.HTML.split(selector)[1].split("}")[0]

    def test_the_column_divider_is_repeated_as_a_shadow(self):
        block = self._rule("th.gl, table.dor td.gl {")
        assert "box-shadow:inset 1px 0 0 0 #1E2F45" in block

    def test_the_column_divider_keeps_its_original_border(self):
        block = self._rule("th.gl, table.dor td.gl {")
        assert "border-left:1px solid #1E2F45 !important" in block

    def test_the_row_divider_is_repeated_as_a_shadow(self):
        block = self._rule("tr.gtop th, table.dor tbody tr.gtop td {")
        assert "box-shadow:inset 0 1px 0 0 #1E2F45" in block

    def test_a_cell_on_both_dividers_carries_both_shadows(self):
        block = self._rule("tbody tr.gtop td.gl {")
        assert "inset 1px 0 0 0 #1E2F45" in block
        assert "inset 0 1px 0 0 #1E2F45" in block

    def test_a_frozen_cell_keeps_its_own_right_edge(self):
        block = self._rule("tbody tr.gtop th.fz {")
        assert "inset 0 1px 0 0 #1E2F45" in block
        assert "1px 0 0 #e6ebf2" in block

    def test_the_frame_is_repeated_as_an_outline(self):
        block = self._rule("table.dor { width:100%;")
        assert "outline:1px solid #1E2F45" in block

    def test_the_outline_sits_inside_the_frame_so_it_adds_no_weight(self):
        block = self._rule("table.dor { width:100%;")
        assert "outline-offset:-1px" in block

    def test_no_brand_navy_line_is_thicker_than_a_hairline(self):
        # a heavier rule made the report read as strict rather than clear
        for width in ("2px solid #1E2F45", "inset 2px", "3px solid #1E2F45"):
            assert width not in self.HTML


class TestSectionRowBorders:
    """No pale grid line should read as a white outline on the dark section rows."""

    COLS = pd.MultiIndex.from_tuples(
        [(p, m) for p in ("Today", "MTD") for m in ("Actual", "Budget")])
    HTML = tables.html_table(
        pd.DataFrame([[1.0] * 4], index=["Rooms Revenue"], columns=COLS),
        section_rows=["Rooms Revenue"])

    def _rule(self, selector: str) -> str:
        return self.HTML.split(selector)[1].split("}")[0]

    def test_section_cells_take_the_row_colour_for_their_border(self):
        block = self._rule("tr.sect th, table.dor tr.sect td {")
        assert "border-color:#2F5D8A" in block

    def test_that_override_is_marked_important(self):
        block = self._rule("tr.sect th, table.dor tr.sect td {")
        assert "border-color:#2F5D8A !important" in block

    def test_the_group_divider_still_runs_through_a_section_row(self):
        assert "tr.sect th.gl, table.dor tr.sect td.gl" in self.HTML
        block = self._rule("tr.sect th.gl, table.dor tr.sect td.gl {")
        assert "border-left-color:#1E2F45 !important" in block

    def test_the_divider_rule_is_more_specific_than_the_row_rule(self):
        # "tr.sect td.gl" must appear after "tr.sect td" so it wins on equal weight too
        assert self.HTML.index("tr.sect th.gl") > self.HTML.index("tr.sect th,")

    def test_ordinary_rows_keep_the_pale_grid(self):
        assert "#e6ebf2" in self.HTML


class TestOccupancyMixBar:
    """A stacked bar replaces the percentage columns on Room Statistics."""

    BARS = dd._mix_bars(GRID)

    def test_there_is_one_bar_per_period(self):
        assert set(self.BARS) == set(dor.PERIODS)

    def test_each_bar_is_drawn(self):
        for period in dor.PERIODS:
            assert 'class="mixbar"' in self.BARS[period]

    def test_rooms_occupied_uses_brand_blue(self):
        assert "#2F5D8A" in self.BARS["Today"]

    def test_vacant_uses_brand_sand(self):
        assert "#F2E3C6" in self.BARS["Today"]

    def test_out_of_order_uses_grey(self):
        assert "#BFBFBF" in self.BARS["Today"]

    def test_the_budget_arrow_is_present_when_a_budget_exists(self):
        assert "mixbud" in self.BARS["Today"]

    def test_no_line_is_drawn_across_the_bar_any_more(self):
        assert "<i style=" not in self.BARS["Today"]

    def test_the_arrow_is_absent_when_there_is_no_budget_denominator(self):
        thin = dor.build(EOD, AV, BUD[BUD.eod_segment == "DIRECT"], AS_OF, 4, CFG,
                         missing_budget_as_zero=True)
        assert "mixbud" not in dd._mix_bars(thin)["Today"]

    def test_segments_sum_to_the_whole_bar(self):
        import re
        heights = [float(x) for x in re.findall(r"height:([\d.]+)%", self.BARS["Today"])]
        assert sum(heights) == pytest.approx(100.0, abs=0.01)

    def test_a_period_with_no_rooms_renders_nothing(self):
        empty = dor.build(EOD.iloc[0:0], AV.iloc[0:0], BUD, AS_OF, 4, CFG,
                          missing_budget_as_zero=True)
        assert dd._mix_bars(empty)["Today"] == ""

    def test_the_bar_is_placed_beside_the_variance_column(self):
        stats = dd._stats_table(GRID)
        html = tables.html_table(stats, bars=self.BARS)
        assert 'rowspan="8"' in html
        assert html.index("Variance") < html.index('class="mix"')


class TestZeroMuting:
    def test_a_zero_is_dimmed(self):
        html = tables.html_table(pd.DataFrame({"A": [0.0]}, index=["x"]))
        assert 'class="zero"' in html

    def test_a_real_number_is_not_dimmed(self):
        html = tables.html_table(pd.DataFrame({"A": [5.0]}, index=["x"]))
        assert 'class="zero"' not in html

    def test_zero_is_dimmed_but_still_rendered(self):
        html = tables.html_table(pd.DataFrame({"A": [0.0]}, index=["x"]))
        assert "0.00" in html

    def test_the_dim_colour_is_not_the_background(self):
        rule = tables.HTML_CSS.split(".zero {")[1].split("}")[0]
        assert "#FFFFFF" not in rule.upper()


class TestVacantAndAvailableBudget:
    def test_vacant_budget_is_total_rooms_less_rooms_occupied(self):
        g = GRID
        expected = (g.loc["Total rooms", ("Today", "Budget")]
                    - g.loc["Rooms Occupied", ("Today", "Budget")])
        assert g.loc["Vacant", ("Today", "Budget")] == pytest.approx(expected)

    def test_room_available_budget_is_occupied_plus_vacant(self):
        g = GRID
        expected = (g.loc["Rooms Occupied", ("Today", "Budget")]
                    + g.loc["Vacant", ("Today", "Budget")])
        assert g.loc["Room Available", ("Today", "Budget")] == pytest.approx(expected)

    def test_it_holds_for_every_period(self):
        for period in dor.PERIODS:
            g = GRID
            assert g.loc["Vacant", (period, "Budget")] == pytest.approx(
                g.loc["Total rooms", (period, "Budget")]
                - g.loc["Rooms Occupied", (period, "Budget")])


class TestBarOrientationAndScale:
    """The bar reads like a chart: 0% at the floor, with a labelled scale."""

    SHARES = {"Rooms Occupied": 0.55, "Complimentary": 0.03, "House-use": 0.02,
              "Out of Order (OOO)": 0.10, "Vacant": 0.30}
    HTML = tables.occupancy_bar(SHARES, 0.62)

    def _order(self):
        import re
        return re.findall(r"background:(#[0-9A-Fa-f]{6})", self.HTML)

    def test_rooms_occupied_sits_at_the_bottom(self):
        assert self._order()[-1] == "#2F5D8A"

    def test_vacant_sits_at_the_top(self):
        assert self._order()[0] == "#F2E3C6"

    def test_the_budget_arrow_is_measured_from_the_bottom(self):
        assert "bottom:62" in self.HTML
        assert "top:62" not in self.HTML

    def test_no_separate_scale_is_drawn(self):
        assert "mixscale" not in self.HTML
        assert "<u style" not in self.HTML

    def test_large_bands_show_their_percentage(self):
        assert ">55%</b>" in self.HTML
        assert ">30%</b>" in self.HTML

    def test_a_band_too_small_to_hold_text_is_left_blank(self):
        # Complimentary at 3% would be unreadable
        assert ">3%</b>" not in self.HTML

    def test_every_band_still_names_itself_on_hover(self):
        for label in self.SHARES:
            assert f'title="{label}' in self.HTML

    def test_dark_bands_get_light_text(self):
        assert 'color:#FFFFFF">55%' in self.HTML

    def test_pale_bands_get_dark_text(self):
        assert 'color:#1E2F45">30%' in self.HTML

    def test_the_bands_carry_the_numbers_instead_of_a_scale(self):
        assert ">55%</b>" in self.HTML
        assert "mixscale" not in tables.HTML_CSS


class TestBudgetArrow:
    """The budget marker is an arrow on the scale, not a line across the bar."""

    HTML = tables.occupancy_bar(
        {"Rooms Occupied": 0.55, "Out of Order (OOO)": 0.10, "Vacant": 0.35}, 0.62,
        height=216)

    def test_it_shows_the_budget_percentage(self):
        import re
        assert re.search(r"&#9664;(\d+%)", self.HTML).group(1) == "62%"

    def test_it_points_left_towards_the_bar(self):
        assert "&#9664;" in self.HTML

    def test_it_sits_beside_the_bar(self):
        assert self.HTML.index("mixbar") < self.HTML.index("mixbud")

    def test_it_names_itself_on_hover(self):
        assert 'title="Budget occupancy 62.0%"' in self.HTML

    def test_no_line_crosses_the_bar(self):
        assert "<i style=" not in self.HTML
        assert ".mixbar i {" not in tables.HTML_CSS

    def test_it_is_omitted_when_there_is_no_budget(self):
        assert "mixbud" not in tables.occupancy_bar({"Rooms Occupied": 1.0}, None)

    def test_it_is_omitted_for_a_zero_budget(self):
        assert "mixbud" not in tables.occupancy_bar({"Rooms Occupied": 1.0}, 0)


class TestBarLength:
    """The bar spans Rooms Occupied down to No. Guests In-House."""

    def test_height_is_derived_from_the_stat_row_count(self):
        bars = dd._mix_bars(GRID)
        expected = len(dd.STAT_ROWS) * dd.ROW_PX
        assert f"height:{expected}px" in bars["Today"]

    def test_that_covers_every_stat_row(self):
        assert len(dd.STAT_ROWS) == 8
        assert dd.STAT_ROWS[0] == "Rooms Occupied"
        assert dd.STAT_ROWS[-1] == "No. Guests In-House"

    def test_it_is_taller_than_the_old_fixed_height(self):
        assert len(dd.STAT_ROWS) * dd.ROW_PX > 150

    def test_a_short_table_still_gets_a_usable_minimum(self):
        assert "height:120px" in dd._mix_bars(GRID, rows=2)["Today"]

    def test_the_arrow_column_matches_the_bar_height(self):
        html = dd._mix_bars(GRID)["Today"]
        expected = len(dd.STAT_ROWS) * dd.ROW_PX
        assert html.count(f"height:{expected}px") == 2   # bar and arrow column


class TestMixLegend:
    """17.6: a colour key replaces the written description of the bar."""

    HTML = tables.mix_legend()
    SRC = open("dashboard/tabs/dor_detail.py", encoding="utf8").read()

    def _labels(self):
        import re
        return re.findall(r"</i>([^<]+)</span>", self.HTML)

    def test_there_is_a_swatch_for_every_band(self):
        import re
        colours = re.findall(r'<i style="background:(#[0-9A-Fa-f]{6})', self.HTML)
        assert colours == [c for _, c in tables.MIX_COLOURS]

    def test_the_labels_match_the_bands(self):
        assert self._labels() == [l for l, _ in tables.MIX_COLOURS]

    def test_the_order_matches_the_bar_bottom_to_top(self):
        assert self._labels()[0] == "Rooms Occupied"
        assert self._labels()[-1] == "Vacant"

    def test_the_budget_arrow_is_in_the_key(self):
        assert "&#9664;" in self.HTML
        assert "Budget occupancy" in self.HTML

    def test_pale_swatches_carry_an_outline_so_they_are_visible(self):
        rule = self.HTML.split(".mixlegend i {")[1].split("}")[0]
        assert "border:1px solid" in rule

    def test_the_written_description_is_gone(self):
        assert "bottom to top:" not in self.SRC
        assert "The arrow marks budgeted occupancy" not in self.SRC

    def test_the_tab_renders_the_legend(self):
        assert "tables.mix_legend(" in self.SRC

    def test_it_carries_its_own_styles(self):
        assert ".mixlegend" in self.HTML


class TestArrowPositioning:
    """Regression: the label used to set both `top` and `bottom`, which stretches an
    absolutely positioned box and pins its text to the top whatever the value."""

    RULE = tables.HTML_CSS.split(".mixbud b {")[1].split("}")[0]

    def test_the_rule_does_not_set_top(self):
        assert "top:" not in self.RULE

    def test_it_centres_with_a_transform_instead(self):
        assert "translateY(50%)" in self.RULE

    def test_the_anchor_is_bottom_only(self):
        import re
        html = tables.occupancy_bar({"Rooms Occupied": 0.5, "Vacant": 0.5}, 0.84)
        arrow = html.split("mixbud")[1]
        assert "bottom:84" in arrow
        assert "top:" not in arrow

    def test_the_position_tracks_the_value(self):
        import re
        seen = []
        for occ in (0.10, 0.30, 0.62, 0.84, 0.97):
            html = tables.occupancy_bar({"Rooms Occupied": 0.5, "Vacant": 0.5}, occ)
            seen.append(round(float(re.search(r"bottom:([\d.]+)%", html.split("mixbud")[1])
                                    .group(1))))
        assert seen == [10, 30, 62, 84, 97]

    def test_a_high_budget_is_not_clamped_to_the_top(self):
        import re
        html = tables.occupancy_bar({"Rooms Occupied": 0.5, "Vacant": 0.5}, 0.84)
        assert re.search(r"bottom:([\d.]+)%", html.split("mixbud")[1]).group(1).startswith("84")

    def test_over_one_hundred_percent_is_capped_at_the_top(self):
        import re
        html = tables.occupancy_bar({"Rooms Occupied": 1.0}, 1.4)
        assert float(re.search(r"bottom:([\d.]+)%", html.split("mixbud")[1]).group(1)) == 100.0


class TestSignedVariance:
    """22: a positive variance carries an explicit + so the direction is unmissable."""

    COLS = pd.MultiIndex.from_tuples([("Today", "Actual"), ("Today", "Variance")])
    DF = pd.DataFrame([[100.0, 25.5], [50.0, -12.25], [10.0, 0.0]],
                      index=["up", "down", "flat"], columns=COLS)
    VAR = [("Today", "Variance")]
    HTML = tables.html_table(DF, variance=VAR)
    STYLED = tables.styled(DF, variance=VAR).to_html()

    def test_a_positive_variance_gains_a_plus(self):
        assert ">+25.50<" in self.HTML

    def test_a_negative_variance_keeps_its_minus(self):
        assert ">-12.25<" in self.HTML

    def test_a_zero_variance_gets_no_sign(self):
        assert ">0.00<" in self.HTML
        assert "+0.00" not in self.HTML

    def test_non_variance_columns_are_left_alone(self):
        assert "+100.00" not in self.HTML

    def test_the_streamlit_tables_match(self):
        assert "+25.50" in self.STYLED
        assert "-12.25" in self.STYLED
        assert "+100.00" not in self.STYLED

    def test_the_sign_survives_integer_formatting(self):
        html = tables.html_table(self.DF, formats={("Today", "Variance"): "int"},
                                 variance=self.VAR)
        assert ">+26<" in html or ">+25<" in html

    def test_the_sign_survives_percentage_formatting(self):
        df = pd.DataFrame([[0.5, 0.021]], index=["x"], columns=self.COLS)
        html = tables.html_table(df, formats={("Today", "Variance"): "pct"},
                                 variance=self.VAR)
        assert ">+2.1%<" in html

    def test_colouring_still_applies(self):
        assert 'class="pos">+25.50' in self.HTML
        assert 'class="neg">-12.25' in self.HTML

    def test_a_missing_value_is_still_blank(self):
        df = pd.DataFrame([[1.0, None]], index=["x"], columns=self.COLS)
        assert "&nbsp;" in tables.html_table(df, variance=self.VAR)

    def test_the_helper_is_reusable(self):
        assert tables.signed(5.0) == "+5.00"
        assert tables.signed(-5.0) == "-5.00"
        assert tables.signed(0.0) == "0.00"
        assert tables.signed(None) == "-"


class TestLegendCentring:
    """The key and its hint sit centred under the bar."""

    HTML = tables.mix_legend(note="Hover a band for its exact share.")
    SRC = open("dashboard/tabs/dor_detail.py", encoding="utf8").read()

    def test_the_swatches_are_centred(self):
        rule = self.HTML.split(".mixlegend {")[1].split("}")[0]
        assert "justify-content:center" in rule

    def test_the_note_is_centred(self):
        rule = self.HTML.split(".mixnote {")[1].split("}")[0]
        assert "text-align:center" in rule

    def test_the_note_is_rendered_when_given(self):
        assert "Hover a band for its exact share." in self.HTML

    def test_no_note_block_when_none_is_given(self):
        assert 'class="mixnote"' not in tables.mix_legend()

    def test_the_tab_passes_the_note_through_the_legend(self):
        assert "mix_legend(note=" in self.SRC

    def test_the_tab_no_longer_uses_a_left_aligned_caption_for_it(self):
        assert 'st.caption("Hover' not in self.SRC

    def test_the_note_text_is_escaped(self):
        assert "&amp;" in tables.mix_legend(note="A & B")


class TestAllTablesUseTheHtmlRenderer:
    """Items 2-4: one renderer everywhere, so every table is centred, full height,
    brand-coloured and highlights its totals."""

    import pathlib
    SRCS = {p.name: p.read_text(encoding="utf8")
            for p in pathlib.Path("dashboard/tabs").glob("*.py")}

    def test_no_tab_still_uses_the_scrolling_widget(self):
        for name, src in self.SRCS.items():
            assert "tables.show(" not in src, name

    def test_no_tab_pins_a_pixel_height(self):
        for name, src in self.SRCS.items():
            assert "height=6" not in src and "height=5" not in src, name

    def test_the_occupancy_note_is_gone(self):
        for name, src in self.SRCS.items():
            assert "note_omitted" not in src, name
        assert not hasattr(tables, "note_omitted")


class TestAutoTotalHighlight:
    def test_a_total_row_is_detected_without_being_named(self):
        df = pd.DataFrame({"A": [1.0, 2.0]}, index=["Rooms", "Total Rooms"])
        assert 'class="tot"' in tables.html_table(df)

    def test_a_multi_index_total_is_detected(self):
        idx = pd.MultiIndex.from_tuples([("DIRECT", "Pickup"), ("TOTAL", "Pickup")])
        df = pd.DataFrame({"A": [1.0, 2.0]}, index=idx)
        assert 'class="tot"' in tables.html_table(df)

    def test_an_ordinary_row_is_not_highlighted(self):
        df = pd.DataFrame({"A": [1.0]}, index=["Rooms"])
        assert 'class="tot"' not in tables.html_table(df)

    def test_an_explicit_list_still_wins(self):
        df = pd.DataFrame({"A": [1.0, 2.0]}, index=["Rooms", "Total Rooms"])
        assert 'class="tot"' not in tables.html_table(df, total_rows=[])


class TestMultiIndexRows:
    IDX = pd.MultiIndex.from_tuples([("DIRECT", "Cancellations"), ("DIRECT", "Pickup"),
                                     ("OTA", "Cancellations")])
    HTML = tables.html_table(pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=IDX))

    def test_a_tuple_never_renders_raw(self):
        body = self.HTML.split("<tbody>")[1]
        assert "('DIRECT'" not in body and "&#x27;" not in body

    def test_the_first_level_spans_its_rows(self):
        assert 'rowspan="2"' in self.HTML

    def test_both_levels_are_shown(self):
        body = self.HTML.split("<tbody>")[1]
        assert ">DIRECT<" in body and ">Cancellations<" in body


class TestRowDateFormat:
    def test_a_date_row_reads_as_short_day_and_month(self):
        from datetime import date as _d
        df = pd.DataFrame({"A": [1.0]}, index=[_d(2026, 8, 3)])
        assert ">Mon 03 Aug 26<" in tables.html_table(df)

    def test_the_format_is_declared_in_one_place(self):
        assert tables.ROW_DATE_FORMAT == "%a %d %b %y"

    def test_the_month_is_never_ambiguous(self):
        from datetime import date as _d
        df = pd.DataFrame({"A": [1.0]}, index=[_d(2026, 3, 8)])
        assert ">Sun 08 Mar 26<" in tables.html_table(df)

    def test_a_non_date_label_is_untouched(self):
        df = pd.DataFrame({"A": [1.0]}, index=["Total"])
        assert ">Total<" in tables.html_table(df)


class TestVarianceNotesUnderTables:
    import pathlib
    SRC = pathlib.Path("dashboard/tabs/variance.py").read_text(encoding="utf8")

    def test_the_daily_note_follows_its_table(self):
        body = self.SRC.split("Daily Variance")[1]
        assert body.index("show_html") < body.index("footnote(*NOTES_DAILY)")

    def test_the_segment_note_follows_its_table(self):
        body = self.SRC.split("Breakdown By Date")[1]
        assert body.index("show_html") < body.index("footnote(*NOTES_SEGMENT)")

    def test_neither_note_sits_under_the_heading_any_more(self):
        assert 'tables.section(f"Daily Variance — {month_label}")' in self.SRC
        assert 'tables.section(f"Breakdown By Date — {month_label}")' in self.SRC


class TestBuildStamp:
    """A visible marker of which code the running server actually loaded."""

    def test_it_reports_a_time(self):
        from dashboard.ui import theme
        import re
        assert re.match(r"\d{2} \w{3} \d{4} \d{2}:\d{2}", theme.build_stamp())

    def test_it_tracks_the_newest_dashboard_file(self):
        from dashboard.ui import theme
        import pathlib
        from datetime import datetime
        newest = max(f.stat().st_mtime for f in pathlib.Path("dashboard").rglob("*.py"))
        assert theme.build_stamp() == \
            datetime.fromtimestamp(newest).strftime("%d %b %Y %H:%M")

    def test_the_header_shows_it(self):
        import inspect
        from dashboard.ui import theme
        assert "build_stamp()" in inspect.getsource(theme.header)

    def test_the_caption_says_what_the_time_means(self):
        import inspect
        from dashboard.ui import theme
        source = inspect.getsource(theme.header)
        assert "Template Updated" in source
        assert "code {build_stamp" not in source


class TestFrozenHeader:
    """10: the header pins to the top as the page scrolls."""

    CSS = tables.HTML_CSS

    def test_the_header_is_sticky(self):
        rule = self.CSS.split("table.dor thead th {")[1].split("}")[0]
        assert "position:sticky" in rule

    def test_the_first_header_row_pins_below_streamlits_toolbar(self):
        assert "thead tr:first-child th { top:var(--dor-top, 0px); }" in self.CSS

    def test_a_second_header_row_pins_below_the_first(self):
        assert "calc(var(--dor-top, 0px) + var(--dor-hdr))" in self.CSS

    def test_the_offset_falls_back_to_zero_without_the_theme(self):
        assert "var(--dor-top, 0px)" in self.CSS

    def test_the_header_draws_above_the_cells(self):
        rule = self.CSS.split("table.dor thead th {")[1].split("}")[0]
        assert "z-index" in rule

    def test_the_wrapper_no_longer_scrolls(self):
        # a scroll box would trap the sticky header inside it and add a second scrollbar
        rule = self.CSS.split(".dor-wrap {")[1].split("}")[0]
        assert "overflow" not in rule


class TestLastYearShading:
    """11: ST-LY and YoY columns sit on a light grey."""

    COLS = pd.MultiIndex.from_tuples(
        [("Revenue", "Today"), ("Revenue", "ST-LY"), ("Revenue", "YoY")])
    HTML = tables.html_table(pd.DataFrame([[1.0, 2.0, 3.0]], index=["Rooms"], columns=COLS))

    def test_st_ly_is_shaded(self):
        assert tables._is_shaded(("Revenue", "ST-LY"))

    def test_yoy_is_shaded(self):
        assert tables._is_shaded(("Revenue", "YoY"))

    def test_a_current_column_is_not_shaded(self):
        assert not tables._is_shaded(("Revenue", "Today"))
        assert not tables._is_shaded(("Today", "Budget"))

    def test_the_variant_spellings_are_caught(self):
        assert tables._is_shaded("STLY")
        assert tables._is_shaded("Variance to ST-LY")

    def test_two_cells_are_shaded_in_the_table(self):
        assert self.HTML.count("shade") >= 2

    def test_the_shade_is_grey(self):
        rule = self.HTML.split("td.shade {")[1].split("}")[0]
        assert "#F1F3F6" in rule

    def test_a_highlighted_row_still_wins_over_the_shade(self):
        css = tables.HTML_CSS
        assert css.index("td.shade") < css.index("table.dor tr.tot th")
        assert css.index("td.shade") < css.index("table.dor tr.sect th")

    def test_the_shading_can_be_overridden(self):
        html = tables.html_table(pd.DataFrame([[1.0, 2.0, 3.0]], index=["Rooms"],
                                              columns=self.COLS), shade_cols=[])
        assert 'class="shade"' not in html


class TestRoomsSoldNote:
    """9: comp and house-use land in Rooms Sold, not Rooms Available."""

    import pathlib
    SRC = pathlib.Path("dashboard/tabs/variance.py").read_text(encoding="utf8")

    def test_the_note_names_rooms_sold(self):
        assert "Rooms Sold excludes complimentary" in self.SRC

    def test_the_old_wording_is_gone(self):
        assert "Rooms Available" not in self.SRC.split("NOTES")[-1][:200]

    def test_the_note_is_true_of_the_grid(self):
        # the daily grid sums every segment, so comp and house-use are in Rooms Sold
        from dashboard.tabs import variance as v
        import inspect
        assert "metrics.daily(af, as_of" in inspect.getsource(v.build_daily)


class TestToolbarOffset:
    """Streamlit's fixed toolbar covered the frozen headers, so it is hidden outright."""

    from dashboard.ui import theme as _theme
    CSS = _theme.CSS

    def test_the_toolbar_is_hidden(self):
        rule = self.CSS.split('header[data-testid="stHeader"] {')[1].split("}")[0]
        assert "display: none" in rule

    def test_the_offset_is_therefore_zero(self):
        assert "--dor-top: 0rem" in self.CSS

    def test_no_height_is_guessed_for_it_any_more(self):
        assert "2.75rem" not in self.CSS

    def test_the_variable_is_still_published_for_the_tables(self):
        assert "--dor-top" in self.CSS

    def test_the_tables_still_read_it_rather_than_hard_coding_zero(self):
        assert "var(--dor-top, 0px)" in tables.HTML_CSS

    def test_the_page_keeps_breathing_room_at_the_top(self):
        assert "padding-top: 1.25rem" in self.CSS

class TestHeaderRowHeight:
    """The offset for the second header row is only right if the first has a known height."""

    CSS = tables.HTML_CSS
    RULE = tables.HTML_CSS.split("table.dor thead th {")[1].split("}")[0]

    def test_the_height_is_declared_not_assumed(self):
        assert "--dor-hdr: 30px" in self.CSS
        assert "height:var(--dor-hdr)" in self.RULE

    def test_no_pixel_guess_remains_in_the_offset(self):
        assert "29px" not in self.CSS

    def test_padding_and_border_count_inside_that_height(self):
        assert "box-sizing:border-box" in self.RULE

    def test_a_label_cannot_wrap_and_change_the_height(self):
        assert "white-space:nowrap" in self.RULE

    def test_the_text_is_centred_within_the_row(self):
        assert "vertical-align:middle" in self.RULE
        assert "text-align:center" in self.RULE

    def test_the_second_row_offset_is_built_from_the_same_variable(self):
        offset = self.CSS.split("thead tr:nth-child(2) th {")[1].split("}")[0]
        assert "var(--dor-hdr)" in offset
        assert "var(--dor-top" in offset


class TestVarianceSplitRendering:
    """The daily grid is split, and the capacity lines are KPI cards, not a table."""

    import pathlib
    SRC = pathlib.Path("dashboard/tabs/variance.py").read_text(encoding="utf8")

    def test_the_capacity_table_is_gone(self):
        assert "show_html(capacity" not in self.SRC
        assert 'tables.section(f"Capacity' not in self.SRC

    def test_the_capacity_cards_moved_to_the_pickup_tab(self):
        assert "capacity_cards" not in self.SRC
        pick = self.pathlib.Path("dashboard/tabs/pickup.py").read_text(encoding="utf8")
        assert "tables.show_kpis(capacity_cards(av, month))" in pick

    def test_the_main_table_still_renders(self):
        assert "show_html(split_daily(grid, MAIN_GROUPS)" in self.SRC

    def test_the_daily_table_keeps_its_note(self):
        assert "footnote(*NOTES_DAILY)" in self.SRC

    def test_the_cards_carry_no_description(self):
        assert "NOTES_CAPACITY" not in self.SRC
        assert "Month totals, not a daily figure" not in self.SRC

    def test_the_grid_is_built_once_and_reused(self):
        body = self.SRC.split("def render")[1]
        assert body.index("build_daily") < body.index("split_daily")


class TestKpiCards:
    """13: a large current figure with last year beneath it."""

    CARDS = [{"label": "Total Rooms Available", "value": 3038.0, "sub": 2945.0},
             {"label": "Total DFS", "value": 62.0, "sub": 155.0}]
    HTML = tables.kpi_cards(CARDS)

    def test_one_card_per_item(self):
        assert self.HTML.count('class="kpi"') == 2

    def test_the_label_is_shown(self):
        assert ">Total Rooms Available<" in self.HTML

    def test_the_big_number_is_the_current_figure(self):
        assert "<strong>3,038</strong>" in self.HTML

    def test_last_year_sits_underneath(self):
        assert "LY 2,945" in self.HTML

    def test_the_difference_is_shown_and_signed(self):
        assert ">+93<" in self.HTML          # 3,038 - 2,945
        assert ">-93<" in self.HTML          # 62 - 155

    def test_an_increase_and_a_decrease_are_coloured_apart(self):
        assert 'class="pos"' in self.HTML and 'class="neg"' in self.HTML

    def test_a_missing_value_renders_a_dash_not_a_crash(self):
        assert "<strong>-</strong>" in tables.kpi_cards([{"label": "x", "value": None}])

    def test_a_card_without_last_year_shows_no_sub_line(self):
        assert "ST-LY" not in tables.kpi_cards([{"label": "x", "value": 5.0}])

    def test_money_formatting_is_available(self):
        html = tables.kpi_cards([{"label": "x", "value": 1234.5}], fmt=tables.MONEY)
        assert "1,234.50" in html


class TestPickupColours:
    """2.1 and 18-20: the palette narrows to brand blue and its pale tint."""

    CSS = tables.HTML_CSS

    def test_no_column_highlight_is_brand_sand_any_more(self):
        highlights = [r for r in self.CSS.splitlines() if "td.shade" in r]
        assert highlights and not any("#F2E3C6" in r for r in highlights)

    def test_the_data_bar_is_brand_sand(self):
        assert "#F2E3C6" in tables._bar_style(5, 10)

    def test_the_movement_rows_carry_no_highlight(self):
        rule = [r for r in self.CSS.splitlines() if "tr.sub" in r]
        assert rule and not any("background" in r for r in rule)

    def test_the_donut_uses_only_the_two_brand_colours(self):
        for pct in (0.62, 0.95, 1.04):
            ring = tables.donut(pct, "x")
            assert "#2F5D8A" in ring and "#E3EAF2" in ring
            assert "#C62828" not in ring and "#5C8A76" not in ring


class TestNoPercentageColumnWidths:
    """A percent width on a cell fights auto layout and stretches the table to the page.

    width:1% asks the browser to make the column 1% of the table. With table-layout:auto
    and a nowrap label, it grows the table instead of shrinking the column.
    """

    def test_no_cell_is_given_a_percentage_width(self):
        assert "width:1%" not in tables.HTML_CSS

    def test_the_narrow_index_switch_is_gone(self):
        import inspect
        assert "narrow_index" not in inspect.signature(tables.html_table).parameters

    def test_every_table_carries_the_same_class(self):
        import pandas as _pd
        df = _pd.DataFrame({"A": [1.0]}, index=["OTB Today"])
        assert 'class="dor"' in tables.html_table(df)

class TestPerCardFormat:
    """16: rooms are whole numbers, money keeps its pennies, on the same row."""

    CARDS = [{"label": "Rooms Available to Sell", "value": 3038.0, "fmt": tables.INT},
             {"label": "Minimum ARR Required", "value": 92.5}]

    def test_the_card_format_wins_over_the_row_default(self):
        html = tables.kpi_cards(self.CARDS, fmt=tables.MONEY)
        assert ">3,038<" in html

    def test_the_row_default_still_applies_elsewhere(self):
        html = tables.kpi_cards(self.CARDS, fmt=tables.MONEY)
        assert ">92.50<" in html


class TestDonutSize:
    """23: the two rings read from further away."""

    def test_the_default_ring_grew(self):
        import inspect
        assert inspect.signature(tables.donut).parameters["size"].default >= 140


class TestTablesSpanThePage:
    """Tables fill the page width again; auto-fit columns read oddly at this density."""

    # the bare rule, not the one scoped under .dor-wrap.slide
    RULE = tables.HTML_CSS.split(chr(10) + "  table.dor {")[1].split("}")[0]

    def test_the_table_fills_its_container(self):
        assert "width:100%" in self.RULE

    def test_the_columns_are_still_sized_from_the_content(self):
        assert "table-layout:auto" in self.RULE

    def test_no_auto_margins_are_needed_at_full_width(self):
        assert "margin-left:auto" not in self.RULE

    def test_the_wrapper_adds_no_second_scrollbar(self):
        wrap = tables.HTML_CSS.split(".dor-wrap {")[1].split("}")[0]
        assert "overflow" not in wrap


class TestNoBudgetHighlightOnPickup:
    """The budget columns carry no fill; the borders already group them."""

    def test_the_pale_green_column_class_is_gone(self):
        assert "shadek" not in tables.HTML_CSS


class TestEqualColumns:
    """Every data column the same width; the label column takes only its text."""

    DF = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=["Aug Total Last Year"])
    HTML = tables.html_table(DF, equal_cols=True)

    def test_a_colgroup_is_written(self):
        assert "<colgroup>" in self.HTML

    def test_the_label_column_shrinks_to_its_text(self):
        first = self.HTML.split("<colgroup>")[1].split("<col")[1]
        assert "width:1%" in first

    def test_the_data_columns_share_the_rest_evenly(self):
        cols = self.HTML.split("<colgroup>")[1].split("</colgroup>")[0]
        assert cols.count("calc(99% / 3)") == 3

    def test_the_widths_add_up_to_the_whole_table(self):
        """1% for the label plus 99% shared: the table still fills its container."""
        rule = tables.HTML_CSS.split("table.dor {")[1].split("}")[0]
        assert "width:100%" in rule

    def test_it_is_off_by_default(self):
        assert "<colgroup>" not in tables.html_table(self.DF)

    def test_a_grouped_column_table_gets_one_col_per_leaf(self):
        cols = pd.MultiIndex.from_tuples([("X", "a"), ("X", "b"), ("Y", "a")])
        df = pd.DataFrame([[1.0, 2.0, 3.0]], index=["r"], columns=cols)
        html = tables.html_table(df, equal_cols=True)
        assert html.split("<colgroup>")[1].split("</colgroup>")[0].count("<col") == 4


class TestDuplicateIndexLabels:
    """The ETL status table repeats run_at, so a label can name more than one row."""

    DF = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}, index=["same", "same"])

    def test_a_repeated_label_does_not_raise(self):
        """df.loc[label] returns a Series when the label repeats; cells must stay scalar."""
        html = tables.html_table(self.DF)
        assert html.count("<tr") == 3      # one header row plus two body rows

    def test_both_rows_keep_their_own_values(self):
        body = tables.html_table(self.DF).split("<tbody>")[1]
        assert "1.00" in body and "2.00" in body

    def test_a_repeated_label_works_with_a_data_bar(self):
        html = tables.html_table(self.DF, bar_cols=["a"])
        assert "linear-gradient" in html

    def test_text_columns_still_render(self):
        df = pd.DataFrame({"status": ["OK", "ERROR"]}, index=["same", "same"])
        body = tables.html_table(df, default=None).split("<tbody>")[1]
        assert "OK" in body and "ERROR" in body


class TestTheStraySegmentPanelStartsFolded:
    """A warning that opens itself pushes the report down the page every day."""

    SRC = pathlib.Path("dashboard/tabs/dor_detail.py").read_text(encoding="utf8")

    def test_the_panel_is_closed_until_it_is_asked_for(self):
        strip = self.SRC[self.SRC.index("end-of-day segment(s) holding"):]
        assert "expanded=False" in strip[:400]

    def test_nothing_on_the_tab_opens_itself(self):
        assert "expanded=True" not in self.SRC

    def test_the_heading_still_counts_what_is_missing(self):
        assert "do not appear on any line of this report" in self.SRC


class TestTheSummaryCarriesTheGrossLines:
    """Collections and spa deposits are money taken, so they follow the revenue total."""

    SUMMARY = dor.build_summary(GRID)

    def test_collections_are_on_the_summary(self):
        assert "Collections (Gross)" in self.SUMMARY.index

    def test_the_spa_deposit_is_on_the_summary(self):
        assert "Spa Deposit (Gross)" in self.SUMMARY.index

    def test_they_follow_the_grand_total(self):
        rows = list(self.SUMMARY.index)
        assert rows[rows.index("Grand Total Revenue") + 1] == "Collections (Gross)"
        assert rows[rows.index("Collections (Gross)") + 1] == "Spa Deposit (Gross)"

    def test_the_grand_total_is_no_longer_the_last_row(self):
        assert list(self.SUMMARY.index)[-1] == "Spa Deposit (Gross)"

    def test_they_survive_the_percentage_trim(self):
        shown = dd._drop_percent(self.SUMMARY)
        assert "Collections (Gross)" in shown.index

    def test_they_survive_the_tax_trim(self):
        shown = dd.drop_tax_rows(dd._drop_percent(self.SUMMARY), False)
        assert "Spa Deposit (Gross)" in shown.index
