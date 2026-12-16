"""Forecaster tab: the month picker, the period overview and the per-month entry grid."""

import pathlib
from datetime import date

import pandas as pd
import pytest

from dashboard.core import forecast
from dashboard.data import inputs
from dashboard.tabs import forecaster as fc
from dashboard.ui import tables

AS_OF = date(2026, 8, 10)
AUG, SEP = date(2026, 8, 1), date(2026, 9, 1)
SEGMENTS = ["DIRECT", "OTA"]

SRC = pathlib.Path("dashboard/tabs/forecaster.py").read_text(encoding="utf8")
GME = pathlib.Path("dashboard/tabs/gm_email.py").read_text(encoding="utf8")


def store_with(rows):
    df = inputs.normalise(None)
    for as_of, key, value in rows:
        df = inputs.upsert(df, as_of, fc.TAB, fc.SECTION, key, value)
    return df


class TestEntriesAreKeyedByMonth:
    """Each month keeps its own forecast, so the picker changes what you are editing."""

    STORE = store_with([
        (AS_OF, fc.entry_key(AUG, "DIRECT", "rooms"), 70.0),
        (AS_OF, fc.entry_key(AUG, "DIRECT", "arr"), 110.0),
        (AS_OF, fc.entry_key(SEP, "DIRECT", "rooms"), 40.0),
    ])

    def test_the_key_carries_the_month(self):
        assert fc.entry_key(AUG, "DIRECT", "rooms") == "2026-08|DIRECT|rooms"

    def test_august_reads_its_own_figures(self):
        got = fc.load_entries(self.STORE, AS_OF, SEGMENTS, AUG)
        assert got["DIRECT"]["rooms"] == 70.0
        assert got["DIRECT"]["arr"] == 110.0

    def test_september_reads_a_different_figure(self):
        assert fc.load_entries(self.STORE, AS_OF, SEGMENTS, SEP)["DIRECT"]["rooms"] == 40.0

    def test_a_segment_with_nothing_saved_reads_zero(self):
        assert fc.load_entries(self.STORE, AS_OF, SEGMENTS, AUG)["OTA"]["rooms"] == 0.0

    def test_a_legacy_unkeyed_entry_still_loads_for_the_as_of_month(self):
        """Forecasts saved before the month picker existed must not disappear."""
        old = store_with([(AS_OF, "DIRECT|rooms", 55.0)])
        assert fc.load_entries(old, AS_OF, SEGMENTS, AUG)["DIRECT"]["rooms"] == 55.0

    def test_the_legacy_fallback_does_not_leak_into_other_months(self):
        old = store_with([(AS_OF, "DIRECT|rooms", 55.0)])
        assert fc.load_entries(old, AS_OF, SEGMENTS, SEP)["DIRECT"]["rooms"] == 0.0

    def test_a_month_keyed_entry_wins_over_the_legacy_one(self):
        both = store_with([(AS_OF, "DIRECT|rooms", 55.0),
                           (AS_OF, fc.entry_key(AUG, "DIRECT", "rooms"), 70.0)])
        assert fc.load_entries(both, AS_OF, SEGMENTS, AUG)["DIRECT"]["rooms"] == 70.0


class TestEntriesForThePeriodTable:
    """The right-hand table needs every month's entry, not just the chosen one."""

    STORE = store_with([
        (AS_OF, fc.entry_key(AUG, "DIRECT", "rooms"), 70.0),
        (AS_OF, fc.entry_key(SEP, "DIRECT", "rooms"), 40.0),
    ])

    def test_it_returns_one_entry_set_per_month(self):
        got = fc.load_entries_by_month(self.STORE, AS_OF, SEGMENTS, AUG, 3)
        assert set(got) == {AUG, SEP, date(2026, 10, 1)}

    def test_each_month_carries_its_own_numbers(self):
        got = fc.load_entries_by_month(self.STORE, AS_OF, SEGMENTS, AUG, 3)
        assert got[AUG]["DIRECT"]["rooms"] == 70.0
        assert got[SEP]["DIRECT"]["rooms"] == 40.0

    def test_a_month_with_nothing_saved_is_all_zeros(self):
        got = fc.load_entries_by_month(self.STORE, AS_OF, SEGMENTS, AUG, 3)
        assert got[date(2026, 10, 1)]["DIRECT"]["rooms"] == 0.0


class TestPeriodChoices:
    def test_the_right_hand_table_covers_a_fiscal_year(self):
        assert fc.FISCAL_MONTHS == 12

    def test_months_are_labelled_the_short_way(self):
        assert fc.month_label(AUG) == "Aug-2026"


class TestLayout:
    """The four sections, in the order the review asked for."""

    def test_the_as_of_month_caption_is_gone(self):
        assert "Works on the as-of month" not in SRC

    def test_the_overview_has_a_month_picker_and_no_period_picker(self):
        assert '"fc_month"' in SRC
        assert 'fc_period' not in SRC

    def test_the_overview_tables_are_html_not_dataframes(self):
        """st.dataframe adds its own scrollbar and left-aligns; show_html does neither."""
        assert "st.dataframe" not in SRC
        assert SRC.count("tables.show_html") >= 3

    def test_the_period_table_sits_beside_the_month_table(self):
        body = SRC.split("def render")[1]
        assert body.index("build_overview(") < body.index("build_overview_period(")

    def test_the_segment_block_is_bordered_per_segment(self):
        assert "group_lines=True" in SRC

    def test_there_are_three_charts_one_per_measure(self):
        assert 'PACE_MEASURES' in SRC
        assert fc.PACE_MEASURES == (("revenue", "Room Revenue"), ("rooms", "Room Sold"),
                                    ("arr", "ARR"))

    def test_the_chart_lines_use_the_brand_colours(self):
        assert fc.PACE_COLOURS == {"This Year": "#2F5D8A", "Last Year": "#D9D9D9",
                                   "Budget": "#F2E3C6"}

    def test_the_entry_grid_offers_a_month_per_row(self):
        assert "month_column(choices)" in GME
        assert fc.MONTH_COL == "Month/Year"

    def test_the_entry_section_left_this_tab(self):
        assert "Forecast Entry" not in SRC
        assert "data_editor" not in SRC

    def test_every_section_follows_the_chosen_month(self):
        body = SRC.split("def render")[1]
        for call in ("build_overview(", "build_segments(", "build_pace("):
            head = body[body.index(call):body.index(call) + 260]
            assert "month=month" in head, call


class TestOverviewPresentation:
    """The overview reads as four blocks, with no stray total highlight."""

    def test_the_rooms_available_row_is_not_treated_as_a_total(self):
        """It starts with the word Total but it is an ordinary line."""
        from dashboard.ui import tables
        df = pd.DataFrame({"Value": [1.0]}, index=["Total Rooms Available to Sell"])
        assert "tot" not in tables.html_table(df, total_rows=[]).split("<tbody>")[1]

    def test_the_tab_switches_the_auto_total_detection_off(self):
        assert "total_rows=[]" in SRC

    def test_a_line_opens_each_measure_block(self):
        assert fc.OVERVIEW_BORDERS == ("Current Total Rooms Sold", "Forecasted ARR",
                                       "Forecasted RevPAR", "Forecasted Room Revenue")

    def test_the_borders_are_real_rows_of_the_table(self):
        from dashboard.core import forecast
        for row in fc.OVERVIEW_BORDERS:
            assert row in forecast.OVERVIEW_ORDER

    def test_the_renderer_draws_a_line_above_each_named_row(self):
        from dashboard.ui import tables
        df = pd.DataFrame({"Value": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
        body = tables.html_table(df, border_rows=["b"]).split("<tbody>")[1]
        assert body.count("gtop") == 1

    def test_border_rows_are_off_by_default(self):
        from dashboard.ui import tables
        df = pd.DataFrame({"Value": [1.0]}, index=["a"])
        assert "gtop" not in tables.html_table(df).split("<tbody>")[1]


class TestChartsAndEntry:
    def test_the_charts_are_still_large_enough_to_read(self):
        """Three across caps the size; below this the day axis stops being legible."""
        assert fc.CHART_HEIGHT >= 320

    def test_every_legend_is_centred(self):
        pace = pd.DataFrame({"This Year": [1.0], "Last Year": [1.0], "Budget": [1.0]},
                            index=[1])
        fig = fc._pace_chart(pace, AUG, "Room Revenue")
        assert fig.layout.legend.x == 0.5
        assert fig.layout.legend.xanchor == "center"

    def test_the_segment_column_is_configured(self):
        assert '"_index"' in GME


class TestLastSavedStamp:
    """Every entry already carries an updated_at, so the newest one dates the forecast."""

    from datetime import datetime, timezone

    def _dt(self, *args):
        return self.datetime(*args, tzinfo=self.timezone.utc)

    def store(self, rows):
        df = inputs.normalise(None)
        for key, value, when in rows:
            df = inputs.upsert(df, AS_OF, fc.TAB, fc.SECTION, key, value, now=when)
        return df

    def test_it_reads_the_newest_entry_of_that_month(self):
        st_ = self.store([
            (fc.entry_key(AUG, "DIRECT", "rooms"), 70.0, self._dt(2026, 8, 30, 9, 0)),
            (fc.entry_key(AUG, "OTA", "rooms"), 20.0, self._dt(2026, 8, 31, 14, 52)),
        ])
        assert fc.last_saved(st_, AS_OF, AUG) == self._dt(2026, 8, 31, 14, 52)

    def test_another_month_does_not_count(self):
        st_ = self.store([
            (fc.entry_key(AUG, "DIRECT", "rooms"), 70.0, self._dt(2026, 8, 30, 9, 0)),
            (fc.entry_key(SEP, "DIRECT", "rooms"), 40.0, self._dt(2026, 8, 31, 14, 52)),
        ])
        assert fc.last_saved(st_, AS_OF, AUG) == self._dt(2026, 8, 30, 9, 0)

    def test_a_month_never_saved_has_no_stamp(self):
        st_ = self.store([(fc.entry_key(SEP, "DIRECT", "rooms"), 40.0,
                           self._dt(2026, 8, 31, 14, 52))])
        assert fc.last_saved(st_, AS_OF, AUG) is None

    def test_an_empty_store_has_no_stamp(self):
        assert fc.last_saved(inputs.normalise(None), AS_OF, AUG) is None

    def test_a_legacy_entry_dates_the_as_of_month(self):
        st_ = self.store([("DIRECT|rooms", 55.0, self._dt(2026, 8, 20, 8, 0))])
        assert fc.last_saved(st_, AS_OF, AUG) == self._dt(2026, 8, 20, 8, 0)

    def test_the_legacy_entry_does_not_date_another_month(self):
        st_ = self.store([("DIRECT|rooms", 55.0, self._dt(2026, 8, 20, 8, 0))])
        assert fc.last_saved(st_, AS_OF, SEP) is None

    def test_the_stamp_names_its_zone(self):
        assert fc.stamp_text(self._dt(2026, 8, 31, 14, 52)) ==             "Last saved 31 Aug 2026 14:52 UTC"

    def test_a_stamp_written_before_the_zone_was_recorded_reads_as_utc(self):
        """Old rows carry no offset. They came from a UTC server, so read them that way."""
        st_ = self.store([(fc.entry_key(AUG, "DIRECT", "rooms"), 70.0,
                           self.datetime(2026, 8, 30, 9, 0))])
        assert fc.last_saved(st_, AS_OF, AUG) == self._dt(2026, 8, 30, 9, 0)

    def test_never_saved_says_so(self):
        assert fc.stamp_text(None) == "Not saved yet"

    def test_the_tab_shows_the_stamp(self):
        assert "stamp_text(forecaster.last_saved(" in GME


class TestSegmentBlockIsSplit:
    """Two tables: the forecast and its total, then the month-to-date detail below."""

    def test_the_top_table_holds_the_forecast_and_the_total(self):
        assert fc.SEGMENT_TOP == ("Forecast", "Total MTD + Future OTB")

    def test_the_lower_table_holds_the_two_parts(self):
        assert fc.SEGMENT_BOTTOM == ("MTD", "Future OTB")

    def test_splitting_keeps_only_the_named_groups(self):
        import pandas as _pd
        cols = _pd.MultiIndex.from_tuples([("Forecast", "a"), ("MTD", "b")])
        df = _pd.DataFrame([[1.0, 2.0]], index=["r"], columns=cols)
        assert list(fc.split_block(df, ("MTD",)).columns) == [("MTD", "b")]

    def test_the_split_loses_no_column(self):
        import pandas as _pd
        cols = _pd.MultiIndex.from_tuples([("Forecast", "a"), ("MTD", "b")])
        df = _pd.DataFrame([[1.0, 2.0]], index=["r"], columns=cols)
        top = fc.split_block(df, fc.SEGMENT_TOP)
        bottom = fc.split_block(df, fc.SEGMENT_BOTTOM)
        assert len(top.columns) + len(bottom.columns) == len(df.columns)

    def test_the_split_keeps_every_row(self):
        import pandas as _pd
        cols = _pd.MultiIndex.from_tuples([("Forecast", "a"), ("MTD", "b")])
        df = _pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["r", "s"], columns=cols)
        assert list(fc.split_block(df, fc.SEGMENT_TOP).index) == ["r", "s"]

    def test_the_tab_draws_both(self):
        body = SRC.split("def render")[1]
        assert "split_block(block, groups)" in body
        assert "(SEGMENT_TOP, SEGMENT_BOTTOM)" in body


class TestSquareCharts:
    def test_the_chart_is_as_wide_as_it_is_tall(self):
        pace = pd.DataFrame({"This Year": [1.0], "Last Year": [1.0], "Budget": [1.0]},
                            index=[1])
        fig = fc._pace_chart(pace, AUG, "Room Revenue")
        assert fig.layout.width == fig.layout.height == fc.CHART_HEIGHT

    def test_the_page_does_not_stretch_it_back_out(self):
        assert 'st.plotly_chart(_pace_chart' in SRC
        assert 'width="content"' in SRC


class TestPaceLayout:
    """Three squares across one row, each with its legend underneath."""

    PACE = pd.DataFrame({"This Year": [1.0], "Last Year": [1.0], "Budget": [1.0]}, index=[1])

    def test_the_legend_sits_below_the_plot(self):
        legend = fc._pace_chart(self.PACE, AUG, "Room Revenue").layout.legend
        assert legend.y < 0
        assert legend.yanchor == "top"

    def test_the_legend_is_centred_under_it(self):
        legend = fc._pace_chart(self.PACE, AUG, "Room Revenue").layout.legend
        assert legend.x == 0.5 and legend.xanchor == "center"

    def test_the_legend_still_runs_horizontally(self):
        assert fc._pace_chart(self.PACE, AUG, "Room Revenue").layout.legend.orientation == "h"

    def test_room_is_left_below_the_plot_for_it(self):
        fig = fc._pace_chart(self.PACE, AUG, "Room Revenue")
        assert fig.layout.margin.b >= 55

    def test_the_margins_do_not_eat_the_plot(self):
        """At this size the chrome must stay under a third of the square."""
        fig = fc._pace_chart(self.PACE, AUG, "Room Revenue")
        assert fig.layout.margin.t + fig.layout.margin.b < fc.CHART_HEIGHT / 3

    def test_the_three_charts_share_one_row(self):
        body = SRC.split("def render")[1]
        assert "st.columns(len(PACE_MEASURES))" in body

    def test_three_charts_and_their_gaps_fit_a_narrow_page(self):
        """Streamlit's wide container is about 1100px on a 1280 screen, less two gaps."""
        assert fc.CHART_HEIGHT * 3 + 64 <= 1100

    def test_the_charts_stay_square(self):
        fig = fc._pace_chart(self.PACE, AUG, "Room Revenue")
        assert fig.layout.width == fig.layout.height == fc.CHART_HEIGHT


class TestLedgerForecastEntries:
    """The second entry table: one month-end figure per F&B and minor-department line."""

    def test_the_lines_match_the_overview_rows(self):
        assert fc.LEDGER_LINES == ["Food Revenue", "Beverage Revenue", "Other F&B Revenue",
                                   "Spa Revenue", "Laundry", "Limousine", "Car Park",
                                   "Miscellaneous/Others"]

    def test_the_key_carries_the_month(self):
        assert fc.ledger_key(AUG, "Spa Revenue") == "2026-08|Spa Revenue"

    def test_it_reads_back_what_was_saved(self):
        store = inputs.upsert(inputs.normalise(None), AS_OF, fc.TAB, fc.LEDGER_SECTION,
                              fc.ledger_key(AUG, "Laundry"), 1250.0)
        assert fc.load_ledger(store, AS_OF, AUG)["Laundry"] == 1250.0

    def test_a_line_never_entered_reads_zero(self):
        store = inputs.normalise(None)
        assert fc.load_ledger(store, AS_OF, AUG)["Spa Revenue"] == 0.0

    def test_every_line_is_present(self):
        assert set(fc.load_ledger(inputs.normalise(None), AS_OF, AUG)) == set(fc.LEDGER_LINES)

    def test_another_month_does_not_leak(self):
        store = inputs.upsert(inputs.normalise(None), AS_OF, fc.TAB, fc.LEDGER_SECTION,
                              fc.ledger_key(AUG, "Laundry"), 1250.0)
        assert fc.load_ledger(store, AS_OF, SEP)["Laundry"] == 0.0

    def test_it_keeps_its_own_section_apart_from_the_rooms_entries(self):
        assert fc.LEDGER_SECTION != fc.SECTION


class TestMonthEntryIsStrict:
    """A month typed by hand must not be written to whatever the picker showed."""

    def test_the_hint_tells_you_how_to_change_it(self):
        assert "double click the Month-Year cell" in GME

    def test_an_unknown_month_is_refused(self):
        from dashboard.tabs import gm_email
        rooms = pd.DataFrame({fc.MONTH_COL: ["Aug-2026"]}, index=["DIRECT"])
        ledger = pd.DataFrame({fc.MONTH_COL: ["nonsense"]}, index=["Laundry"])
        assert gm_email._bad_months(rooms, ledger, ["Aug-2026"]) == ["nonsense"]

    def test_a_listed_month_passes(self):
        from dashboard.tabs import gm_email
        rooms = pd.DataFrame({fc.MONTH_COL: ["Aug-2026"]}, index=["DIRECT"])
        assert gm_email._bad_months(rooms, rooms, ["Aug-2026", "Sep-2026"]) == []

    def test_nothing_is_written_when_a_month_is_wrong(self):
        assert "if bad:" in GME
        assert GME.index("if bad:") < GME.index("updated = store")

    def test_the_review_site_picker_is_half_width(self):
        assert "half, _ = st.columns(2)" in GME
        assert "half.selectbox(\"Review site\"" in GME

    def test_the_two_input_blocks_open_the_tab(self):
        body = GME.split("def render")[1]
        assert body.index("End Month Forecast Entry") < body.index("Top Line Overview")
        assert body.index("Online Reputation") < body.index("Top Line Overview")


class TestSiteListIsSorted:
    def test_the_options_come_back_in_name_order(self):
        from dashboard.ui import filters
        all_hotel = pd.DataFrame({"site_id": ["B", "A"], "hotel_name": ["Zebra", "Apple"]})
        opts = filters._site_options(all_hotel)
        labels = [o.label for o in opts]
        assert labels == sorted(labels, key=str.casefold)


class TestFiscalYearNote:
    def test_the_table_carries_a_note(self):
        assert "st.caption(FISCAL_NOTE)" in SRC

    def test_it_says_the_figures_are_both(self):
        assert "actual" in fc.FISCAL_NOTE and "forecast" in fc.FISCAL_NOTE

    def test_it_is_one_short_sentence(self):
        assert fc.FISCAL_NOTE.count(".") == 1
        assert len(fc.FISCAL_NOTE.split()) <= 12

    def test_it_avoids_jargon(self):
        for word in ("OTB", "snapshot", "as-of", "aggregate"):
            assert word not in fc.FISCAL_NOTE


class TestPaceAxisStartsAtZero:
    """A rate sitting near 100 must not be drawn as if it swings to nothing."""

    PACE = pd.DataFrame({"This Year": [104.0, 106.0], "Last Year": [101.0, 103.0],
                         "Budget": [100.0, 100.0]}, index=[1, 2])

    def chart(self, title):
        return fc._pace_chart(self.PACE, AUG, title)

    def test_the_arr_axis_starts_at_zero(self):
        assert self.chart("ARR").layout.yaxis.rangemode == "tozero"

    def test_the_other_charts_do_too(self):
        for title in ("Room Revenue", "Room Sold"):
            assert self.chart(title).layout.yaxis.rangemode == "tozero"

    def test_the_axis_keeps_its_label(self):
        assert self.chart("ARR").layout.yaxis.title.text == "ARR"


class TestForecasterRevenueLabelsNameTheRooms:
    """The forecaster forecasts rooms, so its revenue lines say which revenue."""

    OVER = forecast.OVERVIEW_ORDER

    def test_the_pace_chart_is_room_revenue(self):
        assert fc.PACE_MEASURES[0] == ("revenue", "Room Revenue")

    def test_the_segment_grid_row_is_room_revenue(self):
        assert forecast.REV == "Room Revenue"

    def test_the_overview_money_lines_name_the_rooms(self):
        for row in ("Forecasted Room Revenue", "Current Room Revenue",
                    "Budgeted Room Revenue", "Last Year Total Room Revenue"):
            assert row in self.OVER

    def test_the_overview_variances_name_the_rooms(self):
        for row in ("Room Revenue Forecast to Current Variance",
                    "Room Revenue Forecast to LY Variance",
                    "Room Revenue Forecast to Budget Variance"):
            assert row in self.OVER

    def test_no_bare_revenue_line_is_left(self):
        assert not [r for r in self.OVER
                    if "Revenue" in r and "Room Revenue" not in r]

    def test_the_revpar_lines_are_untouched(self):
        assert "Forecasted RevPAR" in self.OVER and "Budgeted RevPAR" in self.OVER

    def test_the_border_still_lands_on_the_revenue_block(self):
        assert fc.OVERVIEW_BORDERS[-1] in self.OVER

    def test_every_overview_row_still_has_a_value(self):
        built = forecast.build_overview(pd.DataFrame(), pd.DataFrame(),
                                        pd.DataFrame(), AS_OF, SEGMENTS)
        assert list(built.index) == self.OVER

    def test_the_fb_forecast_lines_keep_their_names(self):
        assert "Food Revenue" in fc.LEDGER_LINES and "Spa Revenue" in fc.LEDGER_LINES


class TestThePaceChartIsFixed:
    """Same as the other tabs: no hover menu, and a scroll moves the page."""

    def test_it_is_drawn_with_the_shared_settings(self):
        assert SRC.count("tables.PLOTLY_CONFIG") == SRC.count("st.plotly_chart")

    def test_it_cannot_be_zoomed(self):
        pace = pd.DataFrame({"This Year": [1.0], "Last Year": [1.0], "Budget": [1.0]},
                            index=[1])
        fig = fc._pace_chart(pace, AUG, "Room Revenue")
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True


def _entry_row() -> str:
    """Everything between the start of the side-by-side row and the Save button."""
    return GME.split("st.container(horizontal=True")[1].split("form_submit_button")[0]


class TestTheEntryFormFitsItsColumns:
    """ARR sat off the right edge of the accommodation grid, behind a sideways scroll."""

    def test_the_accommodation_grid_is_sized_by_its_columns(self):
        """A stretched grid spreads the spare width over the columns, undoing the
        equal widths set on them."""
        rooms = GME.split("gme_rooms_editor")[0]
        assert rooms.rindex('width="content"') > rooms.rindex("st.data_editor")

    def test_neither_grid_is_stretched(self):
        assert 'width="stretch"' not in _entry_row()

    def test_the_form_still_fills_the_page(self):
        assert 'st.form("gme_entry_form", width="stretch")' in GME


class TestTheTwoEntryGridsSitTogether:
    """A column split parked the ledger on the far side of the page, with an empty
    strip between the two grids."""

    def test_they_share_one_horizontal_row(self):
        assert "st.container(horizontal=True" in GME

    def test_neither_side_is_held_in_a_column(self):
        form = GME.split("gme_entry_form")[1].split("form_submit_button")[0]
        assert "st.columns" not in form

    def test_each_side_is_only_as_wide_as_its_grid(self):
        assert _entry_row().count('st.container(width="content")') == 2

    def test_the_gap_between_them_is_named(self):
        from dashboard.tabs import gm_email

        assert gm_email.ENTRY_GAP in ("small", "medium", "large")

    def test_the_old_split_ratio_is_gone(self):
        from dashboard.tabs import gm_email

        assert not hasattr(gm_email, "ENTRY_SPLIT")


class TestTheEntryFormAsksForNetFigures:
    """A gross figure quietly inflates the forecast, so the form says which is wanted."""

    def test_the_note_is_on_the_page(self):
        from dashboard.tabs import gm_email

        assert "Please enter net figures" in GME
        assert "service charge" in gm_email.NET_NOTE

    def test_it_names_what_to_leave_out(self):
        from dashboard.tabs import gm_email

        note = gm_email.NET_NOTE.lower()
        assert "net" in note
        assert "vat" in note and "tax" in note and "service" in note


class TestTheEntryColumnsAreAllOneWidth:
    """Month-Year, Rooms Sold and ARR were each sized to their own content."""

    def _rooms_block(self) -> str:
        return GME.split("gme_rooms_editor")[1].split("**Food, beverage")[0]

    def test_one_width_is_named_for_them_all(self):
        from dashboard.tabs import gm_email

        assert isinstance(gm_email.ENTRY_COL_WIDTH, (int, str))

    def test_the_segment_column_takes_it(self):
        block = self._rooms_block()
        index_cfg = block.split('"_index"')[1].split("forecaster.MONTH_COL")[0]
        assert "ENTRY_COL_WIDTH" in index_cfg

    def test_rooms_sold_takes_it(self):
        block = self._rooms_block()
        assert "ENTRY_COL_WIDTH" in block.split('"Rooms Sold"')[1].split('"ARR"')[0]

    def test_arr_takes_it(self):
        block = self._rooms_block()
        assert "ENTRY_COL_WIDTH" in block.split('"ARR"')[1].split("})")[0]

    def test_the_month_column_takes_it(self):
        block = self._rooms_block()
        month = block.split("month_column(")[1].split(")")[0]
        assert "ENTRY_COL_WIDTH" in month

    def test_the_month_column_can_carry_a_width(self):
        assert fc.month_column(["Jan 2026"], width=123)["width"] == 123

    def test_the_month_column_still_works_without_one(self):
        assert fc.month_column(["Jan 2026"]).get("width") is None

    def test_the_ledger_side_is_left_alone(self):
        ledger = GME.split("gme_ledger_editor")[1].split("form_submit_button")[0]
        assert "ENTRY_COL_WIDTH" not in ledger
