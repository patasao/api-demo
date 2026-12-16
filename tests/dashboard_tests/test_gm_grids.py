"""The typed-in tables that the GM Email master template adds."""

from datetime import date

import pandas as pd

from dashboard.core import gm_grids

AS_OF = date(2026, 11, 3)


class TestBlank:
    def test_a_blank_grid_has_one_row_per_template_line(self):
        out = gm_grids.blank(gm_grids.FRIDGE)
        assert len(out) == gm_grids.FRIDGE.rows

    def test_a_blank_grid_carries_every_column(self):
        out = gm_grids.blank(gm_grids.AGED)
        assert list(out.columns) == list(gm_grids.AGED.names)

    def test_every_grid_is_numbered_and_titled(self):
        numbers = [g.number for g in gm_grids.GRIDS]
        assert numbers == ["5", "6", "7", "8", "9"]
        assert all(g.title for g in gm_grids.GRIDS)

    def test_the_keys_are_unique(self):
        keys = [g.key for g in gm_grids.GRIDS]
        assert len(keys) == len(set(keys))


class TestSalesVariance:
    def frame(self, this, last):
        out = gm_grids.blank(gm_grids.FRIDGE)
        out.loc[0, "Net sales this week"] = this
        out.loc[0, "Net sales last week"] = last
        return gm_grids.compute(gm_grids.FRIDGE, out, AS_OF)

    def test_variance_is_this_week_less_last_week(self):
        assert self.frame(150.0, 100.0).loc[0, "Variance"] == 50.0

    def test_variance_percent_is_against_last_week(self):
        assert self.frame(150.0, 100.0).loc[0, "Variance %"] == 0.5

    def test_an_empty_line_stays_empty(self):
        out = self.frame(None, None)
        assert pd.isna(out.loc[0, "Variance"])
        assert pd.isna(out.loc[0, "Variance %"])

    def test_one_side_filled_still_gives_a_variance(self):
        assert self.frame(150.0, None).loc[0, "Variance"] == 150.0

    def test_nothing_last_week_means_no_percentage(self):
        """Dividing by zero is not a rise of any size; the template leaves it blank."""
        assert pd.isna(self.frame(150.0, 0.0).loc[0, "Variance %"])


class TestOutOfOrderDays:
    def days(self, out_date, back_date):
        frame = gm_grids.blank(gm_grids.OUT_OF_ORDER)
        frame.loc[0, "Date out of order"] = out_date
        frame.loc[0, "Expected back online"] = back_date
        return gm_grids.compute(gm_grids.OUT_OF_ORDER, frame, AS_OF).loc[
            0, "Days out of order"]

    def test_days_are_counted_between_the_two_dates(self):
        assert self.days(date(2026, 11, 1), date(2026, 11, 6)) == 5

    def test_no_start_date_means_no_count(self):
        assert pd.isna(self.days(None, date(2026, 11, 6)))

    def test_no_return_date_means_no_count(self):
        assert pd.isna(self.days(date(2026, 11, 1), None))

    def test_a_typed_date_string_is_understood(self):
        assert self.days("2026-11-01", "2026-11-06") == 5


class TestAgeing:
    def band(self, days):
        frame = gm_grids.blank(gm_grids.AGED)
        frame.loc[0, "Invoice date"] = AS_OF - pd.Timedelta(days=days).to_pytimedelta()
        out = gm_grids.compute(gm_grids.AGED, frame, AS_OF)
        return out.loc[0, "Days outstanding"], out.loc[0, "Ageing band"]

    def test_days_outstanding_counts_back_from_the_report_date(self):
        assert self.band(45)[0] == 45

    def test_under_thirty_days(self):
        assert self.band(30)[1] == "Under 30 days"

    def test_thirty_one_to_sixty(self):
        assert self.band(31)[1] == "31-60 days"
        assert self.band(60)[1] == "31-60 days"

    def test_sixty_one_to_ninety(self):
        assert self.band(61)[1] == "61-90 days"
        assert self.band(90)[1] == "61-90 days"

    def test_over_ninety(self):
        assert self.band(91)[1] == "90+ days"

    def test_no_invoice_date_means_no_band(self):
        frame = gm_grids.blank(gm_grids.AGED)
        out = gm_grids.compute(gm_grids.AGED, frame, AS_OF)
        assert pd.isna(out.loc[0, "Days outstanding"])
        assert out.loc[0, "Ageing band"] == ""


class TestTotals:
    def test_a_total_row_is_added_for_the_money_columns(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        frame.loc[0, "Net sales this week"] = 100.0
        frame.loc[1, "Net sales this week"] = 50.0
        out = gm_grids.with_total(gm_grids.FRIDGE, gm_grids.compute(
            gm_grids.FRIDGE, frame, AS_OF))
        assert out.index[-1] == "Total"
        assert out.loc["Total", "Net sales this week"] == 150.0

    def test_a_grid_with_no_totals_gets_no_total_row(self):
        out = gm_grids.with_total(gm_grids.OUT_OF_ORDER, gm_grids.compute(
            gm_grids.OUT_OF_ORDER, gm_grids.blank(gm_grids.OUT_OF_ORDER), AS_OF))
        assert "Total" not in list(out.index)

    def test_text_columns_are_left_out_of_the_total(self):
        frame = gm_grids.blank(gm_grids.CHARGEBACKS)
        frame.loc[0, "Amount"] = 25.0
        frame.loc[0, "Reason"] = "duplicate charge"
        out = gm_grids.with_total(gm_grids.CHARGEBACKS, gm_grids.compute(
            gm_grids.CHARGEBACKS, frame, AS_OF))
        assert out.loc["Total", "Amount"] == 25.0
        assert out.loc["Total", "Reason"] == ""


class TestStorage:
    def test_a_grid_survives_a_round_trip(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        frame.loc[0, "Fridge / location"] = "lobby"
        frame.loc[0, "Net sales this week"] = 12.5
        back = gm_grids.from_json(gm_grids.to_json(frame, gm_grids.FRIDGE),
                                  gm_grids.FRIDGE)
        assert back.loc[0, "Fridge / location"] == "lobby"
        assert back.loc[0, "Net sales this week"] == 12.5

    def test_nothing_saved_reads_as_a_blank_grid(self):
        back = gm_grids.from_json("", gm_grids.FRIDGE)
        assert len(back) == gm_grids.FRIDGE.rows

    def test_rubbish_reads_as_a_blank_grid_rather_than_raising(self):
        back = gm_grids.from_json("{not json", gm_grids.FRIDGE)
        assert len(back) == gm_grids.FRIDGE.rows

    def test_an_older_save_missing_a_column_is_filled_in(self):
        back = gm_grids.from_json('[{"Fridge / location": "bar"}]', gm_grids.FRIDGE)
        assert list(back.columns) == list(gm_grids.FRIDGE.names)
        assert len(back) == gm_grids.FRIDGE.rows

    def test_computed_columns_are_not_stored(self):
        frame = gm_grids.compute(gm_grids.FRIDGE, gm_grids.blank(gm_grids.FRIDGE), AS_OF)
        assert "Variance" not in gm_grids.to_json(frame, gm_grids.FRIDGE)


class TestEditorState:
    def test_an_edit_is_folded_into_the_saved_grid(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        state = {"edited_rows": {1: {"Fridge / location": "spa"}}}
        out = gm_grids.apply_edits(frame, state)
        assert out.loc[1, "Fridge / location"] == "spa"

    def test_no_state_leaves_the_grid_alone(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        assert gm_grids.apply_edits(frame, None).equals(frame)

    def test_an_unknown_column_is_ignored(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        out = gm_grids.apply_edits(frame, {"edited_rows": {0: {"Nope": 1}}})
        assert list(out.columns) == list(gm_grids.FRIDGE.names)

    def test_a_row_beyond_the_grid_is_ignored(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        out = gm_grids.apply_edits(frame, {"edited_rows": {99: {"Variance": 1}}})
        assert len(out) == gm_grids.FRIDGE.rows


class TestDisplay:
    def test_money_is_shown_to_two_decimals(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        frame.loc[0, "Net sales this week"] = 1234.5
        out = gm_grids.for_display(gm_grids.FRIDGE, gm_grids.compute(
            gm_grids.FRIDGE, frame, AS_OF))
        assert out.loc[0, "Net sales this week"] == "1,234.50"

    def test_a_percentage_is_shown_with_a_sign(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        frame.loc[0, "Net sales this week"] = 150.0
        frame.loc[0, "Net sales last week"] = 100.0
        out = gm_grids.for_display(gm_grids.FRIDGE, gm_grids.compute(
            gm_grids.FRIDGE, frame, AS_OF))
        assert out.loc[0, "Variance %"] == "50.0%"

    def test_an_empty_cell_shows_as_blank(self):
        out = gm_grids.for_display(gm_grids.FRIDGE, gm_grids.compute(
            gm_grids.FRIDGE, gm_grids.blank(gm_grids.FRIDGE), AS_OF))
        assert out.loc[0, "Net sales this week"] == ""

    def test_a_date_is_shown_day_first(self):
        frame = gm_grids.blank(gm_grids.AGED)
        frame.loc[0, "Invoice date"] = date(2026, 9, 7)
        out = gm_grids.for_display(gm_grids.AGED, gm_grids.compute(
            gm_grids.AGED, frame, AS_OF))
        assert out.loc[0, "Invoice date"] == "07/09/2026"

    def test_an_empty_grid_is_reported_as_empty(self):
        assert gm_grids.is_empty(gm_grids.FRIDGE, gm_grids.blank(gm_grids.FRIDGE))

    def test_one_filled_cell_makes_it_not_empty(self):
        frame = gm_grids.blank(gm_grids.FRIDGE)
        frame.loc[2, "Comments / actions"] = "restocked"
        assert not gm_grids.is_empty(gm_grids.FRIDGE, frame)
