"""dashboard/data: frames and saved inputs."""

import threading
import time

import pandas as pd
import pytest
from datetime import date, datetime, timezone

from dashboard.data import frames
from dashboard.data import inputs


# ---- dashboard_frames ----
# Frame preparation: date parsing, segment mapping, service-charge application.

class TestParseDates:
    def test_parses_iso_dates_as_written_by_to_csv(self):
        got = frames.parse_dates(pd.Series(["2026-08-23", "2026-08-24"]))
        assert list(got) == [pd.Timestamp("2026-08-23"), pd.Timestamp("2026-08-24")]

    def test_parses_day_first_dates_from_the_schema_doc_format(self):
        got = frames.parse_dates(pd.Series(["23/08/2026", "24/08/2026"]))
        assert list(got) == [pd.Timestamp("2026-08-23"), pd.Timestamp("2026-08-24")]

    def test_day_first_is_not_misread_as_month_first(self):
        # 13/08 can only be 13 August; a month-first read would fail or give August 13 anyway,
        # so use 04/08 which is ambiguous and must resolve to 4 August.
        got = frames.parse_dates(pd.Series(["04/08/2026", "13/08/2026"]))
        assert list(got) == [pd.Timestamp("2026-08-04"), pd.Timestamp("2026-08-13")]

    def test_passes_through_values_that_are_already_timestamps(self):
        got = frames.parse_dates(pd.Series([pd.Timestamp("2026-08-23")]))
        assert list(got) == [pd.Timestamp("2026-08-23")]

    def test_unparseable_values_become_nat_rather_than_raising(self):
        got = frames.parse_dates(pd.Series(["not a date"]))
        assert got.isna().all()

    def test_an_empty_series_is_handled(self):
        assert len(frames.parse_dates(pd.Series([], dtype=object))) == 0


RAW_AF = pd.DataFrame({
    "site_id": ["FSRIVER"] * 4,
    "year": [2026] * 4,
    "as_of": ["2026-08-23"] * 4,
    "stay_date": ["2026-08-25", "2026-08-25", "2026-08-26", "2026-08-26"],
    "market_segment": ["DIRECTNC", "SFIND", "UNMAPPED", "DIRECTNC"],
    "rate_plan": ["DIRBB", "SFBB", "XX", "DIRBB"],
    "room_sold": [2, 3, 1, 1],
    "revenue_net": [200.0, 240.0, 50.0, 100.0],
})

MS = pd.DataFrame({
    "site_id": ["FSRIVER", "FSRIVER"],
    "code": ["DIRECTNC", "SFIND"],
    "ms_dor": ["DIRECT", "OTA"],
})


class TestPrepareActualForecast:
    def test_maps_market_segment_codes_to_dor_labels(self):
        got = frames.prepare_actual_forecast(RAW_AF, MS, "FSRIVER", svc_for_rev=1.0)
        assert set(got.loc[got["rate_plan"] == "DIRBB", "ms_dor"]) == {"DIRECT"}
        assert got.loc[got["rate_plan"] == "SFBB", "ms_dor"].iloc[0] == "OTA"

    def test_dates_become_timestamps(self):
        got = frames.prepare_actual_forecast(RAW_AF, MS, "FSRIVER", svc_for_rev=1.0)
        assert got["as_of"].dtype.kind == "M"
        assert got["stay_date"].dtype.kind == "M"

    def test_applies_the_service_charge_multiplier_to_revenue(self):
        got = frames.prepare_actual_forecast(RAW_AF, MS, "FSRIVER", svc_for_rev=1.1)
        assert got["revenue_net"].sum() == pytest.approx(590.0 * 1.1)

    def test_does_not_scale_rooms_sold(self):
        got = frames.prepare_actual_forecast(RAW_AF, MS, "FSRIVER", svc_for_rev=1.1)
        assert got["room_sold"].sum() == 7

    def test_an_unmapped_code_keeps_its_raw_value_so_revenue_is_not_lost(self):
        got = frames.prepare_actual_forecast(RAW_AF, MS, "FSRIVER", svc_for_rev=1.0)
        assert "UNMAPPED" in set(got["ms_dor"])
        assert got["revenue_net"].sum() == pytest.approx(590.0)

    def test_reports_codes_that_have_no_mapping(self):
        assert frames.unmapped_market_segments(RAW_AF, MS, "FSRIVER") == ["UNMAPPED"]

    def test_reports_nothing_when_every_code_maps(self):
        full = MS.copy()
        full.loc[len(full)] = {"site_id": "FSRIVER", "code": "UNMAPPED", "ms_dor": "OTHER"}
        assert frames.unmapped_market_segments(RAW_AF, full, "FSRIVER") == []

    def test_filters_to_the_requested_site(self):
        mixed = pd.concat([RAW_AF, RAW_AF.assign(site_id="OTHER")], ignore_index=True)
        got = frames.prepare_actual_forecast(mixed, MS, "FSRIVER", svc_for_rev=1.0)
        assert len(got) == len(RAW_AF)

    def test_an_empty_input_yields_an_empty_frame_with_the_expected_columns(self):
        got = frames.prepare_actual_forecast(RAW_AF.iloc[0:0], MS, "FSRIVER", svc_for_rev=1.0)
        assert got.empty
        assert {"as_of", "stay_date", "ms_dor", "rate_plan", "room_sold", "revenue_net"} <= set(got.columns)

    def test_numeric_columns_stored_as_text_are_coerced(self):
        raw = RAW_AF.assign(room_sold=RAW_AF["room_sold"].astype(str),
                            revenue_net=RAW_AF["revenue_net"].astype(str))
        got = frames.prepare_actual_forecast(raw, MS, "FSRIVER", svc_for_rev=1.0)
        assert got["room_sold"].sum() == 7
        assert got["revenue_net"].sum() == pytest.approx(590.0)


RAW_AVAIL = pd.DataFrame({
    "site_id": ["FSRIVER", "FSRIVER", "OTHER"],
    "year": [2026, 2026, 2026],
    "stay_date": ["2026-08-25", "2026-08-26", "2026-08-25"],
    "room_sold": [5, 4, 9],
    "comp": [1, 0, 0],
    "house_use": [0, 1, 0],
    "dfs": [2, 3, 0],
    "roos": [1, 0, 0],
    "total_stock": [100, 100, 50],
    "sleepers": [8, 6, 1],
})


class TestPrepareAvailability:
    def test_filters_to_the_site_and_parses_dates(self):
        got = frames.prepare_availability(RAW_AVAIL, "FSRIVER")
        assert len(got) == 2
        assert got["stay_date"].dtype.kind == "M"

    def test_count_columns_are_integers(self):
        got = frames.prepare_availability(RAW_AVAIL, "FSRIVER")
        assert got["total_stock"].sum() == 200
        assert got["dfs"].sum() == 5

    def test_missing_count_columns_default_to_zero(self):
        got = frames.prepare_availability(RAW_AVAIL.drop(columns=["roos"]), "FSRIVER")
        assert got["roos"].sum() == 0


RAW_BUD = pd.DataFrame({
    "site_id": ["FSRIVER", "FSRIVER", "OTHER"],
    "description": ["A", "B", "C"],
    "month": ["2026-08-01", "2026-09-01", "2026-08-01"],
    "sheet": ["RoomBUD MS"] * 3,
    "monthly_budget_accom": [1000.0, 2000.0, 500.0],
    "monthly_budget_rns": [10.0, 20.0, 5.0],
    "monthly_budget": [1000.0, 2000.0, 500.0],
    "eod_segment": ["DIRECT", "OTA", "DIRECT"],
    "year": [2026, 2026, 2026],
})


class TestPrepareMonthlyBudget:
    def test_filters_to_the_site(self):
        got = frames.prepare_monthly_budget(RAW_BUD, "FSRIVER", svc_for_bg=1.0)
        assert len(got) == 2

    def test_applies_the_budget_service_charge_to_the_accommodation_column_only(self):
        got = frames.prepare_monthly_budget(RAW_BUD, "FSRIVER", svc_for_bg=1.1)
        assert got["monthly_budget_accom"].sum() == pytest.approx(3000.0 * 1.1)
        assert got["monthly_budget_rns"].sum() == pytest.approx(30.0)

    def test_leaves_the_total_budget_column_unscaled(self):
        # DOR Detail reads monthly_budget for room counts, which must not carry SVC.
        got = frames.prepare_monthly_budget(RAW_BUD, "FSRIVER", svc_for_bg=1.1)
        assert got["monthly_budget"].sum() == pytest.approx(3000.0)

    def test_month_is_normalised_to_the_first_of_the_month(self):
        raw = RAW_BUD.assign(month=["2026-08-15", "2026-09-30", "2026-08-01"])
        got = frames.prepare_monthly_budget(raw, "FSRIVER", svc_for_bg=1.0)
        assert set(got["month"]) == {pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")}

    def test_blank_budget_values_become_zero(self):
        raw = RAW_BUD.assign(monthly_budget_accom=[None, 2000.0, 500.0])
        got = frames.prepare_monthly_budget(raw, "FSRIVER", svc_for_bg=1.0)
        assert got["monthly_budget_accom"].sum() == pytest.approx(2000.0)


class TestApplySvc:
    FRAME = pd.DataFrame({"revenue_net": [100.0, 200.0], "room_sold": [1, 2]})

    def test_scales_the_money_column(self):
        got = frames.apply_svc(self.FRAME, 1.1)
        assert got["revenue_net"].tolist() == pytest.approx([110.0, 220.0])

    def test_leaves_rooms_untouched(self):
        got = frames.apply_svc(self.FRAME, 1.1)
        assert got["room_sold"].tolist() == [1, 2]

    def test_a_neutral_factor_returns_the_same_object_without_copying(self):
        assert frames.apply_svc(self.FRAME, 1.0) is self.FRAME

    def test_does_not_mutate_the_input(self):
        frames.apply_svc(self.FRAME, 1.1)
        assert self.FRAME["revenue_net"].tolist() == [100.0, 200.0]

    def test_an_empty_frame_is_returned_unchanged(self):
        empty = self.FRAME.iloc[0:0]
        assert frames.apply_svc(empty, 1.1) is empty

    def test_can_scale_a_named_budget_column(self):
        bud = pd.DataFrame({"monthly_budget_accom": [1000.0]})
        got = frames.apply_svc(bud, 1.05, column="monthly_budget_accom")
        assert got["monthly_budget_accom"].iloc[0] == pytest.approx(1050.0)


class TestPrepareEodWhitespace:
    RAW = pd.DataFrame({
        "site_id": ["FSRIVER", "FSRIVER"],
        "stay_date": ["2026-08-10", "2026-08-10"],
        "code": ["MISC", "PARK"],
        "net": [100.0, 50.0], "tax": [20.0, 10.0], "gross": [120.0, 60.0],
    })
    SEG = pd.DataFrame({
        "site_id": ["FSRIVER", "FSRIVER"],
        "code": ["MISC", "PARK"],
        "major_segment": ["Other Income ", "Miscellaneous Revenues"],
        "segment": ["Miscellaneous Others ", " Car Park"],
    })

    def test_segment_labels_are_stripped(self):
        got = frames.prepare_eod(self.RAW, self.SEG, "FSRIVER")
        assert set(got["segment"]) == {"Miscellaneous Others", "Car Park"}

    def test_major_segment_labels_are_stripped(self):
        got = frames.prepare_eod(self.RAW, self.SEG, "FSRIVER")
        assert "Other Income" in set(got["major_segment"])

    def test_an_unmapped_code_leaves_the_segment_empty_not_a_stray_string(self):
        raw = pd.concat([self.RAW, self.RAW.assign(code="GHOST")], ignore_index=True)
        got = frames.prepare_eod(raw, self.SEG, "FSRIVER")
        assert got[got["code"] == "GHOST"]["segment"].isna().all()


# ---- dashboard_inputs ----
# User-input store: upsert semantics, keying, and CSV round-trip.

NOW = datetime(2026, 8, 24, 9, 30, 0)
AS_OF = date(2026, 8, 23)


class TestNormalise:
    def test_an_empty_frame_gains_the_expected_columns(self):
        got = inputs.normalise(pd.DataFrame())
        assert list(got.columns) == ["as_of", "tab", "section", "key", "value", "updated_at"]

    def test_none_is_treated_as_empty(self):
        assert inputs.normalise(None).empty

    def test_missing_columns_are_added(self):
        got = inputs.normalise(pd.DataFrame({"as_of": ["2026-08-23"], "key": ["k"]}))
        assert "value" in got.columns
        assert got["value"].iloc[0] == ""


class TestUpsert:
    def test_adds_a_row_when_the_key_is_new(self):
        got = inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", "12", now=NOW)
        assert len(got) == 1
        assert got["value"].iloc[0] == "12"

    def test_replaces_the_value_when_the_key_already_exists(self):
        df = inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", "12", now=NOW)
        df = inputs.upsert(df, AS_OF, "forecaster", "rooms", "DIRECT", "20", now=NOW)
        assert len(df) == 1
        assert df["value"].iloc[0] == "20"

    def test_the_same_key_on_a_different_as_of_is_a_separate_row(self):
        df = inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", "12", now=NOW)
        df = inputs.upsert(df, date(2026, 8, 22), "forecaster", "rooms", "DIRECT", "9", now=NOW)
        assert len(df) == 2

    def test_the_same_key_in_a_different_section_is_a_separate_row(self):
        df = inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", "12", now=NOW)
        df = inputs.upsert(df, AS_OF, "forecaster", "arr", "DIRECT", "88", now=NOW)
        assert len(df) == 2

    def test_stamps_the_update_time(self):
        got = inputs.upsert(inputs.normalise(None), AS_OF, "gm_email", "commentary", "s1", "hi", now=NOW)
        assert got["updated_at"].iloc[0] == NOW.isoformat(timespec="seconds")

    def test_stores_values_as_text(self):
        got = inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", 12, now=NOW)
        assert got["value"].iloc[0] == "12"

    def test_an_empty_value_is_stored_not_dropped(self):
        got = inputs.upsert(inputs.normalise(None), AS_OF, "gm_email", "commentary", "s1", "", now=NOW)
        assert len(got) == 1
        assert got["value"].iloc[0] == ""


class TestGet:
    DF = inputs.upsert(
        inputs.upsert(inputs.normalise(None), AS_OF, "forecaster", "rooms", "DIRECT", "12", now=NOW),
        AS_OF, "forecaster", "arr", "DIRECT", "88.5", now=NOW,
    )

    def test_returns_the_stored_value(self):
        assert inputs.get(self.DF, AS_OF, "forecaster", "rooms", "DIRECT") == "12"

    def test_returns_the_default_when_the_key_is_absent(self):
        assert inputs.get(self.DF, AS_OF, "forecaster", "rooms", "MICE", default="x") == "x"

    def test_returns_the_default_for_a_different_as_of(self):
        assert inputs.get(self.DF, date(2026, 1, 1), "forecaster", "rooms", "DIRECT", default="x") == "x"

    def test_get_float_parses_numbers(self):
        assert inputs.get_float(self.DF, AS_OF, "forecaster", "arr", "DIRECT") == pytest.approx(88.5)

    def test_get_float_returns_the_default_for_a_missing_key(self):
        assert inputs.get_float(self.DF, AS_OF, "forecaster", "arr", "MICE", default=0.0) == 0.0

    def test_get_float_returns_the_default_for_unparseable_text(self):
        df = inputs.upsert(self.DF, AS_OF, "forecaster", "arr", "OTA", "abc", now=NOW)
        assert inputs.get_float(df, AS_OF, "forecaster", "arr", "OTA", default=-1.0) == -1.0

    def test_get_float_treats_a_blank_value_as_the_default(self):
        df = inputs.upsert(self.DF, AS_OF, "forecaster", "arr", "OTA", "", now=NOW)
        assert inputs.get_float(df, AS_OF, "forecaster", "arr", "OTA", default=7.0) == 7.0

    def test_an_empty_store_returns_the_default(self):
        assert inputs.get(inputs.normalise(None), AS_OF, "t", "s", "k", default="d") == "d"


class TestCsvRoundTrip:
    def test_values_survive_a_write_and_read(self):
        df = inputs.upsert(inputs.normalise(None), AS_OF, "gm_email", "commentary", "s1",
                           "Occupancy held up", now=NOW)
        back = inputs.from_csv_bytes(inputs.to_csv_bytes(df))
        assert inputs.get(back, AS_OF, "gm_email", "commentary", "s1") == "Occupancy held up"

    def test_commas_and_newlines_in_commentary_survive(self):
        text = "Line one, with a comma\nLine two"
        df = inputs.upsert(inputs.normalise(None), AS_OF, "gm_email", "commentary", "s1", text, now=NOW)
        back = inputs.from_csv_bytes(inputs.to_csv_bytes(df))
        assert inputs.get(back, AS_OF, "gm_email", "commentary", "s1") == text

    def test_reading_empty_bytes_yields_an_empty_store(self):
        assert inputs.from_csv_bytes(b"").empty

    def test_reading_garbage_yields_an_empty_store_rather_than_raising(self):
        assert inputs.from_csv_bytes(b"\x00\x01\x02").empty

    def test_as_of_is_written_as_an_iso_date(self):
        df = inputs.upsert(inputs.normalise(None), AS_OF, "t", "s", "k", "v", now=NOW)
        assert "2026-08-23" in inputs.to_csv_bytes(df).decode()
