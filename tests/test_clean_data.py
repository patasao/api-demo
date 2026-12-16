"""Tests for process/api_clean_data.py: missing streams, room stock, block uploads."""

from datetime import datetime
import pandas as pd
import pytest
from io import BytesIO
import pyarrow as pa
import pyarrow.parquet as pq
import json

from process.api_clean_data import Clean
from services import etl_status
from services import etl_status
from services.local_storage import LocalStore
import config
from process.api_extract_data import PMSAPI
from process.api_transform_data import PMSTransform


# ---- clean_skip ----
# Optional streams may be absent; required ones drop the hotel out of the run.

GROUPS = [("FSLAKE", "FSLAKE", 1), ("FSH", "FSRIVER", 4)]


class FakeReader:
    """Returns a frame per stream name; anything absent reads as a missing folder."""

    def __init__(self, present: dict):
        self.present = present

    def read_parquet(self, path, rows=None, cols=None):
        stream = path.rsplit("/", 1)[1]
        frame = self.present.get(stream)
        if frame is None:
            out = pd.DataFrame()
            out.attrs["file_count"] = 0
            return out
        out = frame.copy()
        out.attrs["file_count"] = 1
        return out


def _full() -> dict:
    return {
        "fintransactions": pd.DataFrame([{"data.Details.EntryType": 100}]),
        "statuscodes": pd.DataFrame([{"data.Details.StatusCodeId": 1,
                                      "data.Details.Code": "OK",
                                      "data.Details.AffectsAvailability": True}]),
        "roompicks": pd.DataFrame([{"data.Reference": "IB01"}]),
        "rooms": pd.DataFrame([{"data.Details.SiteId": "FSRIVER",
                                "data.Details.GroupCode": "BEDROOMS",
                                "data.Details.Id": 1,
                                "data.Details.RFlag": False,
                                "data.Details.RoomClass": "ric_NormalBedroom"}]),
        "blockdays": pd.DataFrame([{"Id": 1}]),
        "blockdayuploads": pd.DataFrame([{"Id": 2}]),
        "allotmentsnapshot": pd.DataFrame([{"AllotmentRef": "GA1"}]),
        "allotments": pd.DataFrame([{"AllotmentRef": "GA1"}]),
        "maintenancewindows": pd.DataFrame([{"eventType": "x"}]),
    }


def _cleaner(monkeypatch, present, group_ids=GROUPS):
    monkeypatch.setattr(Clean, "__init__",
                        lambda self, group_ids=None: None)
    cleaner = Clean()
    cleaner.group_ids = group_ids
    cleaner.raw_dir = raw_root
    cleaner.cleaned_df = {}
    cleaner.skipped_sites = []
    cleaner.sp_reader = FakeReader(present)
    return cleaner


@pytest.fixture
def clean_buffer_skip():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


@pytest.mark.usefixtures('clean_buffer_skip')
def test_a_missing_optional_stream_gives_an_empty_frame(monkeypatch):
    present = _full()
    del present["allotments"]
    cleaner = _cleaner(monkeypatch, present, [("FSLAKE", "FSLAKE", 1)])

    out = cleaner.all()

    assert out["FSLAKE_FSLAKE_allotments"].empty
    assert cleaner.skipped_sites == []


@pytest.mark.usefixtures('clean_buffer_skip')
def test_a_missing_optional_stream_records_a_skipped_row(monkeypatch):
    present = _full()
    del present["allotments"]
    cleaner = _cleaner(monkeypatch, present, [("FSLAKE", "FSLAKE", 1)])

    cleaner.all()

    skips = [r for r in etl_status.rows() if r["status"] == etl_status.SKIPPED]
    assert len(skips) == 1
    assert skips[0]["site_id"] == "FSLAKE"
    assert skips[0]["stream"] == "allotments"
    assert skips[0]["step"] == "clean"

    # One fact, one row. read_parquet must not also log a WARNING about the same folder.
    assert [r for r in etl_status.rows() if r["status"] == etl_status.WARNING] == []


@pytest.mark.usefixtures('clean_buffer_skip')
def test_a_missing_required_stream_drops_the_hotel(monkeypatch):
    present = _full()
    del present["fintransactions"]
    cleaner = _cleaner(monkeypatch, present, [("FSLAKE", "FSLAKE", 1)])

    out = cleaner.all()

    assert cleaner.skipped_sites == [("FSLAKE", "FSLAKE")]
    assert not [k for k in out if k.startswith("FSLAKE_")]


@pytest.mark.usefixtures('clean_buffer_skip')
def test_a_dropped_hotel_records_an_error_row(monkeypatch):
    present = _full()
    del present["roompicks"]
    cleaner = _cleaner(monkeypatch, present, [("FSLAKE", "FSLAKE", 1)])

    cleaner.all()

    errors = [r for r in etl_status.rows() if r["status"] == etl_status.ERROR]
    assert errors
    assert "roompicks" in errors[0]["message"]


@pytest.mark.usefixtures('clean_buffer_skip')
def test_one_bad_hotel_does_not_stop_the_others(monkeypatch):
    """FSLAKE has no fintransactions; FSRIVER has everything and must still be cleaned."""
    class PerSite:
        # No shared mutable state: seven threads call this at once per hotel.
        def read_parquet(self, path, rows=None, cols=None):
            _, _, site, stream = path.split("/")
            frames = _full()
            if site == "FSLAKE":
                frames.pop("fintransactions")
            frame = frames.get(stream)
            out = pd.DataFrame() if frame is None else frame.copy()
            out.attrs["file_count"] = 0 if frame is None else 1
            return out

    cleaner = _cleaner(monkeypatch, _full(), GROUPS)
    cleaner.sp_reader = PerSite()

    out = cleaner.all()

    assert cleaner.skipped_sites == [("FSLAKE", "FSLAKE")]
    assert "FSH_FSRIVER_fintrans" in out


@pytest.mark.usefixtures('clean_buffer_skip')
def test_the_dropped_hotel_error_row_names_the_stream(monkeypatch):
    """A blank stream is not merely vague: the Admin tab's filters hide the row."""
    present = _full()
    del present["statuscodes"]
    cleaner = _cleaner(monkeypatch, present, [("FSLAKE", "FSLAKE", 1)])

    cleaner.all()

    errors = [r for r in etl_status.rows() if r["status"] == etl_status.ERROR]
    assert errors
    assert errors[0]["stream"] == "statuscodes"
    assert errors[0]["site_id"] == "FSLAKE"
    assert errors[0]["step"] == "clean"


@pytest.mark.usefixtures('clean_buffer_skip')
def test_an_unreadable_file_drops_only_its_own_hotel(monkeypatch):
    """read_parquet raises RuntimeError on a 503 rather than return partial data. That
    must cost one hotel, not the 24 after it."""
    class OneBadFile:
        def read_parquet(self, path, rows=None, cols=None):
            _, _, site, stream = path.split("/")
            if site == "FSLAKE" and stream == "roompicks":
                raise RuntimeError("Failed to read roompicks-3.parquet: 503")
            frame = _full().get(stream)
            out = pd.DataFrame() if frame is None else frame.copy()
            out.attrs["file_count"] = 0 if frame is None else 1
            return out

    cleaner = _cleaner(monkeypatch, _full(), GROUPS)
    cleaner.sp_reader = OneBadFile()

    out = cleaner.all()

    assert cleaner.skipped_sites == [("FSLAKE", "FSLAKE")]
    assert "FSH_FSRIVER_fintrans" in out
    assert not [k for k in out if k.startswith("FSLAKE_")]


@pytest.mark.usefixtures('clean_buffer_skip')
def test_an_unreadable_file_records_an_attributed_error_row(monkeypatch):
    class OneBadFile:
        def read_parquet(self, path, rows=None, cols=None):
            _, _, site, stream = path.split("/")
            if stream == "rooms":
                raise RuntimeError("Failed to read rooms-1.parquet: 503")
            frame = _full().get(stream)
            out = pd.DataFrame() if frame is None else frame.copy()
            out.attrs["file_count"] = 0 if frame is None else 1
            return out

    cleaner = _cleaner(monkeypatch, _full(), [("FSLAKE", "FSLAKE", 1)])
    cleaner.sp_reader = OneBadFile()

    cleaner.all()

    errors = [r for r in etl_status.rows() if r["status"] == etl_status.ERROR]
    assert errors
    assert errors[0]["site_id"] == "FSLAKE"
    assert errors[0]["step"] == "clean"
    assert "503" in errors[0]["message"]


@pytest.mark.usefixtures('clean_buffer_skip')
def test_an_empty_result_from_a_real_folder_is_not_a_skip(monkeypatch):
    """A row filter that matches nothing must not be mistaken for a missing stream."""
    present = _full()
    present["fintransactions"] = pd.DataFrame(columns=["data.Details.EntryType"])
    cleaner = _cleaner(monkeypatch, present, [("FSH", "FSRIVER", 4)])

    out = cleaner.all()

    assert cleaner.skipped_sites == []
    assert out["FSH_FSRIVER_fintrans"].empty


# ---- no_block_streams_regression ----
# The reported defect: FSLAKE has no allotments folder, and that killed the whole run.
# A real HTTP 404 on the folder listing is what triggers the skip, same as the incident.

STREAMS = ["fintransactions", "statuscodes", "roompicks", "rooms", "blockdays", "maintenancewindows"]


def _frame_for(stream: str) -> pd.DataFrame:
    return {
        "fintransactions": pd.DataFrame([{
            "eventTime": "2026-01-01T00:00:00Z", "data.Details.EntityId": "e1",
            "data.Details.SiteId": "FSLAKE", "data.Details.TransId": "t1",
            "data.Details.AttributableDate": "2026-01-01", "data.Details.EntryType": 100,
            "data.Details.AnalCode": "x", "data.Details.PackageCode": "x",
            "data.Details.BookRef": "x", "data.Details.PaymentCode": "x",
            "data.Details.Status": 0, "data.Details.MarketSourceCode": "x",
            "data.Details.NettTotal": 0.0, "data.Details.TaxTotal": 0.0,
            "data.Details.GrossTotal": 0.0, "data.Details.SourceBookingType": "x",
            "data.Details.RevenueType.Description": "x", "data.Details.SentToEventGrid": False,
        }]),
        "statuscodes": pd.DataFrame([{
            "data.Details.StatusCodeId": 1, "data.Details.Code": "OK",
            "data.Details.AffectsAvailability": True,
        }]),
        "roompicks": pd.DataFrame([{
            "time": "2026-01-01T00:00:00Z", "type": "x", "data.SiteId": "FSLAKE",
            "data.EntityId": "e1", "data.Reference": "IB01",
            "data.RoomPick.RoomBlockRef": "x", "data.RoomPick.CreationDate": "2026-01-01",
            "data.RoomPick.BookingType": "x", "data.RoomPick.StatusCode": "x",
            "data.RoomPick.MediaSource": "x", "data.RoomPick.RateLines": "x",
        }]),
        "rooms": pd.DataFrame([{
            "data.Details.SiteId": "FSLAKE", "data.Details.GroupCode": "BEDROOMS",
            "data.Details.Id": 1, "data.Details.RFlag": False,
            "data.Details.RoomClass": "ric_NormalBedroom",
        }]),
        "blockdays": pd.DataFrame([{
            "EventType": "x", "Id": 1, "Time": "2026-01-01T00:00:00Z",
            "_Time": "2026-01-01T00:00:00Z", "AllotmentRef": "x", "SiteId": "FSLAKE",
            "ForDate": "2026-01-01", "RemainingRooms": 0, "Revenues": 0.0,
            "RoomType.RoomTypeCode": "x", "RoomType.NumberOfAdults": 0,
        }]),
        "maintenancewindows": pd.DataFrame([{
            "eventType": "x", "eventTime": "2026-01-01T00:00:00Z",
            "data.Details.EntityId": "e1", "data.Details.SiteId": "FSLAKE",
            "data.Details.RoomID": "r1", "data.Details.StartDate": "2026-01-01",
            "data.Details.EndDate": "2026-01-01", "data.Details.ActionDescription": "x",
        }]),
    }[stream]


def _parquet_bytes(stream: str) -> bytes:
    table = pa.Table.from_pandas(_frame_for(stream), preserve_index=False)
    buffer = BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


PAYLOADS = {stream: _parquet_bytes(stream) for stream in STREAMS}


# Every stream has a folder except allotments and the two block snapshots: FSLAKE has none.
MISSING = ("allotments", "blockdayuploads", "allotmentsnapshot")


@pytest.fixture
def sp_reader(tmp_path):
    """A local store over a raw folder holding one parquet file per present stream."""
    for stream, payload in PAYLOADS.items():
        if stream not in MISSING:
            folder = tmp_path / "raw" / "FSLAKE" / "FSLAKE" / stream
            folder.mkdir(parents=True)
            (folder / f"{stream}.parquet").write_bytes(payload)
    return LocalStore()


@pytest.fixture
def raw_root(tmp_path):
    return str(tmp_path / "raw")


@pytest.fixture
def clean_buffer_regress():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


@pytest.mark.usefixtures('clean_buffer_regress')
def test_a_hotel_without_blocks_cleans_without_raising(monkeypatch, sp_reader, raw_root):
    monkeypatch.setattr(Clean, "__init__", lambda self, group_ids=None: None)
    cleaner = Clean()
    cleaner.group_ids = [("FSLAKE", "FSLAKE", 1)]
    cleaner.raw_dir = raw_root
    cleaner.cleaned_df = {}
    cleaner.skipped_sites = []
    cleaner.sp_reader = sp_reader

    out = cleaner.all()

    assert cleaner.skipped_sites == []
    assert out["FSLAKE_FSLAKE_allotments"].empty
    assert not out["FSLAKE_FSLAKE_fintrans"].empty


@pytest.mark.usefixtures('clean_buffer_regress')
def test_the_skip_is_visible_in_the_status_rows(monkeypatch, sp_reader, raw_root):
    monkeypatch.setattr(Clean, "__init__", lambda self, group_ids=None: None)
    cleaner = Clean()
    cleaner.group_ids = [("FSLAKE", "FSLAKE", 1)]
    cleaner.raw_dir = raw_root
    cleaner.cleaned_df = {}
    cleaner.skipped_sites = []
    cleaner.sp_reader = sp_reader

    cleaner.all()

    rows = [r for r in etl_status.rows()
            if r["site_id"] == "FSLAKE" and r["stream"] == "allotments"]
    assert rows and rows[0]["status"] == etl_status.SKIPPED


# ---- rooms_function_rooms ----
# Function rooms share GroupCode BEDROOMS with bedrooms, so only RoomClass tells them apart.
# FSPARK's Cabaret Bar made total_stock 90 instead of 89.

def _room(room_id: str, room_class: str, rflag: bool = False) -> dict:
    return {"data.Details.SiteId": "FSPARK", "data.Details.GroupCode": "BEDROOMS",
            "data.Details.Id": room_id, "data.Details.RFlag": rflag,
            "data.Details.RoomClass": room_class}


def _clean(rows: list) -> pd.DataFrame:
    cleaner = object.__new__(Clean)
    cleaner._read_parquet = lambda *args, **kwargs: pd.DataFrame(rows)
    return cleaner.rooms("FSH", "FSPARK")


def test_function_room_is_not_stock():
    out = _clean([_room("101", "ric_NormalBedroom"), _room("102", "ric_NormalBedroom"),
                  _room("CABARETBAR", "ric_FunctionRoom")])
    assert out["total_stock"].tolist() == [2]


def test_rflag_room_is_still_excluded():
    out = _clean([_room("101", "ric_NormalBedroom"), _room("102", "ric_NormalBedroom", True)])
    assert out["total_stock"].tolist() == [1]


def test_room_class_is_read():
    seen = {}
    cleaner = object.__new__(Clean)

    def fake_read(*args, cols=None, **kwargs):
        seen["cols"] = cols
        return pd.DataFrame([_room("101", "ric_NormalBedroom")])

    cleaner._read_parquet = fake_read
    cleaner.rooms("FSH", "FSPARK")
    assert "data.Details.RoomClass" in seen["cols"]


# ---- block_uploads ----
# the PMS loaded every existing block into its snapshot on 23 Jun 2025 as BlockDayUpload
# records, which the event history never sends. A block created before the history began and

GROUP, SITE = "GRP", "SITE1"
UPLOADED = "2025-06-23T12:38:53Z"
REVENUE = json.dumps([{"RevenueType": "Accommodation", "Nett": 162.48},
                      {"RevenueType": "Food", "Nett": 169.98}])


# ── fetching ────────────────────────────────────────────────────────────

def test_the_uploads_are_a_configured_optional_snapshot():
    assert "blockdayuploads" in config.pms['url_compo']["BlobUris"]
    assert "blockdayuploads" in etl_status.OPTIONAL_STREAMS


def test_the_upload_records_are_carved_out_of_the_blockdays_snapshot():
    api = object.__new__(PMSAPI)
    api.BASE_URL, api.headers, api._session = "https://api", {}, None
    seen = {}
    api._headers = lambda group_id: {}
    api.connect_api = lambda url, headers, session=None: seen.setdefault("url", url) and {"snapshot": "blob"}
    api._fetch_event_logs = lambda urls, headers: pa.table({
        "EventType": ["BlockDayUpload", "BlockDayUpdated", "BlockDayDeleted"], "Id": [1, 2, 3]})

    table = api.get_data("BlobUris", "blockdayuploads", GROUP, SITE)

    assert seen["url"] == f"https://api/BlobUris/blockdays/{GROUP}/{SITE}"
    assert table.column("EventType").to_pylist() == ["BlockDayUpload"]


def test_clean_reads_the_uploads_from_their_own_folder(monkeypatch):
    clean = object.__new__(Clean)
    asked = []
    monkeypatch.setattr(clean, "_read_parquet",
                        lambda g, s, stream, rows=None, cols=None: asked.append(stream) or pd.DataFrame())
    clean.blockday_uploads(GROUP, SITE)
    assert asked == ["blockdayuploads"]


# ── transforming ────────────────────────────────────────────────────────

def _day(ref, day_id, for_date, rooms, *, event="BlockDayUpload", when=UPLOADED) -> dict:
    return {"EventType": event, "Id": day_id, "Time": when, "_Time": when, "AllotmentRef": ref,
            "SiteId": SITE, "ForDate": for_date, "RemainingRooms": rooms, "Revenues": REVENUE,
            "RoomType.RoomTypeCode": "DOUBLE", "RoomType.NumberOfAdults": 2}


def _header(ref, when, status) -> dict:
    return {"SiteId": SITE, "AllotmentRef": ref, "Status": status, "PackageCode": "TOURDBBNC",
            "SourceCode": "TOURSNC", "MediaCode": "DIR", "Time": when}


@pytest.fixture
def f_block(monkeypatch):
    monkeypatch.setattr(config, "as_of_date", datetime(2025, 10, 25))
    monkeypatch.setattr(config, "this_year", datetime(2025, 1, 1))

    def _go(history, uploads, headers, snapshot=()):
        api = object.__new__(PMSTransform)
        api.cleaned_df = {
            f"{GROUP}_{SITE}_allotmentsnapshot": pd.DataFrame(list(snapshot)),
            f"{GROUP}_{SITE}_blockdays": pd.DataFrame(history, columns=list(_day("x", 0, "x", 0))),
            f"{GROUP}_{SITE}_blockdayuploads": pd.DataFrame(uploads),
            f"{GROUP}_{SITE}_allotments": pd.DataFrame(headers),
            f"{GROUP}_{SITE}_statuscodes": pd.DataFrame({"data.Details.StatusCodeId": [9003],
                                                         "data.Details.Code": ["GCONF"]}),
        }
        out = api.blockdays(GROUP, SITE, 2025)
        out["as_of"] = pd.to_datetime(out["as_of"]); out["stay_date"] = pd.to_datetime(out["stay_date"])
        return out

    return _go


def _rooms(out, ref, as_of, night="2025-12-08") -> int:
    rows = out[(out.allotment_ref == ref) & (out.as_of == pd.Timestamp(as_of))
               & (out.stay_date == pd.Timestamp(night))]
    return int(rows.room_sold.sum())


def test_a_block_known_only_from_the_upload_counts_until_it_is_cancelled(f_block):
    """GB300307's case: 27 rooms the PMS counted until 21 Oct 2025, absent from the API."""
    out = f_block([], [_day("GA1", 1, "2025-12-08", 6), _day("GA1", 2, "2025-12-09", 6)],
                  [_header("GA1", "2025-10-21T10:17:08Z", 102)])

    assert _rooms(out, "GA1", "2025-07-01") == 6
    assert _rooms(out, "GA1", "2025-10-20") == 6
    assert _rooms(out, "GA1", "2025-10-21") == 0


def test_it_takes_segment_and_rate_plan_from_its_header(f_block):
    out = f_block([], [_day("GA1", 1, "2025-12-08", 6)], [_header("GA1", "2025-10-21T10:17:08Z", 102)])
    row = out[out.allotment_ref == "GA1"].iloc[0]
    assert (row.market_segment, row.rate_plan, row.media_source) == ("TOURSNC", "TOURDBBNC", "DIR")
    assert row.revenue_net == pytest.approx(162.48)


def test_it_counts_nothing_before_the_upload(f_block):
    out = f_block([], [_day("GA1", 1, "2025-12-08", 6)], [_header("GA1", "2025-10-21T10:17:08Z", 102)])
    assert _rooms(out, "GA1", "2025-06-22") == 0


def test_a_block_cancelled_before_the_upload_stays_cancelled(f_block):
    out = f_block([], [_day("GA1", 1, "2025-12-08", 6)], [_header("GA1", "2025-03-14T10:24:00Z", 102)])
    assert out[out.allotment_ref == "GA1"].empty


def test_the_upload_restates_a_known_block_from_23_june_2025(f_block):
    """GB300230: the history stopped at Aug 2024 and missed later changes; the upload holds
    the block as it really stood on 23 Jun 2025, and the PMS agrees with it."""
    history = [_day("GA2", 50, "2025-12-08", 3, event="BlockDayUpdated", when="2025-05-01T09:00:00Z")]
    uploads = [_day("GA2", 50, "2025-12-08", 9)]
    out = f_block(history, uploads, [_header("GA2", "2025-05-01T09:00:00Z", 9003)])

    assert _rooms(out, "GA2", "2025-06-01") == 3
    assert _rooms(out, "GA2", "2025-10-20") == 9


def test_a_later_history_event_still_overrides_the_upload(f_block):
    history = [_day("GA2", 50, "2025-12-08", 3, event="BlockDayUpdated", when="2025-05-01T09:00:00Z"),
               _day("GA2", 50, "2025-12-08", 5, event="BlockDayUpdated", when="2025-08-01T09:00:00Z")]
    out = f_block(history, [_day("GA2", 50, "2025-12-08", 9)], [_header("GA2", "2025-05-01T09:00:00Z", 9003)])

    assert _rooms(out, "GA2", "2025-07-01") == 9
    assert _rooms(out, "GA2", "2025-10-20") == 5


def test_no_upload_frame_behaves_as_before(f_block, monkeypatch):
    history = [_day("GA2", 50, "2025-12-08", 3, event="BlockDayUpdated", when="2025-05-01T09:00:00Z")]
    out = f_block(history, [], [_header("GA2", "2025-05-01T09:00:00Z", 9003)])
    assert _rooms(out, "GA2", "2025-10-20") == 3


# ── a cancellation the history never received ───────────────────────────

def _snapshot(ref, status, cancelled) -> dict:
    return {"AllotmentRef": ref, "Status": status, "CancelTimeStampUTC": cancelled,
            "PackageCode": "TOURDBBNC", "SourceCode": "TOURSNC", "MediaCode": "DIR"}


def test_the_header_snapshot_is_a_configured_optional_stream():
    assert "allotmentsnapshot" in config.pms['url_compo']["BlobUris"]
    assert "allotmentsnapshot" in etl_status.OPTIONAL_STREAMS
    assert PMSAPI.DERIVED_SNAPSHOTS["allotmentsnapshot"] == ("allotments", None)


def test_a_cancellation_only_the_snapshot_knows_ends_the_block(f_block):
    """GB300269: cancelled six minutes after it was made, the cancel never reached the
    history, and the block showed as live for two years."""
    history = [_day("GA3", 60, "2025-12-08", 27, event="BlockDayUpdated", when="2025-05-01T09:00:00Z")]
    headers = [_header("GA3", "2025-05-01T09:00:00Z", 9003)]
    out = f_block(history, [], headers, [_snapshot("GA3", 102, "2025-08-01T10:00:00Z")])

    assert _rooms(out, "GA3", "2025-07-31") == 27
    assert _rooms(out, "GA3", "2025-08-01") == 0


def test_a_cancellation_the_history_already_has_is_left_alone(f_block):
    history = [_day("GA3", 60, "2025-12-08", 27, event="BlockDayUpdated", when="2025-05-01T09:00:00Z")]
    headers = [_header("GA3", "2025-05-01T09:00:00Z", 9003), _header("GA3", "2025-09-01T10:00:00Z", 102)]
    out = f_block(history, [], headers, [_snapshot("GA3", 102, "2025-09-01T10:00:00Z")])

    assert _rooms(out, "GA3", "2025-08-31") == 27
    assert _rooms(out, "GA3", "2025-09-01") == 0


def test_a_live_block_in_the_snapshot_changes_nothing(f_block):
    history = [_day("GA3", 60, "2025-12-08", 27, event="BlockDayUpdated", when="2025-05-01T09:00:00Z")]
    out = f_block(history, [], [_header("GA3", "2025-05-01T09:00:00Z", 9003)],
                  [_snapshot("GA3", 9003, "None")])
    assert _rooms(out, "GA3", "2025-10-20") == 27


def test_clean_reads_the_header_snapshot_from_its_own_folder(monkeypatch):
    clean = object.__new__(Clean)
    asked = []
    monkeypatch.setattr(clean, "_read_parquet",
                        lambda g, s, stream, rows=None, cols=None: asked.append(stream) or pd.DataFrame())
    clean.allotment_snapshot(GROUP, SITE)
    assert asked == ["allotmentsnapshot"]
