"""Tests for services/etl_status.py: scope, row shape, flush to CSV and the logging handler."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pytest
from datetime import datetime, timedelta
from io import StringIO
import pandas as pd
import logging

from services import etl_status
from services.logger import ContextThreadPoolExecutor
import config
from services.logger import get_logger


# ---- etl_status ----
# The status buffer: scope nesting, thread propagation, and row shape.

@pytest.fixture
def clean_buffer_buffer():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_record_uses_the_active_scope():
    with etl_status.status_scope(step="clean", group_id="FSH", site_id="FSRIVER"):
        with etl_status.status_scope(stream="allotments"):
            etl_status.record(etl_status.SKIPPED, "no allotments data")

    row = etl_status.rows()[0]
    assert row["step"] == "clean"
    assert row["group_id"] == "FSH"
    assert row["site_id"] == "FSRIVER"
    assert row["stream"] == "allotments"
    assert row["status"] == "SKIPPED"
    assert row["message"] == "no allotments data"
    assert row["run_id"] == "2026-08-26T09:00:00"


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_inner_scope_overrides_outer_and_does_not_leak():
    with etl_status.status_scope(site_id="FSRIVER"):
        with etl_status.status_scope(site_id="FSVALLEY"):
            etl_status.record(etl_status.OK)
        etl_status.record(etl_status.OK)

    assert [r["site_id"] for r in etl_status.rows()] == ["FSVALLEY", "FSRIVER"]


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_none_fields_do_not_clear_an_outer_value():
    with etl_status.status_scope(site_id="FSRIVER"):
        with etl_status.status_scope(stream=None):
            etl_status.record(etl_status.OK)

    assert etl_status.rows()[0]["site_id"] == "FSRIVER"


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_scope_crosses_the_context_thread_pool():
    def work():
        etl_status.record(etl_status.OK)

    with etl_status.status_scope(step="clean", site_id="FSRIVER"):
        with ContextThreadPoolExecutor(max_workers=2) as pool:
            pool.submit(work).result()

    assert etl_status.rows()[0]["site_id"] == "FSRIVER"


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_plain_thread_pool_records_without_the_scope():
    """A plain pool loses contextvars; the row must still be written, just untagged."""
    def work():
        etl_status.record(etl_status.OK)

    with etl_status.status_scope(site_id="FSRIVER"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(work).result()

    assert etl_status.rows()[0]["site_id"] == ""


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_record_is_thread_safe():
    def work(i):
        etl_status.record(etl_status.OK, str(i))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(200)))

    assert len(etl_status.rows()) == 200


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_to_frame_has_the_exact_columns_even_when_empty():
    assert list(etl_status.to_frame([]).columns) == etl_status.COLUMNS
    assert len(etl_status.to_frame([])) == 0

    etl_status.record(etl_status.OK)
    assert list(etl_status.to_frame(etl_status.rows()).columns) == etl_status.COLUMNS


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_missing_stream_error_carries_the_identity():
    err = etl_status.MissingStreamError("FSLAKE", "FSLAKE", "fintransactions")
    assert (err.group_id, err.site_id, err.stream) == ("FSLAKE", "FSLAKE", "fintransactions")
    assert "fintransactions" in str(err)


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_a_long_message_is_truncated():
    """A pasted traceback renders as an unreadable blob and inflates the CSV."""
    etl_status.record(etl_status.ERROR, "x" * 5000)

    assert len(etl_status.rows()[0]["message"]) == etl_status.MAX_MESSAGE


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_the_buffer_stops_growing_and_keeps_the_newest(monkeypatch):
    """The Streamlit process attaches a handler and never flushes, so an uncapped
    buffer would grow for as long as the app runs."""
    monkeypatch.setattr(etl_status, "MAX_BUFFER", 10)

    for i in range(25):
        etl_status.record(etl_status.OK, str(i))

    rows = etl_status.rows()
    assert len(rows) == 10
    assert [r["message"] for r in rows] == [str(i) for i in range(15, 25)]


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_normalise_shapes_a_read_back_frame_onto_the_contract():
    import pandas as pd

    raw = pd.DataFrame([{"run_id": "r1", "status": "OK", "source_file": "ETL_status.csv"}])

    out = etl_status.normalise(raw)

    assert list(out.columns) == etl_status.COLUMNS
    assert out["site_id"].iloc[0] == ""


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_normalise_of_an_empty_frame_still_has_the_columns():
    import pandas as pd

    assert list(etl_status.normalise(pd.DataFrame()).columns) == etl_status.COLUMNS


@pytest.mark.usefixtures('clean_buffer_buffer')
def test_stream_classification_is_complete_and_disjoint():
    url_compo = __import__("config").pms["url_compo"]
    all_streams = set(url_compo["BlobUris"]) | set(url_compo["LogUris"])
    known = etl_status.REQUIRED_STREAMS | etl_status.OPTIONAL_STREAMS
    assert all_streams <= known
    assert not (etl_status.REQUIRED_STREAMS & etl_status.OPTIONAL_STREAMS)


# ---- etl_status_flush ----
# Flush merges the buffer into one CSV, keeps 30 days, and never raises.

NOW = datetime(2026, 8, 26, 11, 0, 0)


class FakeReader:
    def __init__(self, frame=None, error=None):
        self.frame = frame if frame is not None else pd.DataFrame()
        self.error = error
        self.path = None

    def read_csv(self, path):
        self.path = path
        if self.error:
            raise self.error
        return self.frame


class FakeWriter:
    def __init__(self, error=None):
        self.error = error
        self.payload = self.dest = self.name = None

    def upload_bytes(self, data, destination_path, file_name):
        if self.error:
            raise self.error
        self.payload, self.dest, self.name = data, destination_path, file_name


class LoggingMissingFileReader:
    """Models a store whose read_csv misses the file: logs via get_logger(), returns empty, never raises."""

    def __init__(self):
        self.path = None
        self._logger = get_logger("test_etl_status_flush.storage_like")

    def read_csv(self, path):
        self.path = path
        self._logger.error(f"Item not found or inaccessible at path '{path}'. Status: 404")
        return pd.DataFrame()


def _written(writer) -> pd.DataFrame:
    return pd.read_csv(StringIO(writer.payload.decode("utf-8")), dtype=str).fillna("")


def _old_row(days):
    stamp = (NOW - timedelta(days=days)).isoformat(timespec="seconds")
    return {"run_id": stamp, "run_at": stamp, "step": "clean", "group_id": "FSH",
            "site_id": "FSRIVER", "stream": "rooms", "status": "OK", "message": ""}


@pytest.fixture
def clean_buffer_flush():
    etl_status.reset(now=NOW)
    yield
    etl_status.reset()


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_writes_the_buffer_to_the_api_folder():
    etl_status.record(etl_status.SKIPPED, "no allotments data", site_id="FSLAKE")
    reader, writer = FakeReader(), FakeWriter()

    assert etl_status.flush(reader=reader, writer=writer, now=NOW) is True

    assert writer.name == "ETL_status.csv"
    assert writer.dest == config.paths["status_dir"]
    out = _written(writer)
    assert list(out.columns) == etl_status.COLUMNS
    assert out.iloc[0]["site_id"] == "FSLAKE"
    assert out.iloc[0]["status"] == "SKIPPED"


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_appends_to_what_is_already_there():
    existing = pd.DataFrame([_old_row(1)])
    etl_status.record(etl_status.OK, site_id="FSVALLEY")
    reader, writer = FakeReader(existing), FakeWriter()

    etl_status.flush(reader=reader, writer=writer, now=NOW)

    out = _written(writer)
    assert len(out) == 2
    assert set(out["site_id"]) == {"FSRIVER", "FSVALLEY"}


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_drops_rows_past_retention():
    existing = pd.DataFrame([_old_row(31), _old_row(29)])
    etl_status.record(etl_status.OK, site_id="FSVALLEY")
    reader, writer = FakeReader(existing), FakeWriter()

    etl_status.flush(reader=reader, writer=writer, now=NOW)

    out = _written(writer)
    assert len(out) == 2
    assert (NOW - timedelta(days=31)).isoformat(timespec="seconds") not in set(out["run_at"])


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_keeps_rows_whose_timestamp_will_not_parse():
    """An unreadable stamp is a bug to see, not a row to delete."""
    broken = dict(_old_row(1), run_at="not a date")
    etl_status.record(etl_status.OK)
    reader, writer = FakeReader(pd.DataFrame([broken])), FakeWriter()

    etl_status.flush(reader=reader, writer=writer, now=NOW)

    assert "not a date" in set(_written(writer)["run_at"])


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_drops_the_source_file_column_read_csv_adds():
    existing = pd.DataFrame([dict(_old_row(1), source_file="ETL_status.csv")])
    etl_status.record(etl_status.OK)
    reader, writer = FakeReader(existing), FakeWriter()

    etl_status.flush(reader=reader, writer=writer, now=NOW)

    assert list(_written(writer).columns) == etl_status.COLUMNS


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_empties_the_buffer_so_a_second_flush_is_a_no_op():
    etl_status.record(etl_status.OK)
    reader, writer = FakeReader(), FakeWriter()

    etl_status.flush(reader=reader, writer=writer, now=NOW)
    assert etl_status.rows() == []

    second = FakeWriter()
    assert etl_status.flush(reader=FakeReader(), writer=second, now=NOW) is True
    assert second.payload is None


@pytest.mark.usefixtures('clean_buffer_flush')
def test_a_missing_file_is_treated_as_empty():
    etl_status.record(etl_status.OK)
    reader = FakeReader(error=RuntimeError("404 itemNotFound"))
    writer = FakeWriter()

    assert etl_status.flush(reader=reader, writer=writer, now=NOW) is True
    assert len(_written(writer)) == 1


@pytest.mark.usefixtures('clean_buffer_flush')
def test_flush_does_not_record_status_rows_logged_by_its_own_storage_io():
    """A miss the store logs (not raises) on the missing file must not seed a phantom row."""
    etl_status.record(etl_status.OK)
    reader, writer = LoggingMissingFileReader(), FakeWriter()

    assert etl_status.flush(reader=reader, writer=writer, now=NOW) is True

    out = _written(writer)
    assert len(out) == 1
    assert set(out["status"]) == {etl_status.OK}
    assert etl_status.rows() == []


@pytest.mark.usefixtures('clean_buffer_flush')
def test_a_failed_upload_returns_false_instead_of_raising():
    etl_status.record(etl_status.OK)
    writer = FakeWriter(error=RuntimeError("503"))

    assert etl_status.flush(reader=FakeReader(), writer=writer, now=NOW) is False


# ---- etl_status_handler ----
# Anything logged at WARNING or above becomes a status row, tagged with the active scope.

@pytest.fixture
def clean_buffer_handler():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


@pytest.fixture
def logger():
    return get_logger("test_handler_module")


@pytest.mark.usefixtures('clean_buffer_handler')
def test_error_becomes_an_error_row_with_the_scope(logger):
    with etl_status.status_scope(step="clean", group_id="FSLAKE", site_id="FSLAKE",
                                 stream="fintransactions"):
        logger.error("required stream 'fintransactions' has no data")

    row = etl_status.rows()[0]
    assert row["status"] == etl_status.ERROR
    assert row["step"] == "clean"
    assert row["site_id"] == "FSLAKE"
    assert row["stream"] == "fintransactions"
    assert "fintransactions" in row["message"]


@pytest.mark.usefixtures('clean_buffer_handler')
def test_warning_becomes_a_warning_row(logger):
    with etl_status.status_scope(step="clean"):
        logger.warning("Schema mismatch - resolving.")

    assert etl_status.rows()[0]["status"] == etl_status.WARNING


@pytest.mark.usefixtures('clean_buffer_handler')
def test_info_is_not_recorded(logger):
    logger.info("Cleaning site")
    assert etl_status.rows() == []


@pytest.mark.usefixtures('clean_buffer_handler')
def test_formatted_message_is_captured(logger):
    logger.error("failed for %s", "FSRIVER")
    assert etl_status.rows()[0]["message"] == "failed for FSRIVER"


@pytest.mark.usefixtures('clean_buffer_handler')
def test_exc_info_does_not_break_the_handler(logger):
    try:
        raise ValueError("boom")
    except ValueError:
        logger.error("wrapped", exc_info=True)

    assert etl_status.rows()[0]["message"] == "wrapped"


@pytest.mark.usefixtures('clean_buffer_handler')
def test_handler_failure_never_breaks_logging(logger, monkeypatch):
    """A broken recorder must not take the pipeline down with it."""
    def explode(*_args, **_kwargs):
        raise RuntimeError("recorder is down")

    monkeypatch.setattr(etl_status, "record", explode)
    logger.error("still logs")  # must not raise


@pytest.mark.usefixtures('clean_buffer_handler')
def test_only_one_handler_is_attached_per_logger():
    first = get_logger("test_handler_once")
    second = get_logger("test_handler_once")
    assert first is second
    handlers = [h for h in first.handlers if isinstance(h, etl_status.StatusHandler)]
    assert len(handlers) == 1
