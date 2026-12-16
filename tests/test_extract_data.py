"""Tests for process/api_extract_data.py: month windows, log fetch retry, timeouts, sanitising, optional streams."""

from datetime import datetime
import pytest
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import requests
import numpy as np
import pandas as pd
import pyarrow as pa

import config
from process.api_extract_data import PMSAPI
from process.api_extract_data import PMSAPI, _build_session
from process import api_extract_data as ed
from process.api_extract_data import ExtractAPIData, PMSAPI
from services import etl_status


# ---- monthly_extract ----
# The daily run fetches one month, not the whole year to date. Early in a month it also
# refreshes the previous one, so an outage spanning the boundary does not lose its tail.

GROUPS = [("FSLAKE", "FSLAKE", 1), ("FSH", "FSRIVER", 4)]


def _api_monthly(groups=GROUPS):
    api = object.__new__(PMSAPI)
    api.groups = groups
    api.from_date = config.dates["this_month_str"]
    api.headers = {"Content-Type": "application/json"}
    return api


# --- which months a run refreshes ---

def test_mid_month_refreshes_only_this_month():
    assert PMSAPI._period_starts(datetime(2026, 8, 20)) == ["2026-08-01"]


def test_the_first_days_of_a_month_also_refresh_the_previous_one():
    """A missed run across the boundary would otherwise lose the old month's tail forever."""
    assert PMSAPI._period_starts(datetime(2026, 8, 3)) == ["2026-07-01", "2026-08-01"]


def test_the_overlap_window_ends_after_the_configured_days():
    last = PMSAPI.OVERLAP_DAYS
    assert len(PMSAPI._period_starts(datetime(2026, 8, last))) == 2
    assert len(PMSAPI._period_starts(datetime(2026, 8, last + 1))) == 1


def test_january_reaches_back_into_the_previous_year():
    assert PMSAPI._period_starts(datetime(2026, 1, 2)) == ["2025-12-01", "2026-01-01"]


def test_march_reaches_back_over_february():
    """A month-length bug would land on 2026-02-28 rather than the 1st."""
    assert PMSAPI._period_starts(datetime(2026, 3, 1)) == ["2026-02-01", "2026-03-01"]


def test_the_default_from_date_is_the_start_of_this_month():
    assert config.dates["this_month_str"].endswith("-01")
    assert _api_monthly().from_date == config.dates["this_month_str"]


# --- the task list ---

def test_every_task_carries_its_own_month(monkeypatch):
    api = _api_monthly()
    seen = []
    monkeypatch.setattr(PMSAPI, "_period_starts",
                        staticmethod(lambda today=None: ["2026-07-01", "2026-08-01"]))
    monkeypatch.setattr(PMSAPI, "_process_one",
                        lambda self, *task: seen.append(task))

    api._extract()

    assert {t[4] for t in seen} == {"2026-07-01", "2026-08-01"}


def test_the_task_count_covers_every_month_stream_and_site(monkeypatch):
    api = _api_monthly()
    seen = []
    monkeypatch.setattr(PMSAPI, "_period_starts",
                        staticmethod(lambda today=None: ["2026-07-01", "2026-08-01"]))
    monkeypatch.setattr(PMSAPI, "_process_one",
                        lambda self, *task: seen.append(task))

    api._extract()

    expected = 2 * len(config.pms['url_compo']["LogUris"]) * len(GROUPS)
    assert len(seen) == expected
    assert {t[0] for t in seen} == {"LogUris"}


# --- the month reaches the URL and the file name ---

def test_the_log_url_asks_for_the_task_s_month():
    url = _api_monthly()._build_url("LogUris", "roompicks", "FSH", "FSRIVER", "2026-07-01")
    assert url.endswith("?from=2026-07-01")


def test_a_blob_url_still_carries_no_from_date():
    url = _api_monthly()._build_url("BlobUris", "statuscodes", "FSH", "FSRIVER", "2026-07-01")
    assert "from=" not in url


def test_the_file_is_named_for_the_task_s_month():
    name = _api_monthly()._file_name("FSRIVER", "roompicks", "LogUris", "2026-07-01")
    assert name == "FSRIVER_roompicks_2026-07-01.parquet"


def test_omitting_the_month_falls_back_to_the_instance_default():
    """The backfill calls _process_one for snapshots without a period of its own."""
    api = _api_monthly()
    api.from_date = "2022-01-01"

    assert api._file_name("FSRIVER", "roompicks", "LogUris") == \
        "FSRIVER_roompicks_2022-01-01.parquet"
    assert api._build_url("LogUris", "roompicks", "FSH", "FSRIVER").endswith("?from=2022-01-01")


def test_a_snapshot_name_ignores_the_month_entirely():
    name = _api_monthly()._file_name("FSRIVER", "statuscodes", "BlobUris", "2026-07-01")
    assert name == "FSRIVER_statuscodes.parquet"


# ---- fetch_single_log_retry ----
# Reproduces the FSH/FSRIVER fintransactions failure: a log file whose body is
# cut short mid-download (IncompleteRead) must be re-fetched, not lost.

RECORD_COUNT = 2000
TRUNCATE_BY = 200458  # bytes withheld, mirroring the production error


def _payload() -> bytes:
    """Gzipped JSONL, served without Content-Encoding — as the real archive does."""
    text = "\n".join(json.dumps({"id": i, "amount": i * 1.5}) for i in range(RECORD_COUNT))
    return gzip.compress(text.encode("utf-8"))


class _TruncatingServer:
    """Serves a body short of its declared Content-Length for the first N attempts."""

    def __init__(self, fail_first: int):
        self.fail_first = fail_first
        self.attempts = 0
        self._lock = threading.Lock()
        self.body = _payload()
        # Pad so the withheld slice is meaningful relative to TRUNCATE_BY.
        self.body += b"\x00" * max(0, TRUNCATE_BY * 2 - len(self.body))

        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                with server._lock:
                    server.attempts += 1
                    should_fail = server.attempts <= server.fail_first

                body = server.body
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()

                if should_fail:
                    self.wfile.write(body[:-TRUNCATE_BY])
                    self.wfile.flush()
                    self.close_connection = True  # short body, then hang up
                else:
                    self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/log"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def api():
    """A PMSAPI with only the fetch collaborators wired — no storage, no network."""
    instance = object.__new__(PMSAPI)
    instance._session = _build_session()
    instance.headers = {"Content-Type": "application/json"}
    return instance


def test_transient_truncation_is_retried_and_recovers(api):
    server = _TruncatingServer(fail_first=2)
    try:
        index, data = api._fetch_blob(7, server.url, {})
    finally:
        server.close()

    assert index == 7
    assert api._table_from_bytes(data).num_rows == RECORD_COUNT
    assert server.attempts == 3  # two truncated, third complete


def test_persistent_truncation_gives_up_after_bounded_attempts(api):
    server = _TruncatingServer(fail_first=99)
    try:
        with pytest.raises(Exception):
            api._fetch_blob(0, server.url, {})
    finally:
        server.close()

    assert 1 < server.attempts <= 5, f"expected bounded retries, got {server.attempts}"


# ---- request_timeouts ----
# requests has no default timeout. A server that accepts a connection then stops sending
# bytes hangs the worker forever, and shutdown(wait=True) then hangs the whole run.

class Recorder:
    """Captures the kwargs each request was actually sent with."""

    def __init__(self, statuses=(200,), raises=None):
        self.statuses = list(statuses)
        self.raises = list(raises or [])
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index < len(self.raises) and self.raises[index] is not None:
            raise self.raises[index]
        status = self.statuses[min(index, len(self.statuses) - 1)]
        return _Response(status)

    @property
    def timeouts(self):
        return [c.get("timeout") for c in self.calls]


class _Response:
    def __init__(self, status_code):
        self.status_code = status_code
        self.content = b"body"

    def json(self):
        return {"eventLogs": []}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)


def _extractor():
    api = object.__new__(PMSAPI)
    api.headers = {"Content-Type": "application/json"}
    return api


# --- the timeout is a sane (connect, read) pair ---

def test_the_extract_timeout_is_a_connect_and_read_pair():
    connect, read = ExtractAPIData.REQUEST_TIMEOUT
    assert 0 < connect <= 60, "a connect that takes a minute is already dead"
    assert connect < read, "reading a large blob needs longer than opening a socket"


# --- every request path sends one ---

def test_connect_api_sends_a_timeout(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(ed.requests, "get", recorder)

    ExtractAPIData().connect_api("https://example/api", {})

    assert recorder.timeouts == [ExtractAPIData.REQUEST_TIMEOUT]


def test_connect_api_sends_a_timeout_through_a_session(monkeypatch):
    recorder = Recorder()
    session = type("S", (), {"get": staticmethod(recorder)})()

    ExtractAPIData().connect_api("https://example/api", {}, session=session)

    assert recorder.timeouts == [ExtractAPIData.REQUEST_TIMEOUT]


def test_the_log_blob_fetch_sends_a_timeout():
    """This is the call that hung five workers and stalled the whole run."""
    recorder = Recorder()
    api = _extractor()
    api._session = type("S", (), {"get": staticmethod(recorder)})()

    api._get_with_retry("https://example/blob.gz", {})

    assert recorder.timeouts == [PMSAPI.REQUEST_TIMEOUT]


# --- a stall is retried, not instantly fatal ---

def test_a_read_timeout_is_retried_when_fetching_a_log_blob(monkeypatch):
    """A ReadTimeout is not a ConnectionError, so it would escape the existing handler."""
    monkeypatch.setattr(ed.time, "sleep", lambda _: None)
    recorder = Recorder(raises=[requests.exceptions.ReadTimeout("stalled"), None])
    api = _extractor()
    api._session = type("S", (), {"get": staticmethod(recorder)})()

    api._get_with_retry("https://example/blob.gz", {})

    assert len(recorder.calls) == 2, "the stalled attempt should have been retried"


def test_a_persistent_stall_eventually_gives_up(monkeypatch):
    """Bounded: a dead connection must fail its task, not hang the pool forever."""
    monkeypatch.setattr(ed.time, "sleep", lambda _: None)
    stalls = [requests.exceptions.ReadTimeout("stalled")] * 10
    recorder = Recorder(raises=stalls)
    api = _extractor()
    api._session = type("S", (), {"get": staticmethod(recorder)})()

    with pytest.raises(requests.exceptions.ReadTimeout):
        api._get_with_retry("https://example/blob.gz", {})

    assert len(recorder.calls) == PMSAPI.FETCH_ATTEMPTS


# ---- sanitise ----

def _sanitise(values):
    return PMSAPI._sanitise_df(pd.DataFrame({"col": values}))["col"]


def test_arrow_list_columns_survive_as_json():
    """Arrow hands list<struct> back to pandas as ndarray, which failed the old
    isinstance(list, dict) check and fell through to str() - the encoding that made all
    3.45M roompicks RateLines unparseable."""
    table = pa.table({"col": pa.array(
        [[{"RatePlanCode": "DIRBB", "Nett": 10.5}]],
        type=pa.list_(pa.struct([("RatePlanCode", pa.string()), ("Nett", pa.float64())])),
    )})
    out = _sanitise(table.to_pandas()["col"])

    assert json.loads(out.iloc[0]) == [{"RatePlanCode": "DIRBB", "Nett": 10.5}]


def test_nested_arrays_inside_a_record_survive():
    """RateLines carry a nested Revenue array; str() rendered it as array([...])."""
    nested = np.array([{"From": "2022-12-05T00:00:00",
                        "Guests": {"Adults": 2},
                        "Revenue": np.array([{"AmountBeforeTax": 10.0}], dtype=object)}],
                      dtype=object)
    out = _sanitise(pd.Series([nested], dtype=object))

    assert json.loads(out.iloc[0])[0]["Revenue"][0]["AmountBeforeTax"] == 10.0


def test_numpy_scalars_do_not_break_serialisation():
    arr = np.array([{"Nett": np.float64(320.87), "Id": np.int64(7)}], dtype=object)
    out = _sanitise(pd.Series([arr], dtype=object))

    assert json.loads(out.iloc[0]) == [{"Nett": 320.87, "Id": 7}]


def test_plain_python_lists_from_the_daily_path_are_unchanged():
    """json_normalize yields real lists; that path already worked and must keep working."""
    out = _sanitise(pd.Series([[{"a": 1}]], dtype=object))

    assert json.loads(out.iloc[0]) == [{"a": 1}]


def test_scalar_object_columns_still_become_text():
    out = _sanitise(pd.Series(["abc", 5], dtype=object))

    assert out.tolist() == ["abc", "5"]


# ---- extract_optional_stream_skip ----
# FSLAKE has no allotments upstream, so extract 404s on it every single run.
# That is a SKIPPED row, not a permanent ERROR the Admin tab shows in red forever.

@pytest.fixture
def clean_buffer_optional():
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield
    etl_status.reset()


def _api_optional() -> PMSAPI:
    return object.__new__(PMSAPI)


def _raiser(status_code):
    response = type("R", (), {"status_code": status_code})()

    def get_data(*_a, **_k):
        raise requests.HTTPError(f"{status_code} Error", response=response)

    return get_data


def _rows_for(status):
    return [r for r in etl_status.rows() if r["status"] == status]


@pytest.mark.usefixtures('clean_buffer_optional')
def test_a_404_on_an_optional_stream_is_skipped(monkeypatch):
    api = _api_optional()
    monkeypatch.setattr(api, "get_data", _raiser(404), raising=False)

    api._process_one("LogUris/allotments/FSLAKE/FSLAKE", "allotments", "FSLAKE", "FSLAKE")

    skips = _rows_for(etl_status.SKIPPED)
    assert len(skips) == 1
    assert skips[0]["site_id"] == "FSLAKE"
    assert skips[0]["stream"] == "allotments"
    assert _rows_for(etl_status.ERROR) == []


@pytest.mark.usefixtures('clean_buffer_optional')
def test_a_404_on_a_required_stream_is_still_an_error(monkeypatch):
    api = _api_optional()
    monkeypatch.setattr(api, "get_data", _raiser(404), raising=False)

    api._process_one("LogUris/roompicks/FSH/FSRIVER", "roompicks", "FSH", "FSRIVER")

    errors = _rows_for(etl_status.ERROR)
    assert len(errors) == 1
    assert errors[0]["stream"] == "roompicks"
    assert _rows_for(etl_status.SKIPPED) == []


@pytest.mark.usefixtures('clean_buffer_optional')
def test_a_503_on_an_optional_stream_is_still_an_error(monkeypatch):
    """Only 'not found' is benign. A server error must not masquerade as 'no data'."""
    api = _api_optional()
    monkeypatch.setattr(api, "get_data", _raiser(503), raising=False)

    api._process_one("LogUris/blockdays/FSLAKE/FSLAKE", "blockdays", "FSLAKE", "FSLAKE")

    assert len(_rows_for(etl_status.ERROR)) == 1
    assert _rows_for(etl_status.SKIPPED) == []


@pytest.mark.usefixtures('clean_buffer_optional')
def test_an_error_without_a_response_is_still_an_error(monkeypatch):
    api = _api_optional()

    def boom(*_a, **_k):
        raise ValueError("schema drift")

    monkeypatch.setattr(api, "get_data", boom, raising=False)

    api._process_one("LogUris/allotments/FSLAKE/FSLAKE", "allotments", "FSLAKE", "FSLAKE")

    assert len(_rows_for(etl_status.ERROR)) == 1


# ---- new_month_not_started ----
# On the 1st a quiet hotel has no events yet, so the PMS has no log file for the
# new month and answers 404. That is a warning, not a failed extract.

def _http_404():
    return requests.HTTPError("404 Error", response=type("R", (), {"status_code": 404})())


@pytest.fixture
def status_buffer():
    etl_status.reset(now=datetime(2026, 12, 1, 4, 0, 0))
    yield
    etl_status.reset()


def test_a_404_on_the_new_month_in_its_first_days_is_not_started():
    assert PMSAPI._is_month_not_started(_http_404(), "LogUris", "2026-12-01",
                                              today=datetime(2026, 12, 1))


def test_a_404_on_last_month_is_still_a_failure():
    """Last month has events, so a missing log there is a real problem."""
    assert not PMSAPI._is_month_not_started(_http_404(), "LogUris", "2026-11-01",
                                                  today=datetime(2026, 12, 1))


def test_a_404_later_in_the_month_is_still_a_failure():
    assert not PMSAPI._is_month_not_started(_http_404(), "LogUris", "2026-12-01",
                                                  today=datetime(2026, 12, 20))


def test_a_server_error_on_the_new_month_is_still_a_failure():
    err = requests.HTTPError("500 Error", response=type("R", (), {"status_code": 500})())
    assert not PMSAPI._is_month_not_started(err, "LogUris", "2026-12-01",
                                                  today=datetime(2026, 12, 1))


def _run_one(monkeypatch, from_date, today):
    api = _api_monthly()
    monkeypatch.setitem(config.__dict__, "today_date", today)

    def no_log(*a, **k):
        raise _http_404()

    monkeypatch.setattr(api, "get_data", no_log)
    api._process_one("LogUris", "roompicks", "GRP", "SITE1", from_date)
    return {r["status"] for r in etl_status.rows()}


@pytest.mark.usefixtures("status_buffer")
def test_a_quiet_hotel_on_the_first_is_logged_as_a_warning(monkeypatch):
    assert _run_one(monkeypatch, "2026-12-01", datetime(2026, 12, 1)) == {etl_status.WARNING}


@pytest.mark.usefixtures("status_buffer")
def test_a_missing_last_month_on_the_first_is_still_an_error(monkeypatch):
    assert _run_one(monkeypatch, "2026-11-01", datetime(2026, 12, 1)) == {etl_status.ERROR}


# ---- error_hints ----
# Each ERROR message starts with a plain cause, so it reads before the long URL.

DEC_1, DEC_20 = datetime(2026, 12, 1), datetime(2026, 12, 20)


def _http(code):
    return requests.HTTPError(f"{code} Error", response=type("R", (), {"status_code": code})())


@pytest.mark.parametrize("exc, from_date, today, hint", [
    (_http(404), "2026-11-01", DEC_1, "Previous month's log is missing"),
    (_http(404), "2026-12-01", DEC_20, "No log for this month"),
    (_http(404), "2026-08-01", DEC_20, "No log for Aug 2026"),
    (_http(503), "2026-12-01", DEC_1, "PMS API server error"),
    (_http(401), "2026-12-01", DEC_1, "The PMS API refused the API key"),
    (_http(400), "2026-12-01", DEC_1, "PMS API answered 400"),
    (requests.Timeout("timed out"), "2026-12-01", DEC_1, "No response from the PMS API"),
])
def test_each_failure_names_its_cause(exc, from_date, today, hint):
    assert PMSAPI._error_hint(exc, from_date, today=today) == hint


@pytest.mark.usefixtures("status_buffer")
def test_the_hint_leads_the_error_row(monkeypatch):
    _run_one(monkeypatch, "2026-11-01", DEC_1)
    message = etl_status.rows()[0]["message"]
    assert message.startswith("Previous month's log is missing: Failed [LogUris]: 404")


# ---- quiet_hotel_any_day ----
# Later in the month a 404 is a warning only if the financial log shows the hotel is open.

def _run_quiet(monkeypatch, stream, from_date, live_logs):
    api = _api_monthly()
    monkeypatch.setitem(config.__dict__, "today_date", DEC_20)
    asked = []

    def no_log(*a, **k):
        raise _http_404()

    def financial_log(url, headers, session=None):
        asked.append(url)
        if live_logs is None:
            raise _http_404()
        return {"eventLogs": live_logs}

    monkeypatch.setattr(api, "get_data", no_log)
    monkeypatch.setattr(api, "_headers", lambda g: {})
    monkeypatch.setattr(api, "connect_api", financial_log)
    api._process_one("LogUris", stream, "GRP", "SITE1", from_date)
    return {r["status"] for r in etl_status.rows()}, asked


@pytest.mark.usefixtures("status_buffer")
def test_a_quiet_but_open_hotel_mid_month_is_a_warning(monkeypatch):
    statuses, asked = _run_quiet(monkeypatch, "roompicks", "2026-12-01", ["blob"])
    assert statuses == {etl_status.WARNING}
    assert asked and "/fintransactions/GRP/SITE1?from=2026-12-01" in asked[0]


@pytest.mark.usefixtures("status_buffer")
def test_no_financial_log_either_is_still_an_error(monkeypatch):
    assert _run_quiet(monkeypatch, "roompicks", "2026-12-01", None)[0] == {etl_status.ERROR}


@pytest.mark.usefixtures("status_buffer")
def test_an_empty_financial_log_list_is_still_an_error(monkeypatch):
    assert _run_quiet(monkeypatch, "roompicks", "2026-12-01", [])[0] == {etl_status.ERROR}


@pytest.mark.usefixtures("status_buffer")
def test_a_missing_financial_log_is_never_excused(monkeypatch):
    statuses, asked = _run_quiet(monkeypatch, "fintransactions", "2026-12-01", ["blob"])
    assert statuses == {etl_status.ERROR} and not asked


@pytest.mark.usefixtures("status_buffer")
def test_the_live_check_only_covers_this_month(monkeypatch):
    statuses, asked = _run_quiet(monkeypatch, "roompicks", "2026-11-01", ["blob"])
    assert statuses == {etl_status.ERROR} and not asked
