"""Tests for process/api_backfill_data.py: year and month split, blob streams, schema parity, optional streams."""

import gzip
import json
import os
import threading
from datetime import date, datetime, time as dt_time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import io
import pandas as pd
from pathlib import Path
from datetime import datetime
import requests

import config
from process.api_backfill_data import PMSBackfill
from process.api_extract_data import _build_session
from process.api_extract_data import PMSAPI
from services import etl_status


# ---- backfill ----
# Backfill: period partitioning, schema drift, resumable cache, archive-before-overwrite.

SITE_BACKFILL, GROUP = "FSRIVER", "FSH"


def rec(year, time_col, extra=None):
    """One envelope-shaped record stamped into `year` via the stream's own time column."""
    r = {"id": f"{time_col}-{year}", "subject": "s", time_col: f"{year}-06-15T10:00:00Z",
         "data": {"EventId": "e", "Details": {"SiteId": SITE_BACKFILL, "Amount": 1.5}}}
    if extra:
        r.update(extra)
    return r


def write_blob(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    nd = "\n".join(json.dumps(r) for r in records).encode()
    path.write_bytes(gzip.compress(nd))
    return path


@pytest.fixture
def bf(tmp_path):
    """A backfill instance with no network, isolated dirs."""
    inst = object.__new__(PMSBackfill)
    inst._session = _build_session()
    inst.headers = {}
    inst.from_date = "2022-01-01"
    inst.cache_dir = tmp_path / "cache"
    inst.work_dir = tmp_path / "work"
    return inst


# ── which sites a run covers ────────────────────────────────────────────

def test_backfill_runs_only_the_sites_it_is_given():
    """A recovery wants one site first, not all of them - and one site is minutes, not hours."""
    chosen = [("FSH", "FSRIVER", 4), ("FSLAKE", "FSLAKE", 1)]

    assert PMSBackfill(group_ids=chosen).groups == chosen


def test_backfill_given_no_sites_covers_every_configured_one():
    assert PMSBackfill().groups == config.pms["sites"]


# ── partitioning ────────────────────────────────────────────────────────

@pytest.mark.parametrize("stream,time_col", [
    ("allotments", "Time"),
    ("blockdays", "Time"),
    ("fintransactions", "eventTime"),
    ("maintenancewindows", "eventTime"),
    ("roompicks", "time"),
    ("rooms", "eventTime"),
])
def test_each_stream_splits_by_its_own_time_column(bf, tmp_path, stream, time_col):
    blob = write_blob(tmp_path / "b" / "1.gz",
                      [rec(2022, time_col), rec(2022, time_col), rec(2024, time_col), rec(2026, time_col)])

    written = bf._write_periods([blob], stream, SITE_BACKFILL)

    # rec() stamps June, so the current year splits by month while closed years do not.
    assert set(written) == {"2022", "2024", "2026-06-01"}
    assert written["2022"].name == f"{SITE_BACKFILL}_{stream}_2022.parquet"
    assert pq.read_table(written["2022"]).num_rows == 2
    assert pq.read_table(written["2024"]).num_rows == 1
    assert pq.read_table(written["2026-06-01"]).num_rows == 1


def test_rows_are_split_not_duplicated_across_years(bf, tmp_path):
    blobs = [write_blob(tmp_path / "b" / f"{i}.gz", [rec(2022 + i, "eventTime")] * 3) for i in range(4)]

    written = bf._write_periods(blobs, "fintransactions", SITE_BACKFILL)

    assert sum(pq.read_table(p).num_rows for p in written.values()) == 12
    assert sorted(written) == ["2022", "2023", "2024", "2025"]


# ── schema drift ────────────────────────────────────────────────────────

def test_schema_drift_between_log_files_is_unified(bf, tmp_path):
    a = write_blob(tmp_path / "b" / "a.gz", [rec(2023, "eventTime")])
    b = write_blob(tmp_path / "b" / "b.gz", [rec(2023, "eventTime", {"topic": "t", "newField": 9})])

    written = bf._write_periods([a, b], "fintransactions", SITE_BACKFILL)

    table = pq.read_table(written["2023"])
    assert table.num_rows == 2
    assert "newField" in table.column_names
    assert table.column("newField").to_pylist() == [None, 9]


def test_timestamp_and_string_variants_of_one_field_unify_to_string(bf, tmp_path):
    """Arrow infers timestamp[s] only when every value in a file is offset-free, so the same
    field arrives typed differently per file. Merging must not crash, and must keep raw text."""
    plain = "2024-02-01T08:49:58"
    fractional = "2024-02-01T08:49:58.286+00:00"
    a = write_blob(tmp_path / "b" / "a.gz", [dict(rec(2024, "eventTime"), Stamp=plain)])
    b = write_blob(tmp_path / "b" / "b.gz", [dict(rec(2024, "eventTime"), Stamp=fractional)])

    written = bf._write_periods([a, b], "fintransactions", SITE_BACKFILL)

    table = pq.read_table(written["2024"])
    assert table.schema.field("Stamp").type == pa.string()
    assert set(table.column("Stamp").to_pylist()) == {plain, fractional}


def test_timestamps_are_written_as_strings_to_match_the_daily_pipeline(bf, tmp_path):
    """The daily run stores these as strings; a timestamp column here would break the
    concat that read_parquet does across backfill and daily files in one folder."""
    blob = write_blob(tmp_path / "b" / "t.gz",
                      [dict(rec(2024, "eventTime"), ForDate="2024-03-01T10:00:00")] * 2)

    written = bf._write_periods([blob], "fintransactions", SITE_BACKFILL)

    table = pq.read_table(written["2024"])
    assert table.schema.field("ForDate").type == pa.string()
    assert table.column("ForDate")[0].as_py() == "2024-03-01T10:00:00", "separator must survive"


def test_boolean_columns_stay_boolean(bf, tmp_path):
    """Transform does ~df['data.Details.SentToEventGrid'] and clean does RFlag == False.
    A string column raises on ~, and == False silently matches nothing."""
    on = rec(2024, "eventTime")
    on["data"]["Details"]["SentToEventGrid"] = True
    missing = rec(2024, "eventTime")
    missing["data"]["Details"]["SentToEventGrid"] = None      # nulls make pandas dtype object
    a = write_blob(tmp_path / "b" / "on.gz", [on])
    b = write_blob(tmp_path / "b" / "off.gz", [missing])

    written = bf._write_periods([a, b], "fintransactions", SITE_BACKFILL)

    table = pq.read_table(written["2024"])
    assert table.schema.field("data.Details.SentToEventGrid").type == pa.bool_()
    assert table.column("data.Details.SentToEventGrid").to_pylist() == [True, None]


def test_int_and_float_variants_of_one_field_widen_rather_than_stringify(bf, tmp_path):
    a = write_blob(tmp_path / "b" / "i.gz", [dict(rec(2024, "eventTime"), Qty=1)])
    b = write_blob(tmp_path / "b" / "f.gz", [dict(rec(2024, "eventTime"), Qty=1.5)])

    written = bf._write_periods([a, b], "fintransactions", SITE_BACKFILL)

    assert pq.read_table(written["2024"]).schema.field("Qty").type == pa.float64()


def test_nested_field_type_conflict_is_resolved(bf, tmp_path):
    """The real failure was on data.Details.Timestamp — the conflict was inside a struct."""
    a = write_blob(tmp_path / "b" / "na.gz", [rec(2024, "eventTime")])
    b = write_blob(tmp_path / "b" / "nb.gz", [rec(2024, "eventTime")])
    for path, value in ((a, "2024-01-01T00:00:00"), (b, "2024-01-01T00:00:00.999Z")):
        r = rec(2024, "eventTime")
        r["data"]["Details"]["Timestamp"] = value
        write_blob(path, [r])

    written = bf._write_periods([a, b], "fintransactions", SITE_BACKFILL)

    table = pq.read_table(written["2024"])
    assert table.schema.field("data.Details.Timestamp").type == pa.string()
    assert sorted(table.column("data.Details.Timestamp").to_pylist()) == [
        "2024-01-01T00:00:00", "2024-01-01T00:00:00.999Z"]


def test_non_ndjson_blob_falls_back_to_the_existing_parser(bf, tmp_path):
    """The fast pyarrow path rejects a top-level array; the original walk must still handle it."""
    path = tmp_path / "b" / "arr.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps([rec(2025, "eventTime"), rec(2025, "eventTime")]).encode()))

    written = bf._write_periods([path], "fintransactions", SITE_BACKFILL)

    assert pq.read_table(written["2025"]).num_rows == 2


def test_rows_with_no_timestamp_are_kept_not_dropped(bf, tmp_path):
    blob = write_blob(tmp_path / "b" / "n.gz", [rec(2023, "eventTime"), {"id": "x", "eventTime": None}])

    written = bf._write_periods([blob], "fintransactions", SITE_BACKFILL)

    assert sum(pq.read_table(p).num_rows for p in written.values()) == 2


# ── resumable download cache ────────────────────────────────────────────

class _CountingServer:
    def __init__(self, head_works=True):
        self.hits = 0
        self.head_hits = 0
        self._lock = threading.Lock()
        self.body = gzip.compress(
            b"\n".join(json.dumps(rec(2022, "eventTime")).encode() for _ in range(5)))
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a): pass

            def do_HEAD(self):
                with outer._lock:
                    outer.head_hits += 1
                self.send_response(200 if head_works else 500)
                self.send_header("Content-Length",
                                 str(len(outer.body)) if head_works else "0")
                self.end_headers()

            def do_GET(self):
                with outer._lock:
                    outer.hits += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(outer.body)))
                self.end_headers()
                self.wfile.write(outer.body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self.url = f"{self.base}/log"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self):
        self._httpd.shutdown(); self._httpd.server_close()


def test_second_run_reuses_cache_instead_of_redownloading(bf):
    server = _CountingServer()
    try:
        first = bf._download_one(SITE_BACKFILL, "fintransactions", server.url, {})
        assert server.hits == 1

        second = bf._download_one(SITE_BACKFILL, "fintransactions", server.url, {})
        assert server.hits == 1, "cached blob should not be re-fetched"
        assert first == second and first.exists()
    finally:
        server.close()


def test_cache_key_ignores_the_rotating_url_token(bf):
    """The index hands back a fresh token each fetch; keying on it re-downloads everything."""
    first = bf._cache_path(SITE_BACKFILL, "rooms", "https://host/logs/2024/01/a.json?sig=AAA&se=2026-01-01")
    later = bf._cache_path(SITE_BACKFILL, "rooms", "https://host/logs/2024/01/a.json?sig=BBB&se=2027-01-01")
    other = bf._cache_path(SITE_BACKFILL, "rooms", "https://host/logs/2024/01/b.json?sig=AAA&se=2026-01-01")

    assert first == later, "same log file must map to one cache entry"
    assert first != other


def test_cached_blobs_deduplicates_by_content(bf):
    """Runs before the key fix stored each payload twice; parsing both would double every row."""
    folder = bf.cache_dir / SITE_BACKFILL / "rooms"
    folder.mkdir(parents=True)
    payload = gzip.compress(b'{"a":1}')
    (folder / "aaaa.gz").write_bytes(payload)
    (folder / "bbbb.gz").write_bytes(payload)
    (folder / "cccc.gz").write_bytes(gzip.compress(b'{"a":2}'))

    blobs = bf._cached_blobs(SITE_BACKFILL, "rooms")

    assert len(blobs) == 2


def test_partial_cache_file_is_not_treated_as_complete(bf):
    """A run killed mid-write leaves a .part file; it must not be mistaken for a finished blob."""
    server = _CountingServer()
    try:
        path = bf._cache_path(SITE_BACKFILL, "fintransactions", server.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".part").write_bytes(b"truncated")

        bf._download_one(SITE_BACKFILL, "fintransactions", server.url, {})
        assert server.hits == 1 and path.exists()
    finally:
        server.close()


def _dated_url(server, day):
    """A log URL shaped like the PMS's: the day it covers sits in the path."""
    return f"{server.base}/event-log-storage/fintransactions/fsh/fsriver/{day}/0000"


def _cache_blob(bf, url, downloaded_on, body=None):
    """Seed the cache for `url` as if it had been downloaded on `downloaded_on`."""
    path = bf._cache_path(SITE_BACKFILL, "fintransactions", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body if body is not None else gzip.compress(b'{"a":1}'))
    stamp = datetime.combine(downloaded_on, dt_time(12, 0)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def test_blob_date_is_read_from_the_log_url():
    assert PMSBackfill._blob_date(
        "https://host/event-log-storage/fintransactions/fsh/fsriver/2026/08/31/0000?sig=A"
    ) == date(2026, 8, 31)


def test_a_log_url_carrying_no_date_has_no_blob_date():
    assert PMSBackfill._blob_date("https://host/logs/a.json?sig=A") is None


def test_a_blob_cached_on_its_own_day_counts_as_stale(bf):
    """the PMS appends to a day's blob all day. Cached at noon, it holds half a day."""
    url = "https://host/logs/fintransactions/fsh/fsriver/2026/08/31/0000"
    path = _cache_blob(bf, url, date(2026, 8, 31))

    assert bf._cache_is_stale(path, url) is True


def test_a_blob_cached_after_its_day_closed_counts_as_complete(bf):
    url = "https://host/logs/fintransactions/fsh/fsriver/2026/08/31/0000"
    path = _cache_blob(bf, url, date(2026, 9, 1))

    assert bf._cache_is_stale(path, url) is False


def test_todays_blob_always_counts_as_stale(bf):
    """Today's blob is still being written, so any copy of it is already short."""
    today = date.today()
    url = f"https://host/logs/fintransactions/fsh/fsriver/{today:%Y/%m/%d}/0000"
    path = _cache_blob(bf, url, today)

    assert bf._cache_is_stale(path, url) is True


# ── cache verified against the size the API reports ──────────────────────

def test_a_cached_blob_the_api_says_is_the_same_size_is_reused(bf):
    server = _CountingServer()
    try:
        url = _dated_url(server, "2026/08/31")
        path = _cache_blob(bf, url, date(2026, 8, 31), body=server.body)

        bf._download_one(SITE_BACKFILL, "fintransactions", url, {})

        assert server.hits == 0, "a full-size cached blob needs no re-fetch"
        assert path.read_bytes() == server.body
    finally:
        server.close()


def test_a_cached_blob_shorter_than_the_api_is_redownloaded_and_replaced(bf):
    """The defect: 2026/08/31 sat in the cache at 8,689 bytes against 357,242 upstream."""
    server = _CountingServer()
    try:
        url = _dated_url(server, "2026/08/31")
        path = _cache_blob(bf, url, date(2026, 9, 30), body=server.body[:20])

        bf._download_one(SITE_BACKFILL, "fintransactions", url, {})

        assert server.hits == 1, "a short cached blob must be re-fetched"
        assert path.read_bytes() == server.body, "and replaced with the full payload"
    finally:
        server.close()


def test_when_the_api_will_not_give_a_size_the_day_rule_decides(bf):
    server = _CountingServer(head_works=False)
    try:
        url = _dated_url(server, "2026/08/31")
        _cache_blob(bf, url, date(2026, 8, 31), body=server.body)

        bf._download_one(SITE_BACKFILL, "fintransactions", url, {})

        assert server.head_hits >= 1
        assert server.hits == 1, "no size to compare, so a same-day copy is re-fetched"
    finally:
        server.close()


# ── archive before overwrite ────────────────────────────────────────────

class _FakeUploader:
    def __init__(self, existing=True):
        self.calls = []
        self.existing = existing
        self.access_token = "t"

    def move_file(self, source_path, dest_folder, new_name=None):
        self.calls.append(("move", source_path, dest_folder, new_name))
        return {"id": "1"} if self.existing else None

    def upload_file(self, original_path, destination_path, new_name=None):
        self.calls.append(("upload", str(original_path), destination_path, new_name))
        return {"id": "2"}


def test_existing_file_is_archived_to_temp_before_upload(bf, tmp_path):
    bf._uploader = _FakeUploader(existing=True)
    local = tmp_path / f"{SITE_BACKFILL}_fintransactions_2023-01-01.parquet"
    local.write_bytes(b"parquet")

    bf._publish(local, GROUP, SITE_BACKFILL, "fintransactions")

    kinds = [c[0] for c in bf._uploader.calls]
    assert kinds == ["move", "upload"], "archive must happen before the overwrite"

    move = bf._uploader.calls[0]
    assert move[1].endswith(f"/{GROUP}/{SITE_BACKFILL}/fintransactions/{local.name}")
    assert move[2].endswith(f"/{GROUP}/{SITE_BACKFILL}/temp")
    assert move[3].startswith(f"{SITE_BACKFILL}_fintransactions_2023-01-01_") and move[3].endswith(".parquet")


def test_upload_still_happens_when_there_is_nothing_to_archive(bf, tmp_path):
    bf._uploader = _FakeUploader(existing=False)
    local = tmp_path / f"{SITE_BACKFILL}_rooms_2022-01-01.parquet"
    local.write_bytes(b"parquet")

    bf._publish(local, GROUP, SITE_BACKFILL, "rooms")

    assert [c[0] for c in bf._uploader.calls] == ["move", "upload"]


def test_the_previous_layouts_yearly_name_is_archived_too(bf, tmp_path):
    """A closed year used to be written as "_2024-01-01". Left beside the new "_2024",
    clean would read the year twice, so publishing a yearly file clears both names."""
    bf._uploader = _FakeUploader(existing=True)
    local = tmp_path / f"{SITE_BACKFILL}_rooms_2024.parquet"
    local.write_bytes(b"parquet")

    bf._publish(local, GROUP, SITE_BACKFILL, "rooms")

    moved = [c[1].rsplit("/", 1)[1] for c in bf._uploader.calls if c[0] == "move"]
    assert moved == [f"{SITE_BACKFILL}_rooms_2024.parquet", f"{SITE_BACKFILL}_rooms_2024-01-01.parquet"]
    assert bf._uploader.calls[-1][0] == "upload", "both archives precede the upload"


def test_a_monthly_file_has_no_previous_name_to_clear(bf, tmp_path):
    """The current year was always dated, so there is no older name to sweep up."""
    bf._uploader = _FakeUploader(existing=True)
    local = tmp_path / f"{SITE_BACKFILL}_rooms_{config.this_year.year}-06-01.parquet"
    local.write_bytes(b"parquet")

    bf._publish(local, GROUP, SITE_BACKFILL, "rooms")

    assert [c[0] for c in bf._uploader.calls] == ["move", "upload"]


# ── one cache shelf per site ────────────────────────────────────────────

OTHER_SITE = "FSLAKE"


def _site_url(site_id, day="2024/01/01"):
    """A log URL for one site, shaped like the PMS's."""
    return f"https://host/event-log-storage/fintransactions/grp/{site_id.lower()}/{day}/0000"


def test_cache_path_gives_each_site_its_own_shelf(bf):
    """One flat folder per stream mixed every site together, so a parse_only run for a
    single site parsed every site's blobs - 75,000 files where 5,900 were asked for."""
    mine = bf._cache_path(SITE_BACKFILL, "fintransactions", _site_url(SITE_BACKFILL))
    theirs = bf._cache_path(OTHER_SITE, "fintransactions", _site_url(OTHER_SITE))

    assert mine.parent == bf.cache_dir / SITE_BACKFILL / "fintransactions"
    assert theirs.parent == bf.cache_dir / OTHER_SITE / "fintransactions"


def test_cached_blobs_reads_only_the_site_it_is_asked_for(bf):
    for site, payload in ((SITE_BACKFILL, b'{"a":1}'), (OTHER_SITE, b'{"a":2}')):
        path = bf._cache_path(site, "fintransactions", _site_url(site))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(payload))

    blobs = bf._cached_blobs(SITE_BACKFILL, "fintransactions")

    assert len(blobs) == 1
    assert gzip.decompress(blobs[0].read_bytes()) == b'{"a":1}'


def test_a_blob_cached_under_the_old_flat_layout_is_adopted_not_refetched(bf):
    """The cache already holds ~75,000 files. Moving each into its site's shelf on first
    sight beats downloading the lot again."""
    server = _CountingServer()
    try:
        url = _dated_url(server, "2026/08/31")
        wanted = bf._cache_path(SITE_BACKFILL, "fintransactions", url)
        legacy = bf.cache_dir / "fintransactions" / wanted.name
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_bytes(server.body)

        path = bf._download_one(SITE_BACKFILL, "fintransactions", url, {})

        assert server.hits == 0, "an adopted blob must not be re-downloaded"
        assert path == wanted and path.read_bytes() == server.body
        assert not legacy.exists(), "the flat copy must not be left behind to be read twice"
    finally:
        server.close()


# ── a parse_only run publishes only periods the cache saw end ────────────

def _cached_on(bf, name, downloaded_on):
    path = bf.cache_dir / SITE_BACKFILL / "fintransactions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(b'{"a":1}'))
    stamp = datetime.combine(downloaded_on, dt_time(14, 31)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def test_a_month_the_cache_was_last_refreshed_inside_is_not_published(bf, tmp_path):
    """A cache last refreshed on the 29th holds part of that day and none of the 30th;
    publishing it replaced a complete month with one missing its last two days."""
    year = config.this_year.year
    blobs = [_cached_on(bf, "a.gz", date(year, 9, 29))]
    periods = {f"{year}-08-01": tmp_path / "aug.parquet", f"{year}-09-01": tmp_path / "sep.parquet"}

    kept = bf._covered_periods(periods, blobs)

    assert list(kept) == [f"{year}-08-01"]


def test_a_month_is_published_once_the_cache_was_refreshed_after_it_ended(bf, tmp_path):
    year = config.this_year.year
    blobs = [_cached_on(bf, "a.gz", date(year, 9, 29)), _cached_on(bf, "b.gz", date(year, 10, 1))]
    periods = {f"{year}-09-01": tmp_path / "sep.parquet"}

    assert list(bf._covered_periods(periods, blobs)) == [f"{year}-09-01"]


def test_a_closed_year_needs_a_cache_refreshed_after_new_year(bf, tmp_path):
    last = config.this_year.year - 1
    periods = {str(last): tmp_path / "year.parquet"}

    assert not bf._covered_periods(periods, [_cached_on(bf, "a.gz", date(last, 12, 31))])
    assert bf._covered_periods(periods, [_cached_on(bf, "b.gz", date(last + 1, 1, 2))])


def test_parse_only_publishes_only_the_covered_periods(bf, tmp_path, monkeypatch):
    year = config.this_year.year
    blobs = [_cached_on(bf, "a.gz", date(year, 9, 29))]
    periods = {f"{year}-08-01": tmp_path / "aug.parquet", f"{year}-09-01": tmp_path / "sep.parquet"}
    published = []
    monkeypatch.setattr(bf, "_cached_blobs", lambda s, e: blobs)
    monkeypatch.setattr(bf, "_write_periods", lambda b, e, s: periods)
    monkeypatch.setattr(bf, "_publish", lambda p, g, s, e: published.append(p.name))

    bf._sweep_history("fintransactions", GROUP, SITE_BACKFILL, parse_only=True)

    assert published == ["aug.parquet"]


def test_the_guard_reads_the_period_names_write_periods_really_returns(bf, tmp_path):
    """The keys are names like "2024" and "2026-09-01", not 202409 - an int-only guard
    raised TypeError on the first real parse_only run."""
    year = config.this_year.year
    blob = write_blob(tmp_path / "b.gz", [rec(year - 1, "eventTime"), rec(year, "eventTime")])
    stamp = datetime.combine(date(year, 6, 20), dt_time(12, 0)).timestamp()
    os.utime(blob, (stamp, stamp))

    periods = bf._write_periods([blob], "fintransactions", SITE_BACKFILL)
    kept = bf._covered_periods(periods, [blob])

    assert set(periods) == {str(year - 1), f"{year}-06-01"}
    assert list(kept) == [str(year - 1)], "June was still running when the cache was taken"


# ---- blob_stream_split ----
# Daily runs pull event logs; snapshots come from the backfill only.
# A snapshot has no time axis, so it carries no ?from= and no date in its file name.

GROUPS = [("FSLAKE", "FSLAKE", 1), ("FSH", "FSRIVER", 4)]
FROM = "2022-01-01"


class FakeUploader:
    def __init__(self):
        self.uploads = []
        self.moves = []

    def upload_bytes(self, data, destination_path, file_name):
        self.uploads.append((destination_path, file_name))

    def move_file(self, source_path, dest_folder, new_name=None):
        self.moves.append((source_path, dest_folder, new_name))
        return {"id": "moved"}


class FakeReader:
    def __init__(self, names=()):
        self.names = list(names)
        self.listed = []

    def _list_parquet_files(self, folder_path):
        self.listed.append(folder_path)
        return [{"name": n, "id": f"id-{i}"} for i, n in enumerate(self.names)]


def _api(reader=None, uploader=None, from_date=FROM, groups=GROUPS):
    api = object.__new__(PMSAPI)
    api.groups = groups
    api.from_date = from_date
    api.headers = {"Content-Type": "application/json"}
    api._uploader = uploader or FakeUploader()
    api._reader = reader or FakeReader()
    return api


# --- config shape ---

def test_url_compo_is_keyed_by_endpoint():
    assert set(config.pms['url_compo']) == {"BlobUris", "LogUris"}
    assert "statuscodes" in config.pms['url_compo']["BlobUris"]
    assert "fintransactions" in config.pms['url_compo']["LogUris"]


def test_rooms_is_a_snapshot_not_a_log_stream():
    """The log stream only carries changes, so it can miss a hotel's whole room list."""
    assert "rooms" in config.pms['url_compo']["BlobUris"]
    assert "rooms" not in config.pms['url_compo']["LogUris"]


def test_no_stream_is_listed_under_both_endpoints():
    assert not set(config.pms['url_compo']["BlobUris"]) & set(config.pms['url_compo']["LogUris"])


def test_every_configured_stream_is_classified():
    """A stream nobody classified would slip past Clean's required/optional split."""
    configured = set(config.pms['url_compo']["BlobUris"]) | set(config.pms['url_compo']["LogUris"])
    known = etl_status.REQUIRED_STREAMS | etl_status.OPTIONAL_STREAMS
    assert configured <= known


# --- URL building ---

def test_a_log_url_carries_the_from_date():
    url = _api()._build_url("LogUris", "roompicks", "FSH", "FSRIVER")
    assert url.endswith("/LogUris/roompicks/FSH/FSRIVER?from=2022-01-01")


def test_a_blob_url_carries_no_from_date():
    """A snapshot is a point in time, so 'from' is meaningless and the API ignores it."""
    url = _api()._build_url("BlobUris", "statuscodes", "FSH", "FSRIVER")
    assert url.endswith("/BlobUris/statuscodes/FSH/FSRIVER")
    assert "from=" not in url


# --- file naming ---

def test_a_log_file_name_carries_the_from_date():
    assert _api()._file_name("FSRIVER", "roompicks", "LogUris") == \
        "FSRIVER_roompicks_2022-01-01.parquet"


def test_a_blob_file_name_is_stable_across_runs():
    """One snapshot, one name - so a re-run replaces it instead of stacking beside it."""
    assert _api()._file_name("FSRIVER", "statuscodes", "BlobUris") == \
        "FSRIVER_statuscodes.parquet"


def test_save_uses_the_endpoint_specific_name():
    uploader = FakeUploader()
    api = _api(uploader=uploader)
    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "statuscodes", "BlobUris")

    destination, name = uploader.uploads[0]
    assert name == "FSRIVER_statuscodes.parquet"
    assert destination.endswith("/FSH/FSRIVER/statuscodes")


# --- archiving stale snapshots ---

def test_saving_a_blob_moves_older_files_to_temp():
    reader = FakeReader(["FSRIVER_statuscodes_2026-01-01.parquet",
                         "FSRIVER_statuscodes_2025-01-01.parquet"])
    uploader = FakeUploader()
    api = _api(reader=reader, uploader=uploader)

    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "statuscodes", "BlobUris")

    assert len(uploader.moves) == 2
    for source, dest_folder, new_name in uploader.moves:
        assert dest_folder.endswith("/FSH/FSRIVER/temp")
        assert new_name.endswith(".parquet")
    assert uploader.uploads[0][1] == "FSRIVER_statuscodes.parquet"


def test_the_current_snapshot_is_never_archived():
    """Re-running must not move the file it is about to replace into temp/."""
    reader = FakeReader(["FSRIVER_statuscodes.parquet"])
    uploader = FakeUploader()
    api = _api(reader=reader, uploader=uploader)

    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "statuscodes", "BlobUris")

    assert uploader.moves == []


def test_an_empty_folder_archives_nothing():
    uploader = FakeUploader()
    api = _api(reader=FakeReader([]), uploader=uploader)

    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "statuscodes", "BlobUris")

    assert uploader.moves == []


def test_saving_a_log_never_archives():
    """Log files are one-per-year and must accumulate, not replace each other."""
    reader = FakeReader(["FSRIVER_roompicks_2025-01-01.parquet"])
    uploader = FakeUploader()
    api = _api(reader=reader, uploader=uploader)

    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "roompicks", "LogUris")

    assert uploader.moves == []
    assert reader.listed == []


def test_a_failed_archive_does_not_stop_the_upload():
    """A stale file left behind is untidy; a lost snapshot is data loss."""
    class Angry(FakeUploader):
        def move_file(self, *a, **k):
            raise RuntimeError("move failed")

    uploader = Angry()
    api = _api(reader=FakeReader(["FSRIVER_statuscodes_2026-01-01.parquet"]), uploader=uploader)

    api._save(pa.table({"a": [1]}), "FSH", "FSRIVER", "statuscodes", "BlobUris")

    assert uploader.uploads[0][1] == "FSRIVER_statuscodes.parquet"


# --- daily extract scope ---

def test_the_daily_run_fetches_no_snapshots(monkeypatch):
    api = _api()
    seen = []
    monkeypatch.setattr(PMSAPI, "_process_one",
                        lambda self, *task: seen.append(task))

    api._extract()

    assert seen, "expected the daily run to fetch something"
    assert {endpoint for endpoint, *_ in seen} == {"LogUris"}


def test_the_daily_run_covers_every_log_stream_for_every_site(monkeypatch):
    api = _api()
    seen = []
    monkeypatch.setattr(PMSAPI, "_process_one",
                        lambda self, *task: seen.append(task))

    api._extract()

    # Tasks carry a month as well now, and early in a month there are two of them.
    expected = {(s, g, si) for s in config.pms['url_compo']["LogUris"] for g, si, *_ in GROUPS}
    assert {(stream, g, si) for _, stream, g, si, *_ in seen} == expected


# --- backfill scope ---

def _backfill_blob(monkeypatch, calls, groups=None, downloads=None):
    bf = object.__new__(PMSBackfill)
    bf.groups = groups or [("FSLAKE", "FSLAKE", 1)]
    bf.from_date = FROM
    bf.cache_dir = bf.work_dir = None
    monkeypatch.setattr(PMSBackfill, "_process_one",
                        lambda self, *task: calls.append(task))
    monkeypatch.setattr(PMSBackfill, "_download_stream",
                        lambda self, *a, **k: (downloads.append(a) if downloads is not None else None) or [])
    monkeypatch.setattr(PMSBackfill, "_cached_blobs", lambda self, *a, **k: [])
    return bf


def test_hotel_info_only_fetches_every_snapshot_per_site(monkeypatch):
    calls = []
    _backfill_blob(monkeypatch, calls).backfill(hotel_info_only=True)

    fetched = [stream for endpoint, stream, *_ in calls if endpoint == "BlobUris"]
    assert sorted(fetched) == sorted(config.pms['url_compo']["BlobUris"])


def test_hotel_info_only_names_real_streams_for_every_site(monkeypatch):
    """Sites after the first once fetched cache paths as stream names, and 404ed."""
    groups = [("FSLAKE", "FSLAKE", 1), ("FSH", "FSRIVER", 4), ("FSH", "FSHARBOUR", 1)]
    calls = []
    _backfill_blob(monkeypatch, calls, groups=groups).backfill(hotel_info_only=True)

    expected = {(s, g, si) for s in config.pms['url_compo']["BlobUris"] for g, si, *_ in groups}
    assert {(stream, g, si) for _, stream, g, si, *_ in calls} == expected


def test_hotel_info_only_sweeps_no_log_history(monkeypatch):
    downloads = []
    _backfill_blob(monkeypatch, [], downloads=downloads).backfill(hotel_info_only=True)

    assert downloads == []


def test_the_default_backfill_fetches_no_snapshots(monkeypatch):
    """History and hotel info are separate runs, so neither does the other's work."""
    calls, downloads = [], []
    _backfill_blob(monkeypatch, calls, downloads=downloads).backfill()

    assert calls == []
    assert [stream for stream, *_ in downloads] == config.pms['url_compo']["LogUris"]


def test_naming_streams_explicitly_fetches_no_snapshots(monkeypatch):
    """backfill(event_streams=[...]) is a targeted re-run; it must stay targeted."""
    calls = []
    _backfill_blob(monkeypatch, calls).backfill(event_streams=["roompicks"])

    assert calls == []


def test_parse_only_fetches_no_snapshots(monkeypatch):
    """parse_only rebuilds from the local cache, and snapshots are never cached."""
    calls = []
    _backfill_blob(monkeypatch, calls).backfill(parse_only=True)

    assert calls == []


# ---- daily_backfill_schema_parity ----
# Backfill and the daily run write into the same parquet folder, so a field must get the
# same type from both. Backfill parses via Arrow (nulls keep their type); the daily run parses

SITE_PARITY = "FSRIVER"


def _daily_table(records):
    """What the daily extract path builds for one log blob, through the real pipeline."""
    api = object.__new__(PMSAPI)
    blob = "\n".join(json.dumps(r) for r in records).encode()
    nested, stored = api._plan_schema([blob])
    assert stored is not None, "daily path parsed nothing"
    return api._storage_table(blob, nested, stored)


def _daily_type(records, field):
    """The type the daily extract path writes for `field`."""
    buffer = io.BytesIO()
    pq.write_table(_daily_table(records), buffer, compression="snappy")
    return pq.read_schema(io.BytesIO(buffer.getvalue())).field(field).type


def _backfill_type(records, stream, field, tmp_path):
    """The type the backfill path writes for `field`."""
    blob = tmp_path / "cache" / stream / "a.gz"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(gzip.compress("\n".join(json.dumps(r) for r in records).encode()))

    instance = object.__new__(PMSBackfill)
    instance.from_date = "2022-01-01"
    instance.work_dir = tmp_path / "work"
    written = instance._write_periods([blob], stream, SITE_PARITY)
    assert written, "backfill wrote nothing"
    return pq.read_schema(next(iter(written.values()))).field(field).type


def _room(room_id, rflag):
    return {"eventTime": "2026-06-01T10:00:00Z",
            "data": {"Details": {"SiteId": SITE_PARITY, "GroupCode": "BEDROOMS",
                                 "Id": room_id, "RFlag": rflag}}}


def _blockday(block_id, remaining):
    return {"EventType": "BlockDayUpdated", "Id": block_id, "Time": "2026-06-01T10:00:00Z",
            "AllotmentRef": "GA0001", "SiteId": SITE_PARITY, "ForDate": "2026-09-01",
            "RemainingRooms": remaining, "Revenues": []}


def test_a_null_does_not_turn_a_boolean_into_text():
    """RFlag written as the string 'False' silently empties clean.rooms, which does == False."""
    field = "data.Details.RFlag"

    assert _daily_type([_room(1, True), _room(2, False)], field) == pa.bool_()
    assert _daily_type([_room(1, True), _room(2, None)], field) == pa.bool_(), \
        "a null RFlag must stay boolean, not become text"


def test_boolean_type_matches_backfill_when_the_daily_batch_has_a_null(tmp_path):
    field = "data.Details.RFlag"
    daily = _daily_type([_room(1, True), _room(2, None)], field)
    backfill = _backfill_type([_room(1, True), _room(2, False)], "rooms", field, tmp_path)

    assert daily == backfill, f"daily={daily} backfill={backfill}"


def test_a_boolean_column_survives_the_roundtrip_for_downstream_comparison():
    """clean.rooms filters on == False and clean.statuscodes on == True."""
    out = _daily_table([_room(1, True), _room(2, False), _room(3, None)]).to_pandas()

    assert (out["data.Details.RFlag"] == False).sum() == 1
    assert (out["data.Details.RFlag"] == True).sum() == 1


def test_a_null_does_not_widen_an_integer_to_double(tmp_path):
    """The original crash: a null RemainingRooms made the daily file double against
    backfill's int64, and pa.concat_tables refused to merge the folder."""
    daily = _daily_type([_blockday(1, 5), _blockday(2, None)], "RemainingRooms")
    backfill = _backfill_type([_blockday(1, 5), _blockday(2, None)], "blockdays",
                              "RemainingRooms", tmp_path)

    assert daily == backfill, f"daily={daily} backfill={backfill}"


def _backfill_table(records, stream, tmp_path, tag="bf"):
    blob = tmp_path / tag / "cache" / stream / "a.gz"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(gzip.compress("\n".join(json.dumps(r) for r in records).encode()))

    instance = object.__new__(PMSBackfill)
    instance.from_date = "2022-01-01"
    instance.work_dir = tmp_path / tag / "work"
    written = instance._write_periods([blob], stream, SITE_PARITY)
    return pq.read_table(next(iter(written.values())))


def test_a_daily_file_and_a_backfill_file_concatenate_without_promotion(tmp_path):
    """The end state: read_parquet's permissive fallback should never need to fire, because
    the two writers agree. This is the exact folder that raised int64 vs double."""
    history = [_blockday(1, 5), _blockday(2, 7)]
    today = [_blockday(9, 5), _blockday(10, None)]        # a BlockDayDeleted today

    daily = _daily_table(today)
    backfill = _backfill_table(history, "blockdays", tmp_path)
    shared = [c for c in daily.column_names if c in backfill.column_names]

    combined = pa.concat_tables([backfill.select(shared), daily.select(shared)])

    assert combined.num_rows == 4
    assert combined.schema.field("RemainingRooms").type == pa.int64()


def test_integers_survive_nulls_across_several_blobs():
    """Schema is planned across every blob, so a null in one cannot retype the column."""
    api = object.__new__(PMSAPI)
    blobs = [
        "\n".join(json.dumps(r) for r in [_blockday(1, 5), _blockday(2, 6)]).encode(),
        "\n".join(json.dumps(r) for r in [_blockday(3, None), _blockday(4, 8)]).encode(),
    ]
    nested, stored = api._plan_schema(blobs)
    parts = [api._storage_table(b, nested, stored) for b in blobs]
    combined = pa.concat_tables(parts)

    assert combined.schema.field("RemainingRooms").type == pa.int64()
    assert combined.schema.field("Id").type == pa.int64()
    assert combined.column("RemainingRooms").null_count == 1


# ---- monthly_backfill ----
# The backfill must file the current year by month, matching what the daily run writes.
# One yearly file plus the daily monthly ones would make clean count those months twice.

SITE_MONTHLY, STREAM = "FSRIVER", "roompicks"
THIS_YEAR = config.this_year.year


def _blob(tmp_path: Path, times: list) -> Path:
    """One cached log blob holding a record per timestamp."""
    payload = "\n".join(json.dumps({"time": t, "data.Reference": f"IB{i}"})
                        for i, t in enumerate(times))
    path = tmp_path / "blob.gz"
    path.write_bytes(gzip.compress(payload.encode()))
    return path


@pytest.fixture
def backfill(tmp_path):
    instance = object.__new__(PMSBackfill)
    instance.from_date = "2022-01-01"
    instance.work_dir = tmp_path / "work"
    instance.cache_dir = tmp_path / "cache"
    return instance


def _written(backfill, tmp_path, times) -> dict:
    paths = backfill._write_periods([_blob(tmp_path, times)], STREAM, SITE_MONTHLY)
    return {p.name: pq.ParquetFile(p).metadata.num_rows for p in paths.values()}


def test_a_closed_year_lands_in_one_yearly_file(backfill, tmp_path):
    written = _written(backfill, tmp_path,
                       ["2024-02-05T10:00:00Z", "2024-08-17T10:00:00Z"])

    assert written == {f"{SITE_MONTHLY}_{STREAM}_2024.parquet": 2}


def test_the_current_year_is_split_by_month(backfill, tmp_path):
    """This is the whole point: these names must match what the daily run writes."""
    written = _written(backfill, tmp_path,
                       [f"{THIS_YEAR}-02-05T10:00:00Z", f"{THIS_YEAR}-02-20T10:00:00Z",
                        f"{THIS_YEAR}-08-17T10:00:00Z"])

    assert written == {f"{SITE_MONTHLY}_{STREAM}_{THIS_YEAR}-02-01.parquet": 2,
                       f"{SITE_MONTHLY}_{STREAM}_{THIS_YEAR}-08-01.parquet": 1}


def test_closed_and_current_years_are_filed_differently_in_one_pass(backfill, tmp_path):
    written = _written(backfill, tmp_path,
                       ["2023-06-01T10:00:00Z", "2024-06-01T10:00:00Z",
                        f"{THIS_YEAR}-06-01T10:00:00Z"])

    assert set(written) == {f"{SITE_MONTHLY}_{STREAM}_2023.parquet",
                            f"{SITE_MONTHLY}_{STREAM}_2024.parquet",
                            f"{SITE_MONTHLY}_{STREAM}_{THIS_YEAR}-06-01.parquet"}


def test_january_of_the_current_year_is_dated_like_any_other_month(backfill, tmp_path):
    """January is only special in a closed year. In the current one it is a month like the rest,
    so it carries a day and cannot be mistaken for the whole year."""
    written = _written(backfill, tmp_path, [f"{THIS_YEAR}-01-09T10:00:00Z"])

    assert list(written) == [f"{SITE_MONTHLY}_{STREAM}_{THIS_YEAR}-01-01.parquet"]


def test_a_row_with_no_usable_time_still_lands_somewhere(backfill, tmp_path):
    written = _written(backfill, tmp_path, ["None", "2024-03-02T10:00:00Z"])

    assert sum(written.values()) == 2


def test_every_row_survives_the_split(backfill, tmp_path):
    times = [f"{THIS_YEAR}-{m:02d}-15T10:00:00Z" for m in range(1, 13)]
    written = _written(backfill, tmp_path, times)

    assert len(written) == 12
    assert sum(written.values()) == 12


# ---- backfill_optional_stream_skip ----
# The backfill sweeps the same streams as the daily run, so a 404 on an optional one
# means the same thing: the property never sends it. Same rule, same SKIPPED row.

@pytest.fixture
def clean_buffer_optional():
    etl_status.reset(now=datetime(2026, 9, 15, 9, 0, 0))
    yield
    etl_status.reset()


def _http_error(status_code):
    response = type("R", (), {"status_code": status_code})()
    return requests.HTTPError(f"{status_code} Error", response=response)


def _rows_for(status):
    return [r for r in etl_status.rows() if r["status"] == status]


def _backfill_optional(monkeypatch, groups=None, raises=None):
    bf = object.__new__(PMSBackfill)
    bf.groups = groups or [("FSLAKE", "FSLAKE", 1)]
    bf.from_date = "2022-01-01"
    bf.cache_dir = bf.work_dir = None

    def download(self, event_stream, group_id, site_id):
        if raises is not None:
            raise raises
        return []

    monkeypatch.setattr(PMSBackfill, "_download_stream", download)
    monkeypatch.setattr(PMSBackfill, "_cached_blobs", lambda self, *a, **k: [])
    monkeypatch.setattr(PMSBackfill, "_process_one",
                        lambda self, *t: etl_status.record(etl_status.OK))
    return bf


# --- the shared rule ---

@pytest.mark.usefixtures('clean_buffer_optional')
def test_an_optional_stream_404_is_recognised():
    assert PMSAPI._is_optional_404(_http_error(404), "allotments")


@pytest.mark.usefixtures('clean_buffer_optional')
def test_a_required_stream_404_is_not():
    assert not PMSAPI._is_optional_404(_http_error(404), "roompicks")


@pytest.mark.usefixtures('clean_buffer_optional')
def test_a_server_error_on_an_optional_stream_is_not():
    """A 500 is the PMS being broken, not the property opting out."""
    assert not PMSAPI._is_optional_404(_http_error(500), "allotments")


@pytest.mark.usefixtures('clean_buffer_optional')
def test_an_exception_carrying_no_response_is_not():
    assert not PMSAPI._is_optional_404(ValueError("boom"), "allotments")


# --- the backfill applies it ---

@pytest.mark.usefixtures('clean_buffer_optional')
def test_the_backfill_skips_an_optional_stream_that_404s(monkeypatch):
    bf = _backfill_optional(monkeypatch, raises=_http_error(404))
    bf.backfill(event_streams=["allotments"])

    skips = _rows_for(etl_status.SKIPPED)
    assert len(skips) == 1
    assert skips[0]["site_id"] == "FSLAKE"
    assert skips[0]["stream"] == "allotments"
    assert _rows_for(etl_status.ERROR) == []


@pytest.mark.usefixtures('clean_buffer_optional')
def test_the_backfill_still_errors_on_a_required_stream_that_404s(monkeypatch):
    bf = _backfill_optional(monkeypatch, raises=_http_error(404))
    bf.backfill(event_streams=["roompicks"])

    errors = _rows_for(etl_status.ERROR)
    assert errors, "a missing required stream must stay loud"
    assert errors[0]["stream"] == "roompicks"
    assert _rows_for(etl_status.SKIPPED) == []


@pytest.mark.usefixtures('clean_buffer_optional')
def test_backfill_rows_name_their_hotel_and_stream(monkeypatch):
    """An unattributed row hides behind the Admin tab's filters."""
    bf = _backfill_optional(monkeypatch, raises=_http_error(500))
    bf.backfill(event_streams=["roompicks"])

    errors = _rows_for(etl_status.ERROR)
    assert errors
    assert errors[0]["group_id"] == "FSLAKE"
    assert errors[0]["site_id"] == "FSLAKE"
    assert errors[0]["stream"] == "roompicks"


# --- each mode names itself ---

@pytest.mark.usefixtures('clean_buffer_optional')
def test_the_history_sweep_is_tagged_backfill(monkeypatch):
    bf = _backfill_optional(monkeypatch, raises=_http_error(404))
    bf.backfill(event_streams=["allotments"])

    assert {r["step"] for r in etl_status.rows()} == {"backfill"}


@pytest.mark.usefixtures('clean_buffer_optional')
def test_the_snapshot_sweep_is_tagged_hotel_info(monkeypatch):
    bf = _backfill_optional(monkeypatch)
    bf.backfill(hotel_info_only=True)

    assert etl_status.rows(), "expected the snapshot sweep to record something"
    assert {r["step"] for r in etl_status.rows()} == {"hotel_info"}
