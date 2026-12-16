# Standard library: gzip unpacks log files, io holds bytes in memory, json parses text.
import gzip
import io
import json
# time.sleep() pauses between retries; requests makes the HTTP calls.
import time
import requests
# numpy and pandas hold tabular data; pyarrow builds and writes parquet tables.
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as paj
import pyarrow.parquet as pq
# config holds URLs, API keys, site lists, dates and storage paths for the run.
import config
# Thread-pool helper, date tools and HTTP retry tools.
from concurrent.futures import as_completed
from datetime import datetime, timedelta
from requests.adapters import HTTPAdapter
# Network errors that mean the download broke part way, so a retry may help.
from requests.exceptions import ChunkedEncodingError, ConnectionError as RequestsConnectionError, Timeout
from urllib3.util.retry import Retry
# Project services: logging, local file storage, the mock API, run status.
from services.logger import get_logger, log_context, ContextThreadPoolExecutor
from services.local_storage import LocalStore
from services import mock_api
from services import etl_status
# Helpers that make every parquet file share one fixed column layout (schema).
from process.arrow_schema import conform, flatten_schema, storage_schema, unify_schemas

# Logger for this module; messages are tagged 'api_extract_data'.
logger = get_logger('api_extract_data')

# Value types that hold other values; they are saved as JSON text, not as str().
CONTAINERS = (list, dict, tuple, np.ndarray)

# ── Shared session with connection pooling + automatic retries ──────────────
def _build_session(retries: int = 3, backoff: float = 0.5, pool_maxsize: int = 200) -> requests.Session:
    """Return a session with a retry strategy and keep-alive connection pooling.
    pool_maxsize must cover peak concurrency or urllib3 discards and re-handshakes connections."""
    # Create one session. A session reuses open connections between calls.
    session = requests.Session()
    # Retry a GET up to 3 times on 429 (too many requests) or 5xx (server error).
    # Wait 0.5s, then 1s, then 2s between tries.
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist={429, 500, 502, 503, 504},
        allowed_methods={"GET"},
    )
    # Attach the retry rule and a connection pool to the session.
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=20,       # concurrent TCP connections
        pool_maxsize=pool_maxsize, # max pooled connections per host
    )
    # Use the adapter for both https:// and http:// URLs.
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    # Demo: answer the fake API hosts from local files instead of the network.
    if config.pms.get('use_mock'):
        mock_api.mount(session)
    # Give the ready session back to the caller.
    return session

# Base class: one simple JSON GET that any API class can reuse.
class ExtractAPIData:
    # (connect, read). requests defaults to no timeout, so a server that accepts a socket
    # then stops sending bytes hangs the worker forever - five of them stalled a whole run.
    REQUEST_TIMEOUT = (10, 120)

    def connect_api(self, url: str, headers: dict, session: requests.Session | None = None) -> dict:
        """Method to connect api (reuses session when provided)."""
        # Use the shared session if given, else the plain requests module.
        requester = session or requests
        # GET the URL. Wait max 10s to connect and 120s for data.
        response = requester.get(url, headers=headers, timeout=self.REQUEST_TIMEOUT)
        # Raise an error on any 4xx or 5xx status, then return the parsed JSON body.
        response.raise_for_status()
        return response.json()

# PMS (Property Management System) client. It reads event logs per site.
class PMSAPI(ExtractAPIData):
    # Root URL of the PMS API, read from config.
    BASE_URL = config.pms['base_url']
    MAX_WORKERS = 30          # parallelism for log-file downloads
    EXTRACT_WORKERS = 6       # parallelism for outer site/endpoint loop
    FETCH_ATTEMPTS = 4        # body-read attempts per log file (1 + 3 retries)
    OVERLAP_DAYS = 5          # early in a month, refresh the previous one too
    FETCH_BACKOFF = 0.5       # seconds, doubled each retry

    def __init__(self, group_ids: list = None):
        # `is None`, not `or`: an explicit empty list means no sites, not "use them all".
        self.groups = config.pms["sites"] if group_ids is None else list(group_ids)
        # One month, not the year to date: the yearly window grew every day and by
        # December was re-fetching twelve months on every run.
        self.from_date = config.dates['this_month_str']
        # Each group has its own API key, so the auth header is built per request.
        self.headers = {"Content-Type": "application/json"}
        # One shared session for the whole run (connection pooling)
        self._session = _build_session()
        # Local storage for the raw parquet. One object both lists and writes files.
        self._uploader = LocalStore()
        self._reader = self._uploader

    # ── URL helpers ────────────────────────────────────────────────────────

    @staticmethod
    # Return the first-day dates of the months to refresh, as 'YYYY-MM-DD' text.
    def _period_starts(today=None) -> list:
        """Months this run refreshes. Early in a month the previous one is refreshed too,
        so an outage spanning the boundary does not lose its tail forever."""
        # Use today's date from config unless a test passes another date.
        today = today or config.today_date
        # Always refresh the current month.
        this_month = today.replace(day=1)
        starts = [this_month]
        # In the first 5 days of a month, also refresh last month. It goes first in the list.
        if today.day <= PMSAPI.OVERLAP_DAYS:
            starts.insert(0, (this_month - timedelta(days=1)).replace(day=1))
        # Format each month start as 'YYYY-MM-DD'.
        return [d.strftime("%Y-%m-%d") for d in starts]

    # Build the API URL for one stream at one site.
    def _build_url(self, endpoint: str, event_stream: str, group_id: str, site_id: str,
                   from_date: str = None) -> str:
        """A snapshot has no time axis, so only a log index takes ?from=."""
        # Shape: <base>/<endpoint>/<stream>/<group>/<site>.
        url = f"{self.BASE_URL}/{endpoint}/{event_stream}/{group_id}/{site_id}"
        # BlobUris (snapshot) URL has no date. LogUris URL adds ?from=<month start>.
        # ?from= returns one log blob per day from that date onward.
        return url if endpoint == "BlobUris" else f"{url}?from={from_date or self.from_date}"

    # Build request headers for one group.
    def _headers(self, group_id: str) -> dict:
        """Auth header for one group. Never cached on self — extract() runs groups in threads."""
        # Copy the shared headers and add this group's API key.
        return {**self.headers, "x-api-key": config.pms['api_keys'][group_id]}

    # ── Decompression / parsing ────────────────────────────────────────────

    @staticmethod
    # Unzip a downloaded log file.
    def _decompress(content: bytes) -> bytes:
        """Gunzip a log payload, passing an already-plain body straight through."""
        # Try gzip first. If the body is not gzip, return it as it is.
        try:
            return gzip.decompress(content)
        except gzip.BadGzipFile:
            return content

    # Slow but safe parser. Turn raw log text into a pandas table.
    def _parse_to_dataframe(self, text: str) -> pd.DataFrame:
        """Parse one log blob: single object, array, JSONL, or values glued with no
        delimiter (2024/03/08 roompicks) - raw_decode walks all of them."""
        # Remove outer spaces. Empty text gives an empty table.
        text = text.strip()
        if not text:
            return pd.DataFrame()

        # raw_decode reads one JSON value and says where it ended.
        decoder = json.JSONDecoder()
        # records collects rows; idx is the read position; end is the text length.
        records, idx, end = [], 0, len(text)
        # Loop until the read position reaches the end of the text.
        while idx < end:
            while idx < end and text[idx] in " \t\r\n\x1e":   # \x1e: RFC 7464 separator
                idx += 1
            # Stop if only spaces were left.
            if idx >= end:
                break
            # Read the next JSON value. A list adds many rows; an object adds one row.
            obj, idx = decoder.raw_decode(text, idx)
            records.extend(obj) if isinstance(obj, list) else records.append(obj)

        # Turn the rows into a table. Nested keys become 'Parent.Child' columns.
        return pd.json_normalize(records)

    # -- Arrow assembly (shared with the backfill) -------------------------

    # Turn one log blob (bytes) into a pyarrow table.
    def _table_from_bytes(self, data: bytes, schema=None):
        """Parse one log blob. Uses pyarrow's NDJSON reader, which releases the GIL,
        and falls back to the original walk for array or record-separator payloads."""
        # A blob with only spaces has no rows.
        if not data.strip():
            return None

        # An explicit schema keeps date-like fields as their original text.
        options = (paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="infer")
                   if schema is not None else paj.ParseOptions())
        # Fast path: read the bytes as NDJSON (one JSON object per line).
        try:
            table = paj.read_json(io.BytesIO(data), parse_options=options)
        # If the fast reader cannot parse the blob, log it and use the slow parser.
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
            logger.warning(f"fast parse failed ({type(exc).__name__}), using fallback parser.")
            frame = self._parse_to_dataframe(data.decode("utf-8"))
            # Slow parser found no rows, so return nothing.
            if frame.empty:
                return None
            # Convert the pandas table to a pyarrow table.
            table = pa.Table.from_pandas(frame, preserve_index=False)

        # Split nested (struct) columns into flat 'Parent.Child' columns.
        # Repeat until no nested column is left.
        while any(pa.types.is_struct(field.type) for field in table.schema):
            table = table.flatten()
        # Return the flat table.
        return table

    # Return two schemas: the nested one for reading and the flat one for saving.
    def _plan_schema(self, blobs):
        """First pass: derive the one schema every blob gets written into, so a null in
        today's batch cannot retype a field the way pandas inference would."""
        # Schemas from the fast reader (nested) and from the slow parser (already flat).
        nested_schemas, flat_schemas = [], []
        # Look at every blob and skip empty ones.
        for data in blobs:
            if not data.strip():
                continue
            # Record the schema the fast reader finds for this blob.
            try:
                nested_schemas.append(paj.read_json(io.BytesIO(data)).schema)
            # If the fast reader fails, take the schema from the slow parser instead.
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                frame = self._parse_to_dataframe(data.decode("utf-8"))
                if not frame.empty:
                    flat_schemas.append(pa.Table.from_pandas(frame, preserve_index=False).schema)

        # No blob had data, so there is no schema.
        if not nested_schemas and not flat_schemas:
            return None, None

        # Nested schema drives the fast reader; the flat one is what gets written.
        nested = unify_schemas(nested_schemas) if nested_schemas else None
        stored = storage_schema(
            unify_schemas(([flatten_schema(nested)] if nested else []) + flat_schemas))
        return nested, stored

    # Read one blob and reshape it to the planned stored schema.
    def _storage_table(self, data: bytes, nested, stored):
        """Second pass: one blob reshaped to exactly `stored`."""
        # Read the blob with the nested schema. Stop if it has no rows.
        table = self._table_from_bytes(data, nested)
        if table is None:
            return None

        # Use pandas to clean the values.
        frame = table.to_pandas()
        # Keep true/false columns as nullable booleans.
        for field in table.schema:
            if pa.types.is_boolean(field.type):
                frame[field.name] = frame[field.name].astype("boolean")  # keeps nulls out of object dtype
        # Clean object columns, convert back to pyarrow, then force the stored schema.
        table = pa.Table.from_pandas(self._sanitise_df(frame), preserve_index=False)
        return conform(table, stored)

    # -- Parallel log fetching ---------------------------------------------

    # Download one URL. Retry when the body breaks during the read.
    def _get_with_retry(self, url: str, headers: dict) -> requests.Response:
        """GET a URL, re-requesting on truncated bodies.
        Those surface while reading the body, so the session Retry never sees them."""
        # Try up to 4 times in total.
        for attempt in range(self.FETCH_ATTEMPTS):
            try:
                # GET the URL with the shared session and the (10s, 120s) timeout.
                response = self._session.get(url, headers=headers,
                                             timeout=self.REQUEST_TIMEOUT)
                # Raise on 4xx/5xx status. Return the response on success.
                response.raise_for_status()
                return response
            # Timeout is not a ConnectionError, so without it here a stall would escape.
            except (ChunkedEncodingError, RequestsConnectionError, Timeout) as exc:
                # Last try failed, so pass the error up.
                if attempt == self.FETCH_ATTEMPTS - 1:
                    raise
                # Wait 0.5s, 1s, then 2s before the next try.
                delay = self.FETCH_BACKOFF * (2 ** attempt)
                logger.warning(f"Incomplete read (attempt {attempt + 1}), retrying in {delay}s: {exc}")
                time.sleep(delay)

    # Download one log file and unzip it.
    def _fetch_blob(self, index: int, log_url: str, headers: dict) -> tuple[int, bytes]:
        """Fetch one log URL; returns (index, decompressed bytes) to preserve order."""
        # Keep the index so the results can go back in the original order.
        return index, self._decompress(self._get_with_retry(log_url, headers).content)

    # Download many log files at the same time and join them into one table.
    def _fetch_event_logs(self, log_urls: list[str], headers: dict):
        """Fetch every event-log file in parallel, then combine them under one schema.
        Schema is planned across all blobs first - per-blob inference is what let a nulled
        int64 land as double and collide with the backfill's file for the same folder."""
        # No log files means no data.
        if not log_urls:
            return None

        # Map from list position to downloaded bytes.
        results: dict[int, bytes] = {}
        # Run up to 30 downloads at the same time.
        with ContextThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            # Start one download per URL. Remember each URL's position.
            futures = {
                executor.submit(self._fetch_blob, i, url, headers): i
                for i, url in enumerate(log_urls)
            }
            # Collect each download as it finishes. future.result() raises if it failed.
            for future in as_completed(futures):
                index, data = future.result()
                results[index] = data

        # Put the blobs back in the original URL order.
        blobs = [results[i] for i in sorted(results)]
        # Pass 1: plan one schema for all blobs. Stop if there is no data.
        nested, stored = self._plan_schema(blobs)
        if stored is None:
            return None

        # Pass 2: reshape each blob to that schema and drop empty ones.
        parts = [table for table in (self._storage_table(b, nested, stored) for b in blobs)
                 if table is not None]
        # Join all parts into one table.
        return pa.concat_tables(parts) if parts else None

    # ── Per-site fetch ─────────────────────────────────────────────────────

    # Saved apart, but read off another stream's snapshot: (source stream, EventType kept).
    # A bulk block upload is in the blockdays snapshot and never in its history.
    DERIVED_SNAPSHOTS = {"blockdayuploads": ("blockdays", "BlockDayUpload"),
                         "allotmentsnapshot": ("allotments", None)}

    # Fetch one stream for one site and return it as one pyarrow table.
    def get_data(self, endpoint: str, event_stream: str, group_id: str, site_id: str,
                 from_date: str = None):
        """Retrieve and combine all event-log data for one endpoint/site."""
        # For a derived stream, read its source stream and keep only one EventType.
        source, keep = self.DERIVED_SNAPSHOTS.get(event_stream, (event_stream, None))
        # Build the URL and headers, then ask the API for the list of blob URLs.
        url = self._build_url(endpoint, source, group_id, site_id, from_date)
        headers = self._headers(group_id)
        data = self.connect_api(url, headers, session=self._session)

        # BlobUris: one snapshot of the current state. It may be one URL or a list.
        if endpoint == "BlobUris":
            snapshot = data["snapshot"]
            urls = snapshot if isinstance(snapshot, list) else [snapshot]
            # Download the snapshot file(s).
            table = self._fetch_event_logs(urls, headers)
            # For a derived stream, keep only rows of the wanted EventType.
            if keep and table is not None and "EventType" in table.column_names:
                table = table.filter(pc.equal(table.column("EventType"), keep))
            return table
        # LogUris: event history. 'eventLogs' holds one blob URL per day since ?from=.
        elif endpoint == "LogUris":
            return self._fetch_event_logs(data["eventLogs"], headers)
        # Any other endpoint is a setup error. Log it and return nothing.
        else:
            logger.error(f"Unknown endpoint in get_data: {url}")
            return None

    # ── Serialise & save ───────────────────────────────────────────────────

    @staticmethod
    # Turn numpy values into plain Python values. Works inside lists and dicts too.
    def _to_native(value):
        """Unwrap numpy containers and scalars so json.dumps can round-trip them."""
        # Arrays become lists; each item is converted too.
        if isinstance(value, np.ndarray):
            return [PMSAPI._to_native(v) for v in value.tolist()]
        # Dicts keep their keys; each value is converted.
        if isinstance(value, dict):
            return {k: PMSAPI._to_native(v) for k, v in value.items()}
        # Lists and tuples become lists.
        if isinstance(value, (list, tuple)):
            return [PMSAPI._to_native(v) for v in value]
        # A single numpy number becomes a plain Python number.
        if isinstance(value, np.generic):
            return value.item()
        return value

    @staticmethod
    # Clean text-like (object) columns before saving to parquet.
    def _sanitise_df(df: pd.DataFrame) -> pd.DataFrame:
        """Convert object columns: JSON-serialise container values, rest to str.
        Arrow hands back ndarray for list columns, and str() on one is not round-trippable."""
        # Check each object column.
        for col in df.select_dtypes(include="object").columns:
            # Use the first non-empty value to guess what the column holds.
            valid = df[col].dropna()
            first_valid = valid.iloc[0] if not valid.empty else None
            # Lists and dicts become JSON text.
            if isinstance(first_valid, CONTAINERS):
                df[col] = df[col].apply(
                    lambda x: json.dumps(PMSAPI._to_native(x), default=str)
                    if isinstance(x, CONTAINERS) else x
                )
            elif isinstance(first_valid, (bool, np.bool_)):
                # A null drops a bool column to object; str() would write "True"/"False" and
                # silently empty clean.rooms (== False) and clean.statuscodes (== True).
                df[col] = df[col].astype("boolean")
            # Anything else becomes text.
            else:
                df[col] = df[col].astype(str)
        # Return the cleaned table.
        return df

    # Build the parquet file name.
    def _file_name(self, site_id: str, event_stream: str, endpoint: str,
                   from_date: str = None) -> str:
        """One snapshot, one stable name, so a re-run replaces it rather than stacking beside it.
        Log files keep the date - a folder holds one per year and they must accumulate."""
        # Snapshot: '<site>_<stream>.parquet'. Log: '<site>_<stream>_<YYYY-MM-DD>.parquet'.
        if endpoint == "BlobUris":
            return f"{site_id}_{event_stream}.parquet"
        return f"{site_id}_{event_stream}_{from_date or self.from_date}.parquet"

    # Move old snapshot files out of the stream folder.
    def _archive_stale_snapshots(self, group_id: str, site_id: str, event_stream: str,
                                 keep: str) -> None:
        """Move every snapshot but the one about to be written into temp/.
        read_parquet concatenates a whole folder, so two snapshots would double the rows."""
        # Folder paths: <raw dir>/<group>/<site>/<stream>.
        base = f"{config.paths['raw_dir']}/{group_id}/{site_id}"
        folder = f"{base}/{event_stream}"
        # Time stamp added to archived file names, for example 20260101120000.
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")

        # List every parquet file in the folder. Skip the file to keep.
        for found in self._reader._list_parquet_files(folder):
            name = found["name"]
            if name == keep:
                continue
            # A stale file left behind is untidy; a lost snapshot is data loss.
            try:
                self._uploader.move_file(f"{folder}/{name}", f"{base}/temp",
                                         f"{name[:-len('.parquet')]}_{stamp}.parquet")
                logger.info(f"  archived {name} -> temp/")
            # Log a failed move as a warning. Do not stop the run.
            except Exception as exc:
                logger.warning(f"Could not archive {name}: {exc}")

    # Write one table as parquet to the raw folder.
    def _save(self, table, group_id: str, site_id: str, event_stream: str,
              endpoint: str = "LogUris", from_date: str = None) -> None:
        # Pick the file name and the target folder.
        file_name = self._file_name(site_id, event_stream, endpoint, from_date)
        sp_dest = f"{config.paths['raw_dir']}/{group_id}/{site_id}/{event_stream}"

        # Write the table into memory as parquet with snappy compression.
        buffer = io.BytesIO()
        pq.write_table(table, buffer, compression="snappy")

        # Before a new snapshot, move the old ones away.
        if endpoint == "BlobUris":
            self._archive_stale_snapshots(group_id, site_id, event_stream, file_name)

        # Upload the bytes. A file with the same name is replaced.
        self._uploader.upload_bytes(buffer.getvalue(), sp_dest, file_name)
        logger.info(f"{file_name} saved to the raw folder.\n")

    # ── Single task unit (run in thread pool) ──────────────────────────────

    @staticmethod
    # True when a 404 (not found) comes from a stream that a site may not have.
    def _is_optional_404(exc: Exception, event_stream: str) -> bool:
        """A 404 on an optional stream means the property never sends it - normal, not a
        failure. Anything else, and every required stream, stays an error."""
        # Read the HTTP status code from the error, if there is one.
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return code == 404 and event_stream in etl_status.OPTIONAL_STREAMS

    @classmethod
    # True when a 404 is for the new month in its first 5 days.
    def _is_month_not_started(cls, exc: Exception, endpoint: str, from_date: str,
                              today=None) -> bool:
        """A 404 on the new month in its first days: a quiet hotel has no events yet, so no
        log file exists. The same run re-reads last month, which still errors if it fails."""
        # Read the status code and the first day of this month.
        code = getattr(getattr(exc, "response", None), "status_code", None)
        today = today or config.today_date
        this_month = today.replace(day=1).strftime("%Y-%m-%d")
        # All must hold: 404, LogUris, this month, and day 1 to 5.
        return (code == 404 and endpoint == "LogUris" and from_date == this_month
                and today.day <= cls.OVERLAP_DAYS)

    # Stream that every live hotel writes each night, used as the "site is open" check.
    LIVE_STREAM = "fintransactions"

    # True when a 404 is for this month but the hotel is live, just quiet on this stream.
    def _is_quiet_this_month(self, exc: Exception, endpoint: str, event_stream: str,
                             group_id: str, site_id: str, from_date: str, today=None) -> bool:
        """Any day of the month: if this month's financial log exists, the hotel is open and
        simply had no events on this stream. If that log is missing too, it stays an error."""
        code = getattr(getattr(exc, "response", None), "status_code", None)
        today = today or config.today_date
        this_month = today.replace(day=1).strftime("%Y-%m-%d")
        # Only a 404 on this month's log; the live stream itself can't vouch for itself.
        if not (code == 404 and endpoint == "LogUris" and from_date == this_month
                and event_stream != self.LIVE_STREAM):
            return False
        # Ask for this month's financial log; any failure means "can't tell", so an error.
        url = self._build_url(endpoint, self.LIVE_STREAM, group_id, site_id, from_date)
        try:
            data = self.connect_api(url, self._headers(group_id),
                                    session=getattr(self, "_session", None))
        except Exception:
            return False
        logs = data.get("eventLogs") if isinstance(data, dict) else data
        return bool(logs)

    @staticmethod
    # Return a short, plain reason for an API error.
    def _error_hint(exc: Exception, from_date: str, today=None) -> str:
        """A plain lead-in for the status message, so the cause reads before the URL."""
        # No status code means the network failed before the API answered.
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code is None:
            return "No response from the PMS API"
        # 401/403: the API key was refused.
        if code in (401, 403):
            return "The PMS API refused the API key"
        # 5xx: the API had an error.
        if code >= 500:
            return "PMS API server error"
        # Any other code except 404.
        if code != 404:
            return f"PMS API answered {code}"
        # For a 404, say which month has no log.
        today = today or config.today_date
        this_month = today.replace(day=1)
        last_month = (this_month - timedelta(days=1)).replace(day=1)
        if from_date == this_month.strftime("%Y-%m-%d"):
            return "No log for this month"
        if from_date == last_month.strftime("%Y-%m-%d"):
            return "Previous month's log is missing"
        # Other months: name the month, for example 'No log for Jan 2026'.
        try:
            return f"No log for {datetime.strptime(from_date, '%Y-%m-%d'):%b %Y}"
        except (TypeError, ValueError):
            return "No log found"

    # Do the full job for one task: fetch, then save.
    def _process_one(self, endpoint: str, event_stream: str, group_id: str, site_id: str,
                     from_date: str = None) -> None:
        """Fetch → conform → save for one (endpoint, event_stream, group, site) combo."""
        # Tag log lines and status rows with this site and stream.
        with log_context(f"{group_id}/{site_id}", event_stream), \
             etl_status.status_scope(group_id=group_id, site_id=site_id, stream=event_stream):
            try:
                # Fetch the table and log its size.
                logger.info(f"Fetching: {endpoint}")
                table = self.get_data(endpoint, event_stream, group_id, site_id, from_date)
                rows = table.num_rows if table is not None else 0
                cols = table.num_columns if table is not None else 0
                logger.info(f"  Shape: ({rows}, {cols})")

                # Save only when there are rows. Zero rows is logged as an error.
                if rows:
                    self._save(table, group_id, site_id, event_stream, endpoint, from_date)
                else:
                    logger.error(f"Empty result for {endpoint} — parquet NOT saved.\n")

            # Sort the error: expected skip, early-month gap, or real failure.
            except Exception as exc:
                # Site has no such stream: mark it SKIPPED, not failed.
                if self._is_optional_404(exc, event_stream):
                    logger.info(f"No {event_stream} stream upstream - skipping")
                    etl_status.record(etl_status.SKIPPED,
                                      f"no {event_stream} stream at the PMS")
                # New month has no events yet: only a warning.
                elif self._is_month_not_started(
                        exc, endpoint, from_date or getattr(self, "from_date", None)):
                    logger.warning(f"No {event_stream} events yet this month - "
                                   "nothing to fetch until the hotel's first one")
                # Hotel is open (financial log exists) but quiet on this stream: a warning.
                elif self._is_quiet_this_month(
                        exc, endpoint, event_stream, group_id, site_id,
                        from_date or getattr(self, "from_date", None)):
                    logger.warning(f"No {event_stream} events this month, but the hotel is "
                                   f"live ({self.LIVE_STREAM} has logs) - nothing to fetch")
                else:
                    # The body holds the real reason; the status line alone says only "Bad Request".
                    body = getattr(getattr(exc, "response", None), "text", "") or ""
                    hint = self._error_hint(exc, from_date or getattr(self, "from_date", None))
                    logger.error(f"{hint}: Failed [{endpoint}]: {exc}"
                                 + (f" | {body[:500]}" if body else ""))

    # ── Main entry point ───────────────────────────────────────────────────

    # Public entry point. Log status rows under the 'extract' step.
    def extract(self) -> None:
        """Run the full ingestion pipeline — all combos fetched in parallel."""
        with etl_status.status_scope(step="extract"):
            self._extract()

    def _extract(self) -> None:
        # LogUris only: snapshots change rarely and are pulled by the backfill instead.
        # One task per month as well, so each writes its own file.
        periods = self._period_starts()
        # One task for each month, stream and site.
        tasks = [
            ("LogUris", event_stream, group_id, site_id, period)
            for period in periods
            for event_stream in config.pms['url_compo']["LogUris"]
            for group_id, site_id, *_ in self.groups
        ]

        # Log how many tasks will run.
        logger.info(f"Starting extraction: {len(tasks)} task(s) across {self.EXTRACT_WORKERS} workers.")

        # Run up to 6 tasks at the same time.
        with ContextThreadPoolExecutor(max_workers=self.EXTRACT_WORKERS) as executor:
            # Start every task and remember which task each future belongs to.
            futures = {
                executor.submit(self._process_one, *task): task
                for task in tasks
            }
            # As each task ends, log any error it did not catch.
            for future in as_completed(futures):
                endpoint, event_stream, group_id, site_id, *_ = futures[future]
                if future.exception():
                    # Scoped, not just tagged: an unattributed ERROR row hides behind the
                    # Admin tab's filters.
                    with log_context(f"{group_id}/{site_id}", event_stream), \
                         etl_status.status_scope(group_id=group_id, site_id=site_id,
                                                 stream=event_stream):
                        logger.error(f"Unhandled exception for {endpoint}: {future.exception()}")

        # All tasks are done.
        logger.info("Extraction complete.")

