"""One-off historical backfill for the PMS event logs.

The API only accepts `?from=`, so history is pulled from FROM_DATE in one sweep and
split on write: one parquet per closed year, one per month for the current year. A whole
year is named "_2024"; a month keeps the day, "_2026-08-01", matching what the daily run
writes. If the two disagreed, clean would count the current year's months twice.

Run:  python -m process.api_backfill_data      (or run this file directly)
"""

# Standard library: hashing, regex, system path, threads, dates, file paths, URL parts.
import hashlib
import re
import sys
from concurrent.futures import as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

# pyarrow builds tables in memory and writes parquet (a column file format).
# RequestException is the base error for any failed HTTP call.
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from requests import RequestException

# Run directly and only process/ lands on sys.path, so put the repo root back.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Project modules: settings, the daily API extractors this file extends, and logging.
import config
from process.api_extract_data import PMSAPI, _build_session
from services import etl_status
from services.logger import get_logger, log_context, ContextThreadPoolExecutor

# One logger for this script; its name tags every log line.
logger = get_logger('api_backfill_data')


# Re-runs the PMS history. It reuses the daily extractor and adds caching and splitting.
class PMSBackfill(PMSAPI):
    # Earliest day to pull history from, as YYYY-MM-DD.
    FROM_DATE = "2024-07-01"   # where the demo event history starts
    DOWNLOAD_WORKERS = 64          # network-bound, so well above core count
    # Local folders: downloaded blobs are kept in the cache; built parquet goes to work.
    CACHE_DIR = Path(".backfill_cache")
    WORK_DIR = Path(".backfill_work")

    # Each stream stamps its records with a differently-cased time field.
    TIME_COLUMN = {
        "allotments": "Time",
        "blockdays": "Time",
        "fintransactions": "eventTime",
        "maintenancewindows": "eventTime",
        "roompicks": "time",
    }

    # Every argument is optional; None means use the class default above.
    def __init__(self, from_date: str | None = None, cache_dir=None, work_dir=None,
                 group_ids: list | None = None):
        # Forwarded, not defaulted here: a recovery usually wants one site, not all of them.
        super().__init__(group_ids)
        # Store the start date and the two folders, falling back to the class defaults.
        self.from_date = from_date or self.FROM_DATE
        self.cache_dir = Path(cache_dir or self.CACHE_DIR)
        self.work_dir = Path(work_dir or self.WORK_DIR)
        # One shared HTTP session. Its pool is 16 larger than the thread count so threads never wait.
        self._session = _build_session(pool_maxsize=self.DOWNLOAD_WORKERS + 16)

    # ── Phase 1: download to a local cache (resumable) ──────────────────────

    # The API writes one blob per day, at .../<stream>/<group>/<site>/YYYY/MM/DD/0000.
    _BLOB_DAY = re.compile(r"/(\d{4})/(\d{2})/(\d{2})/")

    # Static method: it needs no instance, so other static methods can call it too.
    @staticmethod
    def _blob_date(log_url: str):
        """The day a blob covers, read from its path. None when the URL carries no date."""
        # Look for /YYYY/MM/DD/ in the URL path, ignoring the query string.
        match = PMSBackfill._BLOB_DAY.search(urlsplit(log_url).path)
        # Turn the three matched numbers into a date, or return None if there was no match.
        return date(*map(int, match.groups())) if match else None

    @staticmethod
    def _cache_is_stale(path: Path, log_url: str) -> bool:
        """A day's blob is appended to until that day ends, so a copy taken on or before
        it holds only part of the day. 2026/08/31 cached at 12:05 cost us 159 events."""
        # A URL with no date cannot be judged by day, so treat the copy as good.
        day = PMSBackfill._blob_date(log_url)
        if day is None:
            return False
        # Stale when the file was last saved on or before the day it covers.
        return datetime.fromtimestamp(path.stat().st_mtime).date() <= day

    def _cache_path(self, site_id: str, event_stream: str, log_url: str) -> Path:
        """Key on host and path only — the query string carries a token that rotates
        every time the index is fetched, which would miss the cache on every run."""
        # Hash host + path and keep the first 16 hex characters as the file name.
        parts = urlsplit(log_url)
        digest = hashlib.sha1(f"{parts.netloc}{parts.path}".encode()).hexdigest()[:16]
        # Layout: cache/<site>/<stream>/<hash>.gz (gz = gzip-compressed).
        return self.cache_dir / site_id / event_stream / f"{digest}.gz"

    def _adopt_legacy_blob(self, path: Path, event_stream: str) -> None:
        """Move a blob down from the old site-less folder onto its own site's shelf.
        The digest already names one site's log, so adopting beats downloading again."""
        # Old layout had no site folder: cache/<stream>/<hash>.gz.
        legacy = self.cache_dir / event_stream / path.name
        # If an old copy exists, create the new folder and move the file into it.
        if legacy.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            legacy.replace(path)

    def _cached_blobs(self, site_id: str, event_stream: str) -> list[Path]:
        """Every already-downloaded blob for one site's stream, one per distinct payload.
        Runs before the cache-key fix stored each log twice, so deduplicate by content."""
        # Collect unique paths, the content hashes seen so far, and a duplicate count.
        paths, seen, duplicates = [], set(), 0
        # Walk the site's stream folder in name order so runs are repeatable.
        for path in sorted((self.cache_dir / site_id / event_stream).glob("*.gz")):
            # Hash the full file bytes; same bytes means same payload.
            digest = hashlib.sha1(path.read_bytes()).hexdigest()
            # Skip a file whose content we already have.
            if digest in seen:
                duplicates += 1
                continue
            # First time we see this content: remember it and keep the path.
            seen.add(digest)
            paths.append(path)
        # Log how many blobs we kept, and the duplicate count only if there were any.
        logger.info(f"{len(paths)} cached blob(s)"
                    + (f", {duplicates} duplicate(s) ignored" if duplicates else ""))
        return paths

    def _remote_size(self, log_url: str, headers: dict):
        """Bytes the API holds for one blob, or None when it will not say.
        A HEAD carries no body, so asking before every cached blob is cheap."""
        # Send a HEAD request (headers only, no file body) for the blob.
        try:
            response = self._session.head(log_url, headers=headers,
                                          timeout=self.REQUEST_TIMEOUT)
            # Raise on an HTTP error, else read the size header as an integer.
            response.raise_for_status()
            return int(response.headers["Content-Length"])
        # Any network, missing-header or bad-number error means the size is unknown.
        except (RequestException, KeyError, TypeError, ValueError):
            return None

    def _is_cache_usable(self, path: Path, log_url: str, headers: dict) -> bool:
        """Trust a cached blob only at the exact size the API reports. When the API will
        not give one, fall back to the day it covers: a same-day copy is still growing."""
        # Ask the API how big the blob is now.
        remote = self._remote_size(log_url, headers)
        # No size from the API: use the date check instead.
        if remote is None:
            return not self._cache_is_stale(path, log_url)
        # Size known: the cache is good only if the byte counts match exactly.
        return path.stat().st_size == remote

    def _download_one(self, site_id: str, event_stream: str, log_url: str,
                      headers: dict) -> Path:
        """Fetch one log blob unless the cached copy is already the full size upstream.
        Writes via a .part file so a killed run never leaves a truncated blob."""
        # Work out where this blob lives in the cache.
        path = self._cache_path(site_id, event_stream, log_url)
        # Not in the new layout yet: try to move an old-layout copy over first.
        if not path.exists():
            self._adopt_legacy_blob(path, event_stream)
        # A non-empty cached copy exists: reuse it if it is complete.
        if path.exists() and path.stat().st_size:
            if self._is_cache_usable(path, log_url, headers):
                return path
            # Cached copy is incomplete, so fall through and download again.
            logger.info(f"  cached blob short of upstream, re-fetching: {path.name}")

        # Make the folder, then download the blob with the parent class retry logic.
        path.parent.mkdir(parents=True, exist_ok=True)
        content = self._get_with_retry(log_url, headers).content
        # Write to a .part file first, then rename it. A rename is atomic (all or nothing).
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(path)
        return path

    def _download_stream(self, event_stream: str, group_id: str, site_id: str) -> list[Path]:
        """Download every log file for one stream, skipping the ones already cached in full."""
        # Build the LogUris index URL. It lists one blob URL per day since from_date.
        index_url = self._build_url("LogUris", event_stream, group_id, site_id)
        # Auth headers for this group, then fetch the list of blob URLs.
        headers = self._headers(group_id)
        log_urls = self.connect_api(index_url, headers, session=self._session)["eventLogs"]
        logger.info(f"{len(log_urls)} log file(s) since {self.from_date}")

        # One slot per URL so results keep the index order, whatever order threads finish.
        paths: list[Path | None] = [None] * len(log_urls)
        # Counters for failed and finished downloads.
        failures = done = 0

        # Download in parallel. This executor also copies the log context into each thread.
        with ContextThreadPoolExecutor(max_workers=self.DOWNLOAD_WORKERS) as executor:
            # Map each submitted job (future) to its position in the URL list.
            futures = {
                executor.submit(self._download_one, site_id, event_stream, url, headers): i
                for i, url in enumerate(log_urls)
            }
            # Handle each job as soon as it finishes, in any order.
            for future in as_completed(futures):
                index = futures[future]
                # Store the path. A failure is logged and counted, not raised, so others continue.
                try:
                    paths[index] = future.result()
                except Exception as exc:
                    failures += 1
                    logger.error(f"log {index} failed after retries: {exc}")
                # Log progress every 250 finished downloads.
                done += 1
                if done % 250 == 0:
                    logger.info(f"  {done}/{len(log_urls)} downloaded")

        # Report missing blobs; a rerun picks them up because good ones are cached.
        if failures:
            logger.error(f"{failures} log file(s) unavailable — rerun to retry them.")
        # Return only the blobs that downloaded.
        return [p for p in paths if p is not None]

    # ── Phase 2: parse and split by period ─────────────────────────────────

    def _blob_bytes(self, path: Path) -> bytes:
        """Decompressed contents of one cached blob."""
        # Read the gzip file and unzip it with the parent class helper.
        return self._decompress(path.read_bytes())

    def _year_array(self, table: pa.Table, time_col: str):
        """Year per row, from the stream's own time column; nulls fall back to from_date."""
        # Fallback year: the first 4 characters of from_date.
        default = int(self.from_date[:4])
        # No time column at all: every row gets the fallback year.
        if time_col not in table.column_names:
            return pa.chunked_array([pa.array([default] * table.num_rows, pa.int32())])

        # Pick how to read the year from the column's data type.
        column = table.column(time_col)
        # Column is all nulls: every year is null for now.
        if pa.types.is_null(column.type):
            years = pa.chunked_array([pa.nulls(table.num_rows, pa.int32())])
        # Real timestamp type: take the year part directly.
        elif pa.types.is_timestamp(column.type):
            years = pc.year(column).cast(pa.int32())
        # Text column: handled below.
        else:
            # Sanitised nulls arrive as the text "None", so only cast what looks like a year.
            text = pc.utf8_slice_codeunits(column.cast(pa.string()), 0, 4)
            text = pc.if_else(pc.match_substring_regex(text, r"^\d{4}$"), text,
                              pa.scalar(None, pa.string()))
            years = pc.cast(text, pa.int32(), safe=False)

        # Count rows with no year and warn, so missing times are visible in the log.
        missing = pc.sum(pc.cast(pc.is_null(years), pa.int64())).as_py() or 0
        if missing:
            logger.warning(f"{missing} row(s) had no usable {time_col}; filed under {default}.")
        # Replace null years with the fallback year.
        return pc.fill_null(years, default)

    def _month_array(self, table: pa.Table, time_col: str):
        """Month per row, from the stream's own time column; nulls fall back to January."""
        # No time column: every row goes to January (month 1).
        if time_col not in table.column_names:
            return pa.chunked_array([pa.array([1] * table.num_rows, pa.int32())])

        # Same type checks as _year_array, but for the month part.
        column = table.column(time_col)
        if pa.types.is_null(column.type):
            months = pa.chunked_array([pa.nulls(table.num_rows, pa.int32())])
        # Timestamp type: take the month part directly.
        elif pa.types.is_timestamp(column.type):
            months = pc.month(column).cast(pa.int32())
        # Text like 2026-08-...: characters 5-6 are the month; keep only two digits.
        else:
            text = pc.utf8_slice_codeunits(column.cast(pa.string()), 5, 7)
            text = pc.if_else(pc.match_substring_regex(text, r"^\d{2}$"), text,
                              pa.scalar(None, pa.string()))
            months = pc.cast(text, pa.int32(), safe=False)
        # Replace null months with January.
        return pc.fill_null(months, 1)

    def _period_keys(self, table: pa.Table, time_col: str):
        """One bucket per row: yearly for a closed year, monthly for the current one.
        The current year must match the daily run's files or clean counts months twice."""
        # Get the year and month of each row.
        years = self._year_array(table, time_col)
        months = self._month_array(table, time_col)
        # True for rows in the current year (from config).
        current = pc.equal(years, config.this_year.year)
        # Current year keeps its month; closed years all use month 1.
        month_or_january = pc.if_else(current, months, pa.scalar(1, pa.int32()))
        # Key = year * 100 + month, e.g. 202608. A closed year gives 202401.
        return pc.add(pc.multiply(years, 100), month_or_january)

    @staticmethod
    def _period_name(key: int) -> str:
        """202401 -> "2024" for a closed year, 202608 -> "2026-08-01" for a month of the
        current one. Only the current year is split, so only it needs a day in the name."""
        # Split the key back into year and month.
        year, month = key // 100, key % 100
        # Closed year: just the year. Current year: the first day of the month.
        return str(year) if year != config.this_year.year else f"{year}-{month:02d}-01"

    @staticmethod
    def _period_last_day(name: str) -> date:
        """Last day a period covers, from its name: "2024" ends 31 Dec, "2026-09-01" ends 30 Sep."""
        # A 4-character name is a whole year, so it ends on 31 Dec.
        if len(name) == 4:
            return date(int(name), 12, 31)
        # Month name: day 28 + 4 days is always next month; its day 1 minus 1 day is month end.
        start = date.fromisoformat(name)
        return (start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)

    def _covered_periods(self, periods: dict, blob_paths: list[Path]) -> dict:
        """Periods the cache saw end. Publishing one it did not would overwrite a complete
        remote file with a truncated one - a cache from 29 Sep lost 29-30 Sep at four sites."""
        # No blobs means no proof any period is complete.
        if not blob_paths:
            return {}
        # Newest save date of any cached blob = when the cache was last refreshed.
        refreshed = max(datetime.fromtimestamp(p.stat().st_mtime).date() for p in blob_paths)
        # Keep only periods that ended before that date.
        kept = {k: p for k, p in periods.items() if self._period_last_day(k) < refreshed}
        # Warn for each period left out, so the user knows to download again.
        for key in sorted(set(periods) - set(kept)):
            logger.warning(f"  {key} not published: cache last refreshed "
                           f"{refreshed}, before it ended - rerun without parse_only")
        return kept

    @staticmethod
    def _superseded_names(name: str) -> list:
        """Names an earlier layout gave the same rows. A closed year was once written as
        "_2024-01-01"; left in place, clean would read it alongside "_2024" and double it."""
        # Match <prefix>_<4-digit year>.parquet and capture both parts.
        match = re.fullmatch(r"(.+)_(\d{4})\.parquet", name)
        # Return the old month-style name for a year file; other names have none.
        return [f"{match.group(1)}_{match.group(2)}-01-01.parquet"] if match else []

    def _write_periods(self, blob_paths: list[Path], event_stream: str, site_id: str) -> dict:
        """Parse every blob and stream rows into one parquet per period.
        Two passes: the first unifies schemas, the second writes — memory stays at one blob."""
        # Time column for this stream; eventTime is the default.
        time_col = self.TIME_COLUMN.get(event_stream, "eventTime")

        # Same two passes the daily run makes, so both write identical types.
        # Re-read per pass rather than holding every blob — history runs to thousands of files.
        nested, schema = self._plan_schema(self._blob_bytes(p) for p in blob_paths)
        # Stop if no blob held a record we could read.
        if schema is None:
            logger.error("no parseable records found.")
            return {}

        # Create the local output folder for this stream.
        out_dir = self.work_dir / event_stream
        out_dir.mkdir(parents=True, exist_ok=True)

        # One open parquet writer and one output path per period key.
        writers: dict = {}
        paths: dict = {}
        # try/finally makes sure every writer is closed, even after an error.
        try:
            for path in blob_paths:
                # Parse one blob into a table with the shared schema; skip it if empty.
                table = self._storage_table(self._blob_bytes(path), nested, schema)
                if table is None:
                    continue
                # Find the period of every row.
                keys = self._period_keys(table, time_col)

                # For each period in this blob, take its rows and skip an empty slice.
                for key in pc.unique(keys).to_pylist():
                    part = table.filter(pc.equal(keys, key))
                    if not part.num_rows:
                        continue
                    # First rows for this period: name the file and open a writer for it.
                    if key not in writers:
                        name = f"{site_id}_{event_stream}_{self._period_name(key)}.parquet"
                        paths[key] = out_dir / name
                        writers[key] = pq.ParquetWriter(paths[key], schema, compression="snappy")
                    # Append this slice to the period's file.
                    writers[key].write_table(part)
        finally:
            # Close all writers; this finishes each parquet file.
            for writer in writers.values():
                writer.close()

        # Log the row count of each file written.
        for key in sorted(paths):
            logger.info(f"  {paths[key].name}: {pq.ParquetFile(paths[key]).metadata.num_rows:,} rows")
        # Keyed by period start, so callers read "2024-01-01" rather than 202401.
        return {self._period_name(key): path for key, path in paths.items()}

    # ── Phase 3: archive then upload ───────────────────────────────────────

    def _publish(self, local_path: Path, group_id: str, site_id: str, event_stream: str) -> None:
        """Move any existing remote file into temp/, then upload the new one."""
        # Folders: <raw dir>/<group>/<site>, with stream and temp subfolders.
        base = f"{config.paths['raw_dir']}/{group_id}/{site_id}"
        destination, archive = f"{base}/{event_stream}", f"{base}/temp"
        name = local_path.name

        # Timestamp added to archived file names so old copies never clash.
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")

        # Archive the current name and any old-layout name for the same rows.
        for stale in (name, *self._superseded_names(name)):
            # Move to temp/ as <name>_<stamp>.parquet. It returns True only if a file was moved.
            if self._uploader.move_file(f"{destination}/{stale}", archive,
                                        f"{stale[:-len('.parquet')]}_{stamp}.parquet"):
                logger.info(f"  archived existing {stale} -> temp/")

        # Upload the new file, then log its size in MB.
        self._uploader.upload_file(local_path, destination, name)
        logger.info(f"  {name} uploaded ({local_path.stat().st_size / 1e6:.1f} MB)")

    # ── Entry point ────────────────────────────────────────────────────────

    def backfill(self, event_streams: list[str] | None = None, parse_only: bool = False,
                 hotel_info_only: bool = False) -> None:
        """Run the full historical pull, one stream at a time to keep memory flat.
        parse_only reuses what is already cached and skips the API entirely."""
        # Snapshot-only mode: refresh hotel info and stop.
        if hotel_info_only:
            self._backfill_hotel_info()
            return

        # Use the given streams, or every LogUris stream from config.
        streams = event_streams or config.pms['url_compo']["LogUris"]
        # Describe the mode for the start log line.
        mode = "parse-only, from cache" if parse_only else f"from {self.from_date}"
        logger.info(f"Backfill {mode}: {len(streams)} stream(s), cache at {self.cache_dir}")

        # Record ETL status under the 'backfill' step for the whole run.
        with etl_status.status_scope(step="backfill"):
            # Loop over every site, then every stream for that site.
            for group_id, site_id, *_ in self.groups:
                for event_stream in streams:
                    self._sweep_history(event_stream, group_id, site_id, parse_only)

        logger.info("Backfill complete. Cached blobs kept for reruns — delete .backfill_cache to reclaim disk.")

    def _sweep_history(self, event_stream: str, group_id: str, site_id: str,
                       parse_only: bool) -> None:
        """Download, split and publish one stream's whole history for one site.
        Scoped, not just tagged: an unattributed row hides behind the Admin tab's filters."""
        # Tag logs with site and stream, and record status for this site and stream.
        with log_context(f"{group_id}/{site_id}", event_stream), \
             etl_status.status_scope(group_id=group_id, site_id=site_id, stream=event_stream):
            # Note the start time for the duration log.
            started = datetime.now()
            logger.info("=== start ===")
            try:
                # Not `blobs`: that name also held the snapshot list, and rebinding
                # it here sent cache paths to the snapshot fetch as stream names.
                cached = (self._cached_blobs(site_id, event_stream) if parse_only
                          else self._download_stream(event_stream, group_id, site_id))
                # Nothing cached or downloaded: log it and move on.
                if not cached:
                    logger.error("no log data available — skipped.\n")
                    return

                # Build one parquet per period from the blobs.
                periods = self._write_periods(cached, event_stream, site_id)
                # From cache only: drop periods the cache may not hold in full.
                if parse_only:
                    periods = self._covered_periods(periods, cached)
                # Save each period file to the raw folder.
                for period_path in periods.values():
                    self._publish(period_path, group_id, site_id, event_stream)

                logger.info(f"done in {datetime.now() - started}.\n")
            # Log the error but do not raise, so other streams and sites still run.
            except Exception as exc:
                # The daily run's rule, applied here too: same streams, same meaning.
                if self._is_optional_404(exc, event_stream):
                    logger.info(f"No {event_stream} stream upstream - skipping")
                    etl_status.record(etl_status.SKIPPED,
                                      f"no {event_stream} stream at the PMS")
                # Any other error: log it with the full traceback.
                else:
                    logger.error(f"failed: {exc}\n", exc_info=True)

    def _backfill_hotel_info(self) -> None:
        """Refresh every snapshot stream for every site. A snapshot is current state with
        no history to sweep, so the daily fetch-and-save is the whole job."""
        # Snapshot streams (BlobUris) from config.
        snapshots = config.pms['url_compo']["BlobUris"]
        logger.info(f"Backfill hotel info: {len(snapshots)} snapshot(s) "
                    f"for {len(self.groups)} site(s)")

        # Record status under the 'hotel_info' step.
        with etl_status.status_scope(step="hotel_info"):
            # For each site and snapshot, run the daily fetch-and-save.
            for group_id, site_id, *_ in self.groups:
                for event_stream in snapshots:
                    self._process_one("BlobUris", event_stream, group_id, site_id)

        logger.info("Hotel info backfill complete.")




if __name__ == "__main__":
    # Snapshots first (status codes, rooms, block headers), then every event log since FROM_DATE.
    etl_status.reset()
    backfill = PMSBackfill()
    backfill.backfill(hotel_info_only=True)
    backfill.backfill()
    etl_status.flush()
