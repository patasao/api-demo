"""Roll a year's twelve monthly files into one yearly file, on demand.

The daily run writes one parquet per month, so a folder gains twelve files a year and
clean lists and downloads every one of them. This folds a finished year back into a
single file, named by the year alone - "_2024" rather than "_2024-01-01". Only a complete
year is touched: ten months combined into a "yearly" file would look whole and be short.

Run:  python -m process.api_combine_monthly      (or run this file directly)
"""

# Standard library: in-memory byte buffers, regex, the import path, timestamps and paths.
import io
import re
import sys
from datetime import datetime
from pathlib import Path

# pyarrow reads, joins and writes parquet tables.
import pyarrow as pa
import pyarrow.parquet as pq

# Run directly and only process/ lands on sys.path, so put the repo root back.
if __package__ in (None, ""):
    # Add the folder above process/ to the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Project modules: settings, logging, local file storage.
import config
from services.logger import get_logger, log_context
from services.local_storage import LocalStore

# Create the logger for this file.
logger = get_logger('api_combine_monthly')


# Combines the twelve monthly parquet files of a past year into one yearly file.
class MonthlyCombiner:
    # A year is complete only when all 12 monthly files exist.
    MONTHS = 12

    # Set up the site list and the file store.
    def __init__(self, group_ids: list = None):
        # Use all sites from config when group_ids is None. Otherwise use the given list.
        self.groups = config.pms["sites"] if group_ids is None else list(group_ids)
        # One local store both reads and writes.
        self._reader = self._uploader = LocalStore()

    # ── Reading the folder ─────────────────────────────────────────────────

    # Group the files by year and month. Only the file names are used.
    @staticmethod
    def _months_by_year(files: list, site_id: str, event_stream: str) -> dict:
        """{year: {month: file}} for the monthly parquets of one site and stream."""
        # Match names like '<site>_<stream>_YYYY-MM-01.parquet'. Groups 1 and 2 are year and month.
        # re.escape makes the site and stream names match as plain text.
        pattern = re.compile(
            rf"^{re.escape(site_id)}_{re.escape(event_stream)}_(\d{{4}})-(\d{{2}})-01\.parquet$")
        # Map of year -> {month -> file item}.
        found = {}
        # Check each file in the folder listing.
        for item in files:
            match = pattern.match(item["name"])
            # Keep only the files whose names match the monthly pattern.
            if match:
                # Read the year and month as numbers, and store the file under them.
                year, month = int(match.group(1)), int(match.group(2))
                found.setdefault(year, {})[month] = item
        return found

    # ── Combining one year ─────────────────────────────────────────────────

    # Read one parquet file by its id (its path) as an Arrow table.
    def _read_table(self, item: dict):
        return pq.read_table(io.BytesIO(self._reader._get_file_bytes(item["id"])))

    # Combine the monthly files of one site, one stream and one year into one file.
    def _combine_year(self, group_id: str, site_id: str, event_stream: str,
                      year: int, by_month: dict) -> None:
        """Read all twelve, archive every one of them, then write the year under its own name."""
        # Build the folder paths: the stream folder, and 'temp' for archived months.
        base = f"{config.paths['raw_dir']}/{group_id}/{site_id}"
        folder, archive = f"{base}/{event_stream}", f"{base}/temp"

        # Read all twelve months in order, January (1) to December (12).
        tables = [self._read_table(by_month[m]) for m in range(1, self.MONTHS + 1)]
        # Join the tables into one table. This fails when the months have different column types.
        try:
            combined = pa.concat_tables(tables)
        # Arrow raises these errors when the column types do not match.
        except (pa.lib.ArrowInvalid, pa.lib.ArrowTypeError):
            # Months of one year can differ where a field first appeared mid-year.
            # Log a warning, then join again. 'permissive' casts columns to a common type.
            logger.warning(f"{year}: schema mismatch across months — resolving.")
            combined = pa.concat_tables(tables, promote_options="permissive")

        # Write the combined table to an in-memory parquet file, with snappy compression.
        buffer = io.BytesIO()
        pq.write_table(combined, buffer, compression="snappy")

        # Archive first. Uploading first would leave the months in the folder AND inside the
        # yearly file - silently doubled. This way a failure looks obviously short instead.
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        # Move each monthly file to the temp folder. Add the timestamp to its new name.
        for month in range(1, self.MONTHS + 1):
            name = by_month[month]["name"]
            self._uploader.move_file(f"{folder}/{name}", archive,
                                     f"{name[:-len('.parquet')]}_{stamp}.parquet")

        # Name the yearly file by year only, e.g. '<site>_<stream>_2024.parquet', and upload it.
        yearly = f"{site_id}_{event_stream}_{year}.parquet"
        self._uploader.upload_bytes(buffer.getvalue(), folder, yearly)
        # Log the year, the file name and the row count.
        logger.info(f"{year}: combined {self.MONTHS} months into {yearly} "
                    f"({combined.num_rows:,} rows)")

    # ── Entry point ────────────────────────────────────────────────────────

    def combine(self) -> None:
        """Combine every complete past year, for every site and log stream."""
        # Only years before the current year can be combined.
        current_year = config.this_year.year
        # Counters for the summary log line at the end.
        combined = skipped = 0

        # Go through every site. Fields after site_id in the tuple are ignored.
        for group_id, site_id, *_ in self.groups:
            # Go through every event stream (the LogUris types in config).
            for event_stream in config.pms['url_compo']["LogUris"]:
                # Tag every log line in this block with the site and the stream.
                with log_context(f"{group_id}/{site_id}", event_stream):
                    # List the parquet files in the stream folder of this site.
                    base = f"{config.paths['raw_dir']}/{group_id}/{site_id}"
                    files = self._reader._list_parquet_files(f"{base}/{event_stream}")

                    # Group the files by year and handle the years in order, oldest first.
                    for year, by_month in sorted(self._months_by_year(
                            files, site_id, event_stream).items()):
                        # Skip the current year and later years.
                        if year >= current_year:
                            continue      # December would be rewritten by the next daily run
                        # Skip a year that has fewer than 12 monthly files, and count it.
                        if len(by_month) < self.MONTHS:
                            logger.info(f"{year}: {len(by_month)}/{self.MONTHS} months "
                                        f"— incomplete, skipping")
                            skipped += 1
                            continue
                        # Combine the year. On an error, log it and continue with the next year.
                        try:
                            self._combine_year(group_id, site_id, event_stream, year, by_month)
                            combined += 1
                        except Exception as exc:
                            logger.error(f"{year}: combine failed: {exc}", exc_info=True)

        # Log how many years were combined and how many were skipped.
        logger.info(f"Combine complete: {combined} year(s) combined, {skipped} skipped.")


# Run the combine only when this file is run directly.
if __name__ == "__main__":
    MonthlyCombiner().combine()
