# Standard library: parse text, free memory, regex and a lock for threads.
import ast
import gc
import re
import threading
# pandas holds every table; datetime and as_completed help the parallel site runs.
import pandas as pd
from datetime import datetime
from concurrent.futures import as_completed
# Project helpers: cleaners, logging, local file storage, run status.
from .api_clean_data import Clean
from services.logger import get_logger, log_context, call_tagged, ContextThreadPoolExecutor
from services.local_storage import LocalStore
from services import etl_status, memory
# Settings, JSON parsing, numpy maths and an in-memory text buffer for CSV output.
import config
import json
import numpy as np
from io import StringIO

# One logger for this module; every message carries this name.
logger = get_logger('api_transform_data')
_CLOSES_LOCK = threading.Lock()   # fintrans and blockdays run in parallel and both need a site's closes


# Log the row count and memory use after a big step.
def _trace(label: str, df: pd.DataFrame) -> None:
    """Rows plus live memory after a step that multiplies rows. A run killed by the
    OOM killer logs nothing on its way out, so the evidence has to be written as it goes."""
    logger.info(f"{label}: {len(df):,} rows | {memory.stats()}")

# Turns cleaned PMS frames into the report tables and saves them as CSV files.
class Transform:
    # First year of raw data. A backfill starts here.
    BACKFILL_START_YEAR = 2022   # api_backfill_data.FROM_DATE - the earliest year with raw input
    # roompicks clips to this and process_actual_forecast filters on it - never drift apart.
    # 13 on purpose: one month wider than the dashboard, so pickup has last month to compare.
    _HORIZON = pd.DateOffset(months=13)

    # Memory, not cores: one site mid-explosion costs ~0.6 GB, and every site at once committed
    # 26 GB in one process on a 16 GB box. Raise only with a memory log to back it.
    SITE_WORKERS = 4

    # Set up which sites to run and which years to build.
    def __init__(self, group_ids: list = None, current_year_only: bool = True, years: list = None):
        # `is None`, not `or`: an explicit empty list means no sites, not "use them all".
        self.group_ids = config.pms['sites'] if group_ids is None else list(group_ids)
        # True = build the current year only (daily run); False = every year since 2022.
        self.current_year_only = current_year_only
        # Use the years given, else work them out from current_year_only.
        self.years = list(years) if years else self._default_years(current_year_only)

    # Number of sites to run at the same time: at most SITE_WORKERS, at least 1.
    @staticmethod
    def _site_workers(site_count: int) -> int:
        """Sites in flight at once. A pool of 0 raises, so an empty site list still asks for one."""
        return max(min(Transform.SITE_WORKERS, site_count), 1)

    # List of years to build when the caller gives none.
    @staticmethod
    def _default_years(current_year_only: bool) -> list:
        """The daily run does the current year; a backfill walks one year per pass so the
        as_of explosion stays bounded instead of spanning all history at once."""
        # The calendar year of the run date in config.
        current = config.this_year.year
        # Daily run: only this year.
        if current_year_only:
            return [current]
        # Backfill: every year from 2022 up to and including this year.
        return list(range(Transform.BACKFILL_START_YEAR, current + 1))

    # The PMS's own ids for Resident, Checked Out, Room Out Of Service and Occupied.
    # Match on the id, never the Code: each hotel names its codes its own way.
    _ARRIVED_STATUS_IDS = frozenset({103, 104, 2000, 2100})

    # Raw MarketSegment codes per occupancy category; kept in line with market_segment.csv.
    _COMP_SEGMENTS = frozenset({"COMP", "COMPLIMENTAR"})
    _HOUSE_USE_SEGMENTS = frozenset({"HOUSEUSE", "HOUSE"})

    # Find which status labels mean the guest really arrived at this site.
    @staticmethod
    def _arrived_codes(statuscodes: pd.DataFrame) -> set:
        """This site's labels for the statuses that mean the room was really taken."""
        # Turn the status ids into numbers; bad values become NaN (not a number).
        ids = pd.to_numeric(statuscodes['data.Details.StatusCodeId'], errors='coerce')
        # Keep the labels whose id is in the arrived set. Return them as a set of strings.
        return set(statuscodes.loc[ids.isin(Transform._ARRIVED_STATUS_IDS),
                                   'data.Details.Code'].astype(str))

    # Measured over every site: every echo lands within 0.53s, the nearest real rebooking
    # at 66s. See tests/test_cancel_echo.py.
    _CANCEL_ECHO = pd.Timedelta(seconds=5)

    # Remove room picks that a cancellation wrote by itself, not a real booking.
    @staticmethod
    def _drop_cancel_echo(df: pd.DataFrame) -> pd.DataFrame:
        """Drop picks the cancellation itself wrote - live, no cancel stamp, gone quiet at
        once: one room cancelled, and other rooms written half a second later."""
        # Column that holds when a pick was cancelled.
        stamp_col = 'data.RoomPick.CancellationDateUtc'
        if stamp_col not in df.columns or df.empty:
            # Raw files written before the column existed - every backfill year hits this.
            return df

        # Parse the cancel stamps to dates. No stamp at all means nothing to drop.
        own_cancel = Transform._format_date(df[stamp_col])
        if own_cancel.isna().all():
            return df

        # A reference counts as cancelled from the earliest cancel stamp on any of its picks.
        ref_cancel = own_cancel.groupby(df['data.Reference']).min()
        # Parse each event's time to a date.
        times = Transform._format_date(df['time'])

        # Small table: booking ref, pick id, event time and 'live' (True = no cancel stamp).
        span = pd.DataFrame({'ref': df['data.Reference'].to_numpy(),
                             'entity': df['data.EntityId'].to_numpy(),
                             'time': times.to_numpy(),
                             'live': own_cancel.isna().to_numpy()})
        # Per pick: first and last time seen, and whether every event was live.
        per_pick = span.groupby(['ref', 'entity']).agg(
            first_seen=('time', 'min'), last_seen=('time', 'max'), live=('live', 'all'))
        # For each pick, the cancel time of its booking (NaN if never cancelled).
        cancelled_at = per_pick.index.get_level_values('ref').map(ref_cancel)

        # Echo pick: always live, booking cancelled, first seen at or after the cancel,
        # and last seen no more than 5 seconds after it.
        echo = (per_pick['live']
                & cancelled_at.notna()
                & (per_pick['first_seen'] >= cancelled_at)
                & (per_pick['last_seen'] <= cancelled_at + Transform._CANCEL_ECHO))
        # No echoes found, so keep every row.
        if not echo.any():
            return df

        # Mark each row whose (ref, pick) pair is an echo; keep all the other rows.
        dropped = set(per_pick.index[echo])
        keep = ~pd.MultiIndex.from_arrays(
            [df['data.Reference'], df['data.EntityId']]).isin(dropped)
        # Log how many events and picks were dropped, then return the kept rows.
        logger.info(f"  dropped {(~keep).sum()} event(s) on {len(dropped)} pick(s) written by "
                    f"a cancellation: {sorted({ref for ref, _ in dropped})}")
        return df[keep]

    # Clip each row's as_of range to the given year and to the run date.
    @staticmethod
    def _as_of_bounds(as_of_min: pd.Series, as_of_max: pd.Series, year: int) -> tuple:
        """Each row's as_of span as (start, end), already trimmed to `year`. Building the
        full span and filtering the exploded rows after is what exhausted memory."""
        # lo = 1 Jan of the year; hi = 31 Dec of the year or the run date, whichever is first.
        lo = pd.Timestamp(year=year, month=1, day=1)
        hi = min(pd.Timestamp(year=year, month=12, day=31), pd.Timestamp(config.as_of_date))
        # Turn the min and max into date Series with a plain 0..n index.
        start = pd.to_datetime(pd.Series(as_of_min).reset_index(drop=True))
        end = pd.to_datetime(pd.Series(as_of_max).reset_index(drop=True))
        end = end.fillna(start).clip(upper=hi)   # no max -> the single as_of_min day
        # Start cannot be before 1 Jan of the year.
        return start.clip(lower=lo), end

    # List of daily date ranges, one per row; empty when start is after end.
    @staticmethod
    def _as_of_spans(as_of_min: pd.Series, as_of_max: pd.Series, year: int) -> list:
        """One date_range per row. Kept for blockdays, whose frames are small; the
        roompicks path uses _expand_daily instead and never builds these objects."""
        start, end = Transform._as_of_bounds(as_of_min, as_of_max, year)
        return [pd.date_range(s, e, freq='D') if pd.notna(s) and pd.notna(e) and s <= e else []
                for s, e in zip(start, end)]

    # Repeat each row once per day in its range and put that day in `column`.
    @staticmethod
    def _expand_daily(df: pd.DataFrame, column: str, starts: pd.Series, ends: pd.Series,
                      inclusive: str = "both") -> pd.DataFrame:
        """One row per day between each row's start and end, without a date_range object
        per row. "both" keeps the end day; "left" stops before it, as stay nights do."""
        # Turn starts and ends into numpy datetime arrays. 'day' is one day as a time step.
        start = pd.to_datetime(pd.Series(starts).reset_index(drop=True)).to_numpy("datetime64[ns]")
        end = pd.to_datetime(pd.Series(ends).reset_index(drop=True)).to_numpy("datetime64[ns]")
        day = np.timedelta64(1, 'D')

        # Length of each span. NaT (no date) gives an invalid span.
        span = end - start
        # Masked, not np.where: dividing a NaT span warns even when the result is discarded.
        valid = ~np.isnat(span)
        # whole = full days in the span; part_day = True if there is a left-over part day.
        whole = np.zeros(len(span), dtype=np.int64)
        part_day = np.zeros(len(span), dtype=bool)
        # Fill only the valid spans.
        if valid.any():
            whole[valid] = span[valid] // day
            part_day[valid] = (span[valid] % day) != np.timedelta64(0, 'D')

        # 'both': whole days plus one, so the end day is in. Negative spans get 0 rows.
        if inclusive == "both":
            counts = np.where(valid & (whole >= 0), whole + 1, 0)
        else:
            # A span of whole days ends exactly on the excluded day, so it holds one row
            # fewer than an unaligned one: the 1st to the 4th is three nights.
            positive = valid & ((whole > 0) | part_day)
            counts = np.where(positive, whole + part_day, 0)
        # Row counts as whole numbers.
        counts = counts.astype(np.int64)

        # total = rows to make; rows = the source row index, repeated once per new row.
        total = int(counts.sum())
        rows = np.repeat(np.arange(len(counts)), counts)
        # Position within each row's own span: a global counter minus where that span began.
        offsets = np.arange(total) - np.repeat(counts.cumsum() - counts, counts)

        # Copy the source rows, then set each copy's day = start + offset days.
        out = df.take(rows).reset_index(drop=True)
        out[column] = np.repeat(start, counts) + offsets * day
        return out

    # Free memory: drop every cleaned frame of one site from the cache.
    def _release_site(self, group_id: str, site_id: str) -> None:
        """Drop one hotel's cleaned frames once it is transformed. The trailing underscore
        keeps the prefix from reaching a site whose id starts with this one's."""
        # Cache keys look like 'group_site_name'.
        prefix = f"{group_id}_{site_id}_"
        # Make a list first, because we delete from the dict while we loop.
        for key in [k for k in self.cleaned_df if k.startswith(prefix)]:
            del self.cleaned_df[key]

    # Save the rows of one year as a CSV file in the site's trans folder.
    def _save_grouped_csv(self, df: pd.DataFrame, report_name: str, group_id: str, site_id: str, year: int) -> bool:
        """Save the cleaned grouped data to csv in the trans folder.
        Returns False on failure - a swallowed save reports success over a missing file."""
        try:
            # Empty name first, so the error log still works if the loop fails early.
            filename = ""
            # Split the table by year. Skip every year that is not the one asked for.
            for yr, group in df.groupby("year"):
                if yr != year:
                    continue
                # File name 'site report year.csv', put in the folder of the group and site.
                filename = f"{site_id} {report_name} {int(yr)}.csv"
                dest = f"{config.paths['trans_dir']}/{group_id}/{site_id}"
                # Write the CSV into memory, then upload the bytes as UTF-8.
                buf = StringIO()
                group.to_csv(buf, index=False, encoding="utf-8")
                self.sp.upload_bytes(buf.getvalue().encode("utf-8"), dest, filename)
                # Log the save and report success.
                logger.info(f"  Saved {filename} ({len(group)} rows)")
            return True
        # Any failure: log it and report False.
        except Exception as e:
            logger.error(f"Failed to save file {filename} - {e}")
            return False

    # Same as the CSV saver, but writes JSON. Not used at the moment.
    def _save_grouped_json(self, df: pd.DataFrame, report_name: str, group_id: str, site_id: str, year: int):
        """Save the cleaned grouped data to json in the trans folder."""
        try:
            filename = ""
            for yr, group in df.groupby("year"):
                if yr != year:
                    continue
                filename = f"{site_id} {report_name} {int(yr)}.json"
                dest = f"{config.paths['trans_dir']}/{group_id}/{site_id}"
                buf = StringIO()
                # orient='records' = a list of row objects; dates in ISO format.
                group.to_json(buf, orient="records", date_format="iso", indent=2)
                self.sp.upload_bytes(buf.getvalue().encode("utf-8"), dest, filename)
                logger.info(f"  Saved {filename} ({len(group)} rows)")
        except Exception as e:
            logger.error(f"Failed to save file {filename} - {e}")

    # ── the PMS business day ends at each night's audit close ────────────────
    _AUDIT_TZ = "Europe/London"
    _DEFAULT_CLOSE = pd.Timedelta(hours=27, minutes=2)   # 03:02 UK the morning after the night
    _AUDIT_GRACE = pd.Timedelta(hours=1)   # the audit's own postings land just after it starts
    # Operator code that the audit uses for its own postings.
    _AUDIT_OPERATOR = "AUTO"
    _MIN_BURST = 3   # AUTO room charges within 10 minutes that make an audit run

    @classmethod
    def _detect_closes(cls, fintrans: pd.DataFrame) -> pd.Series:
        """Each night's audit close (UTC): the start of the last burst of room charges posted as
        AUTO - the audit runs after any earlier AUTO posting. Read per night, late or early."""
        # Columns we need from the financial transactions.
        need = ['data.Details.TransId', 'data.Details.AttributableDate', 'data.Details.EntryType',
                'data.Details.ItemType', 'data.Details.OperatorCode', 'eventTime']
        # Return an empty result when the data or a column is missing.
        empty = pd.Series(dtype='datetime64[ns]')
        if fintrans is None or fintrans.empty or not set(need) <= set(fintrans.columns):
            return empty
        # Keep audit room charges only: operator AUTO, EntryType 100 (FolioCharge), ItemType 100.
        df = fintrans.loc[fintrans['data.Details.OperatorCode'].eq(cls._AUDIT_OPERATOR)
                          & fintrans['data.Details.EntryType'].eq(100)
                          & fintrans['data.Details.ItemType'].eq(100), need]
        # t = when posted; night = the stay night it belongs to (time cut to midnight).
        df = df.assign(t=cls._format_date(df['eventTime']),
                       night=cls._format_date(df['data.Details.AttributableDate']).dt.normalize())
        df = df.sort_values('t').drop_duplicates('data.Details.TransId')   # when each was posted
        # Time from the start of the night to the posting. Keep only 18 to 36 hours after.
        lag = df['t'] - df['night']
        df = df[(lag >= pd.Timedelta(hours=18)) & (lag <= pd.Timedelta(hours=36))]
        # No audit postings left, so no closes.
        if df.empty:
            return empty
        # Put each posting into a 10-minute bucket. Count postings per night and bucket.
        df['bucket'] = df['t'].dt.floor('10min')
        sizes = df.groupby(['night', 'bucket']).size().rename('n').reset_index()
        # The last real burst; a lone stray posting is no audit, so a night of only those
        # falls back to its biggest.
        real = sizes[sizes['n'] >= cls._MIN_BURST].sort_values('bucket').drop_duplicates('night', keep='last')
        # big = the busiest bucket per night. Use it only for nights with no real burst.
        big = sizes.sort_values('n').drop_duplicates('night', keep='last')
        peak = pd.concat([real, big[~big['night'].isin(real['night'])]]).set_index('night')['bucket']
        # The chosen bucket for each posting's night.
        at = df['night'].map(peak)
        # Close = the first posting from 10 minutes before to 20 minutes after that bucket.
        closes = df[(df['t'] >= at - pd.Timedelta(minutes=10))
                    & (df['t'] <= at + pd.Timedelta(minutes=20))].groupby('night')['t'].min()
        # Fix nights whose charges were posted hours too early.
        return cls._skip_early_postings(closes, df)

    _EARLY_POSTING = pd.Timedelta(hours=3)   # a burst this far before the usual close posts ahead
    # A later posting within 2 hours of the usual close time can stand in for it.
    _NEAR_USUAL = pd.Timedelta(hours=2)

    @classmethod
    def _skip_early_postings(cls, closes: pd.Series, posts: pd.DataFrame) -> pd.Series:
        """A night whose room charges were posted hours before its usual close still closes then:
        at its first later AUTO posting near the usual time, else (dropped) at the usual time."""
        # Hours after the night's midnight, in UK local time, for each UTC time t.
        def offset(t, night):
            return t.dt.tz_localize('UTC').dt.tz_convert(cls._AUDIT_TZ).dt.tz_localize(None) - night
        # Offset of each night's close. The median offset is the usual close time.
        nights = closes.index.to_series()
        off = offset(closes, nights)
        usual = off.median()
        # Early = more than 3 hours before the usual close. None early: keep all closes.
        early = off < usual - cls._EARLY_POSTING
        if not early.any():
            return closes
        # Postings on early nights that come after the early close and near the usual time.
        later = posts[posts['night'].isin(closes.index[early])]
        later = later[(later['t'] > later['night'].map(closes))
                      & ((offset(later['t'], later['night']) - usual).abs() <= cls._NEAR_USUAL)]
        # The first such posting is the new close. Early nights with none are dropped.
        moved = later.groupby('night')['t'].min()
        out = closes[~early]
        return pd.concat([out, moved]).sort_index()

    def _audit_closes(self, group_id: str, site_id: str) -> pd.Series:
        """This site's detected closes, worked out once and released with its other frames."""
        # Cache key for this site's closes.
        key = f"{group_id}_{site_id}_audit_closes"
        # Lock: two threads must not work out the same closes at once.
        with _CLOSES_LOCK:
            # Work the closes out once, from the site's fintrans, and keep them in the cache.
            if key not in self.cleaned_df:
                self.cleaned_df[key] = self._detect_closes(
                    self.cleaned_df.get(f"{group_id}_{site_id}_fintrans"))
            return self.cleaned_df[key]

    @classmethod
    def _close_table(cls, detected: pd.Series, start, end) -> pd.Series:
        """A close for every night from start to end: the detected one, else this site's usual
        local time (03:02 UK when it has none). Kept rising so a lookup can bisect it."""
        # Every night from 2 days before start to 2 days after end.
        nights = pd.date_range(start.normalize() - pd.Timedelta(days=2),
                               end.normalize() + pd.Timedelta(days=2), freq='D')
        # Default offset: 03:02 UK on the next morning.
        offset = cls._DEFAULT_CLOSE
        # With detected closes, use their median local offset as this site's usual close.
        if not detected.empty:
            local = detected.dt.tz_localize('UTC').dt.tz_convert(cls._AUDIT_TZ).dt.tz_localize(None)
            offset = (local - detected.index).median()
        # Fallback close per night in UK time, turned into UTC. Clock-change gaps shift forward.
        fallback = ((nights + offset).tz_localize(cls._AUDIT_TZ, nonexistent='shift_forward',
                                                  ambiguous='NaT')
                    .tz_convert('UTC').tz_localize(None))
        # Table of night -> close. Detected closes replace the fallback where they exist.
        table = pd.Series(fallback, index=nights)
        table.update(detected[detected.index.isin(nights)])
        # Fill gaps from the night before. cummax keeps the values rising, for searchsorted.
        return table.ffill().cummax()

    def _business_date(self, utc: pd.Series, group_id: str, site_id: str) -> pd.Series:
        """The PMS business day of each UTC time: the first night whose audit had not closed."""
        # Start with no date for every row. Work only on rows that have a time.
        out = pd.Series(pd.NaT, index=utc.index, dtype='datetime64[ns]')
        ok = utc.notna()
        if ok.any():
            # Close table that covers all the times we look up.
            table = self._close_table(self._audit_closes(group_id, site_id), utc[ok].min(), utc[ok].max())
            # searchsorted = find the first close at or after each time. Its night is the day.
            at = np.searchsorted(table.to_numpy(), utc[ok].to_numpy(), side='left')
            out[ok] = table.index[at]
        # Return plain dates, not timestamps.
        return out.dt.date

    def _before_audit_close(self, df: pd.DataFrame, group_id: str, site_id: str) -> pd.Series:
        """True for the events the PMS had seen when its night's audit closed."""
        # The night each event belongs to, at midnight.
        night = self._format_date(df['data.Details.AttributableDate']).dt.normalize()
        # Close time per row; none until we find it.
        close = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
        if night.notna().any():
            # Look up each night's close and add the 1-hour grace.
            table = self._close_table(self._audit_closes(group_id, site_id), night.min(), night.max())
            close = night.map(table) + self._AUDIT_GRACE
        # Keep rows with no close, and rows posted at or before the close.
        return close.isna() | (self._format_date(df['eventTime']) <= close)

    @staticmethod
    def _format_date(series: pd.Series) -> pd.Series:
        """Helper method to format date. Every source timestamp is naive or UTC, so utc=True
        only unifies the dtype - without it a column mixing both parses to object and .dt raises."""
        # format='mixed' = each value can use a different format. Bad values become NaT.
        return pd.to_datetime(series, format='mixed', errors="coerce", dayfirst=True, utc=True).dt.tz_localize(None)

    # Text values that mean 'no value'.
    _NULLISH = ('', 'None', 'nan', 'NaN', 'null')

    @staticmethod
    def _parse_records(value):
        """Parse a serialised list column. Backfill stringified the ndarray Arrow returns, and
        numpy separates elements with a newline instead of a comma, so restore the commas."""
        # Not text: already parsed, so return it as it is.
        if not isinstance(value, str):
            return value
        if value.strip() in Transform._NULLISH:
            return None   # a null the daily sanitiser stringified
        # Try JSON first.
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
        # Then try Python syntax, after we add the missing commas between {...} items.
        try:
            return ast.literal_eval(re.sub(r"}\s*{", "}, {", value))
        # Neither worked: no value.
        except (ValueError, SyntaxError):
            return None

    @classmethod
    def _parse_record_column(cls, series: pd.Series, site_id: str, column: str) -> pd.Series:
        """Parse a serialised list column, reporting anything left unreadable rather than
        dropping it silently - unparsed rows lose their rooms and revenue."""
        # Parse each value of the column.
        parsed = series.apply(cls._parse_records)
        # True where the raw value had real text.
        had_content = series.apply(
            lambda v: isinstance(v, str) and v.strip() not in cls._NULLISH)
        # Rows that had text but failed to parse. Warn with the count.
        lost = int((had_content & parsed.isna()).sum())
        if lost:
            logger.warning(f"{column}: {lost} value(s) could not be parsed")
        return parsed

    # A partial edit and a restatement both look like "some of the block days, in one batch",
    # so only a near-complete one counts. Above 0.8 a batch restates a whole block;
    # below it, someone is mid-edit.
    REPUSH_MIN_SHARE = 0.8

    @staticmethod
    def _closed_from(batches: list, last: int, repush: int):
        """Where to date a closure the batch at `repush` proved: the first batch after the
        block day's own last one that left it out. The re-push only proves it was already
        gone by then; the line may have ended months earlier.
        Same-day batches are the same edit still going, so a closure never lands on the day
        the block day last published a state - Step 8 would collapse its span and lose it."""
        # The business day of the block day's last batch.
        alive_until = batches[last][0]
        # First later batch on a new day, before the re-push. Else the re-push's own day.
        return next((day for day, *_ in batches[last + 1:repush] if day > alive_until),
                    batches[repush][0])

    @classmethod
    def _repush_closures(cls, blockdays: pd.DataFrame) -> pd.DataFrame:
        """The day each block day stops existing, for the ones deleted without an event.
        The PMS restates a whole block in one envelope, so a batch that repeats most of the
        block days still open for a date and skips one is proof that one is gone. Without
        this, its last state has no next update and rides as_of to the stay date."""
        # Use the batch time column '_Time' when it exists, else 'Time'.
        batch = blockdays['_Time'] if '_Time' in blockdays.columns else blockdays['Time']
        # One event per row: block, stay date, id, day, batch, order, rooms, room type.
        events = pd.DataFrame({
            'allot': blockdays['AllotmentRef'], 'for_date': blockdays['ForDate'],
            'id': blockdays['Id'], 'day': blockdays['system_date'],
            'batch': batch.astype(str), 'order': cls._format_date(blockdays['Time']),
            'rooms': pd.to_numeric(blockdays['RemainingRooms'], errors='coerce').fillna(0),
            'code': blockdays.get('RoomType.RoomTypeCode', pd.Series(None, index=blockdays.index)),
        }).dropna(subset=['for_date'])
        # Remove Id 0, the shared placeholder.
        events = events[events['id'] != 0]   # Id 0 is a shared placeholder, not one block day

        # Collect (block, stay date, id, closed day) rows here.
        closures = []
        # Work on one block and one stay date at a time.
        for (allot, for_date), block in events.groupby(['allot', 'for_date'], sort=False):
            # Per batch in time order: (day, ids, rooms per id, room type per id).
            batches = [(rows['day'].iloc[0], set(rows['id']), dict(zip(rows['id'], rows['rooms'])),
                        dict(zip(rows['id'], rows['code'])))
                       for _, rows in block.sort_values('order').groupby('batch', sort=False)]

            # What each batch's day still repeats after it. A block day left out of one batch
            # and back in the next is mid-edit, not deleted - and Step 7 keeps only the day's
            # last state anyway, so a closure there would delete a state that never applied.
            reappears, seen, on = [], set(), None
            for day, ids, *_ in reversed(batches):
                if day != on:
                    seen, on = set(), day
                reappears.append(seen.copy())
                seen |= ids
            # Put the list back in time order.
            reappears.reverse()
            # The index of the last batch that sends each id.
            final_batch = {i: k for k, (_, ids, *_) in enumerate(batches) for i in ids}

            # open_ids = alive block days; last_batch = last batch per id; rooms = last rooms.
            open_ids, last_batch, rooms = set(), {}, {}
            # Check each batch in turn.
            for k, ((day, touched, sizes, _), back_later) in enumerate(zip(batches, reappears)):
                # restated = alive ids this batch sends again; missing = alive ids it leaves out.
                restated = touched & open_ids
                missing = open_ids - touched - back_later
                # Too few restated for a re-push: only a room-type rename (recode) can close lines.
                if missing and len(restated) < cls.REPUSH_MIN_SHARE * len(open_ids):
                    missing = cls._recode_dropped(batches, k, open_ids, restated, missing,
                                                  rooms, last_batch, final_batch)
                # Every restated line changed its rooms: a pickup, so left-out lines stay alive.
                elif missing and all(sizes[i] != rooms.get(i) for i in restated):
                    missing = set()   # a pickup: it sends only the lines whose rooms changed
                # Record a closure for each missing id. Then mark them as no longer alive.
                if missing:
                    closures += [(allot, for_date, i, cls._closed_from(batches, last_batch[i], k))
                                 for i in missing]
                    open_ids -= missing
                # The ids in this batch are alive. Note this batch and their rooms.
                open_ids |= touched
                last_batch.update(dict.fromkeys(touched, k))
                rooms.update(sizes)

        # One row per closure.
        return pd.DataFrame(closures, columns=['AllotmentRef', 'ForDate', 'Id', 'closed_on'])

    @classmethod
    def _unless_updated_later(cls, closures: pd.DataFrame, blockdays: pd.DataFrame) -> pd.DataFrame:
        """A re-push can restate just the lines it re-priced: keep its closure only for a priced
        line (Accommodation > 0) that is never updated again."""
        # No closures, nothing to check.
        if closures.empty:
            return closures
        live = blockdays[blockdays['Revenues'].notna()]   # a delete's Revenues were nulled
        # Join each closure to every live update of that block day. 'index' = closure row.
        hits = closures.reset_index().merge(
            live[['AllotmentRef', 'ForDate', 'Id', 'system_date', 'Time', 'Revenues']],
            on=['AllotmentRef', 'ForDate', 'Id'])
        # later = updates on or after the closed day; before = the last update before it.
        when = cls._format_date(hits['system_date'])
        later = hits[when >= cls._format_date(hits['closed_on'])]
        before = hits[when < cls._format_date(hits['closed_on'])].sort_values('Time').groupby('index').last()
        # Accommodation Nett of that last update. Nett <= 0 means the line was not priced.
        nett = before['Revenues'].map(lambda v: cls._accommodation_nett(cls._parse_records(v)))
        free = before[nett <= 0]
        # Drop closures that were updated later, or whose line was not priced.
        return closures.drop(index=set(later['index']) | set(free.index))

    # A recode restates every live line, but dead ones still count against the line share.
    RECODE_MIN_LINE_SHARE = 0.5
    RECODE_MIN_RENAMED = 0.5

    @classmethod
    def _recode_dropped(cls, batches, k, open_ids, restated, missing, rooms, last_batch,
                        final_batch) -> set:
        """Lines a room-type rename left out: it restates most lines and 80% of the rooms, on a
        later day, and they never appear again."""
        # Batch day and its room-type codes. dead = missing lines never sent again, older day.
        day, codes = batches[k][0], batches[k][3]
        dead = {i for i in missing if final_batch[i] < k and batches[last_batch[i]][0] < day}
        # total = rooms on alive lines; held = rooms on lines this batch sends again.
        total = sum(rooms.get(i, 0) for i in open_ids)
        held = sum(rooms.get(i, 0) for i in restated)
        # Only a rename must restate every live line; an ordinary edit of a small block need not.
        # Renamed since the dead lines last spoke: a recode can rename line by line first.
        since = max((last_batch[i] for i in dead), default=k)
        renamed = sum(1 for i in restated
                      if pd.notna(codes.get(i)) and pd.notna(was := cls._code_at(batches, i, since))
                      and codes[i] != was)
        # Close the dead lines only if 80% of rooms, 50% of lines and 50% renamed all pass.
        if (dead and total > 0 and held >= cls.REPUSH_MIN_SHARE * total
                and len(restated) >= cls.RECODE_MIN_LINE_SHARE * len(open_ids)
                and renamed >= cls.RECODE_MIN_RENAMED * len(restated)):
            return dead
        # Otherwise close nothing.
        return set()

    @staticmethod
    def _code_at(batches: list, line, upto: int):
        """The room type code `line` carried as of batch `upto`, or None before it existed."""
        # Search back from batch `upto` for the last batch that sent this line.
        return next((codes[line] for *_, codes in reversed(batches[:upto + 1]) if line in codes),
                    None)

    @staticmethod
    # Accommodation items from a block day's revenue list. Not a list gives [].
    def _accommodation_lines(revenues) -> list:
        if not isinstance(revenues, (list, tuple, np.ndarray)):
            return []
        # Keep only dicts whose RevenueType is 'Accommodation'.
        return [x for x in revenues if isinstance(x, dict) and x.get('RevenueType') == "Accommodation"]

    @staticmethod
    # True if the revenue list has any Accommodation item.
    def _has_accommodation(revenues) -> bool:
        return bool(Transform._accommodation_lines(revenues))

    @staticmethod
    def _accommodation_nett(revenues) -> float:
        """Sum of a block day's Accommodation Nett; 0 when it has none or nothing parsed."""
        return float(sum(x.get('Nett') or 0 for x in Transform._accommodation_lines(revenues)))

    @staticmethod
    def _revenue_bucket(item: dict) -> str:
        """Reservation column for one revenue item: accommodation, F&B, or the rest (MOD)."""
        # Revenue group name. Older records use other field names, so try each in turn.
        group = item.get('RevenueTypeGroup') or item.get('RevenueGroupType') or item.get('RevenueType')
        if group == 'Accommodation':
            return 'accom_revenue'
        if group in ('FoodAndDrink', 'Food and Drink'):
            return 'fnb_revenue'
        return 'mod_revenue'

    @staticmethod
    def _bucket_nett(revenues, bucket: str) -> float:
        """Sum of a block day's Nett in one reservation revenue column."""
        # Not a list: no revenue.
        if not isinstance(revenues, (list, tuple, np.ndarray)):
            return 0.0
        # Add the Nett of every item that falls in this column. A missing Nett counts as 0.
        return float(sum(x.get('Nett') or 0 for x in revenues
                         if isinstance(x, dict) and Transform._revenue_bucket(x) == bucket))

    # Fields that name a line: room type and adults. Lines with the same values are siblings.
    LINE_COLS = ['RoomType.RoomTypeCode', 'RoomType.NumberOfAdults']

    def _missing_deletes(self, blockdays: pd.DataFrame, group_id: str, site_id: str) -> pd.DataFrame:
        """Closures standing in for the BlockDayDeleted events the event log never sent.
        A sweep that ends every night but one, which is never updated again, lost that message."""
        # Old data without these fields: no closures.
        if not set(self.LINE_COLS).issubset(blockdays.columns):
            return pd.DataFrame(columns=['AllotmentRef', 'ForDate', 'Id', 'closed_on'])

        # when = event time; day = its business day; gone = True for delete events.
        when = self._format_date(blockdays['Time'])
        day  = self._business_date(when, group_id, site_id)
        gone = blockdays['EventType'] == "BlockDayDeleted"

        # A line's identity is its latest one - a room type recoded before the sweep has to
        # match the siblings deleted alongside it, and Id 0 is shared by every block.
        live = (blockdays.assign(_when=when)[~gone & (blockdays['Id'] != 0)]
                .sort_values('_when').groupby('Id').last())
        # Line key = block ref + room type + adults, joined with '|'. Group the ids by key.
        live['_line'] = live[['AllotmentRef'] + self.LINE_COLS].astype(str).agg('|'.join, axis=1)
        by_line = live.groupby('_line').groups

        # Delete events with their time, day and line key. inner join = only ids we know.
        swept = (blockdays.assign(_when=when, _day=day)[gone][['Id', '_when', '_day']]
                 .join(live['_line'], on='Id', how='inner'))
        ended = set(swept['Id'])   # a sibling with its own delete needs no stand-in

        # Collect (block, stay date, id, day) rows here.
        closures = []
        # Each sweep = all deletes of one line on one business day.
        for (line, sweep_day), sweep in swept.groupby(['_line', '_day'], sort=False):
            # at = time of the last delete in the sweep. Check each sibling without its own delete.
            at = sweep['_when'].max()
            for orphan in by_line[line].difference(ended):
                # The sibling's latest state.
                row = live.loc[orphan]
                # > 0 rather than a truth test: a year written all-null reads back as NaN,
                # which is truthy, and a block day with no rooms to end is not worth a row.
                if row['_when'] >= at or not row['RemainingRooms'] > 0:
                    continue
                # Close it on the sweep's day.
                closures.append((row['AllotmentRef'], row['ForDate'], orphan, sweep_day))

        # Log the count when there are any. Return one row per closure.
        if closures:
            logger.info(f"blockdays: {len(closures)} block day(s) whose delete never arrived")
        return pd.DataFrame(closures, columns=['AllotmentRef', 'ForDate', 'Id', 'closed_on'])

    @classmethod
    def _repush_cap(cls, blockdays: pd.DataFrame, closures: pd.DataFrame) -> pd.Series:
        """Per block-day row, the first re-push after it - the day its state stops applying.
        An Id can be dropped, re-added and dropped again, so this is per row, not per Id."""
        # Key columns of a block day.
        keys = ['AllotmentRef', 'ForDate', 'Id']
        # No closures: every row gets no cap.
        if closures.empty:
            return pd.Series(pd.NaT, index=blockdays.index, dtype='datetime64[ns]')

        # Each row with its own row number in '_row'. Join to closures on the key.
        rows = blockdays[keys + ['system_date']].reset_index(names='_row')
        hits = rows.merge(closures, on=keys, how='inner')
        # Keep closures that come after the row's own day.
        hits = hits[cls._format_date(hits['closed_on']) > cls._format_date(hits['system_date'])]
        # Earliest such closure per row, lined up with the input rows.
        return (cls._format_date(hits['closed_on']).groupby(hits['_row']).min()
                .reindex(blockdays.index))

    @staticmethod
    def _one_row_per_trans(df: pd.DataFrame) -> pd.DataFrame:
        """One row per TransId: newest eventTime wins, SentToEventGrid only breaks a tie.
        Ranking the flag first kept a moved charge on the booking it left."""
        # Add the rank column. Sort so the newest event, then True flag, comes first per TransId.
        ranked = df.assign(_priority=Transform._sent_priority(df['data.Details.SentToEventGrid']))
        ranked = ranked.sort_values(['data.Details.TransId', 'eventTime', '_priority'],
                                    ascending=[True, False, True])
        # Keep the first row per TransId and remove the rank column.
        return (ranked.groupby('data.Details.TransId').first().reset_index()
                      .drop(columns='_priority'))

    @staticmethod
    def _sent_priority(series: pd.Series) -> pd.Series:
        """Rank rows: SentToEventGrid True -> 0, False/null -> 1.
        A null makes Arrow hand back object dtype, where a bare ~ raises on None."""
        # 'boolean' allows nulls; null counts as False. ~ flips it, so True gives 0.
        return (~series.astype('boolean').fillna(False)).astype(int)


    # ── Writers shared by every PMS: finished tables in, CSV files out ──

    # Reservation report columns: one row per booking and per block, as it stands now.
    RESERVATION_COLS = ['record_type', 'book_ref', 'pick_id', 'block_ref', 'group_name',
                        'created_date', 'last_update', 'booking_status', 'block_status_name',
                        'cancel_date',
                        'arrival', 'departure',
                        'market_segment', 'rate_plan', 'source_name', 'agent_name', 'room_sold',
                        'accom_revenue', 'fnb_revenue', 'mod_revenue']
    # The three revenue columns of the report.
    _REVENUE_COLS = ('accom_revenue', 'fnb_revenue', 'mod_revenue')

    @classmethod
    def _text(cls, series: pd.Series) -> pd.Series:
        """Raw text with the sanitiser's stringified nulls turned back into real ones."""
        # Keep values except the null-like text, which becomes NaN.
        return series.where(~series.astype(str).str.strip().isin(cls._NULLISH))

    # Availability report: rooms sold, comp, house use, out of order and stock per night.
    def process_availability(self,
                             group_id: str,
                             site_id: str,
                             anf_rmsold: pd.DataFrame,
                             anf_roos: pd.DataFrame,
                             total_stock: int,
                             a_sleepers: pd.DataFrame,
                             year: int) -> pd.DataFrame:

        # --- a_rmsold: actual room sold, each pick's last word on the night ---
        # Own copy: process_actual_forecast reads the same frame in parallel.
        rms = anf_rmsold[['site_id', 'as_of', 'stay_date', 'market_segment', 'room_sold',
                          'entity_id']].copy()
        rms['as_of']     = self._format_date(rms['as_of'])
        rms['stay_date'] = self._format_date(rms['stay_date'])

        # Key on the stay_date's year, not anf_rmsold's as_of year, or next-year forecast
        # stay_dates carry year=as_of year and never merge onto the calendar below.
        rms['year'] = rms['stay_date'].dt.year.astype('Int64')

        # The first snapshot at or after the night, not the one dated on it: a night added
        # at check-out appears in no earlier snapshot.
        # as_of >= stay_date is load-bearing - an earlier forecast row for a booking that
        # was later cancelled must not be promoted into actuals.
        stayed = rms[rms['entity_id'].notna() & (rms['as_of'] >= rms['stay_date'])]
        # known = the earliest such snapshot for each pick and night.
        known = stayed.groupby(['site_id', 'entity_id', 'stay_date'])['as_of'].transform('min')
        # Sum rooms from those snapshots per site, year, night and segment.
        a_rmsold = (
            stayed[stayed['as_of'] == known]
            .groupby(['site_id', 'year', 'stay_date', 'market_segment'], as_index=False)
            .agg(room_sold=('room_sold', 'sum'))
        )

        # --- f_rmsold: forecast room sold (stay_date > as_of), using latest as_of snapshot per stay_date ---
        f = rms[rms['as_of'] == config.as_of_date]
        # Nights after that date, summed per site, year, night and segment.
        f_rmsold = (
            f[f['stay_date'] > f['as_of']]
            .groupby(['site_id', 'year', 'stay_date', 'market_segment'], as_index=False)
            .agg(room_sold=('room_sold', 'sum'))
        )

        # --- lasted_rmsold: combine actual and forecast, filter to this site ---
        lasted_rmsold = pd.concat([a_rmsold, f_rmsold], ignore_index=True) # should contain ['site_id', 'year', 'stay_date', 'room_sold']
        # Make sure stay_date is a date column.
        lasted_rmsold['stay_date'] = self._format_date(lasted_rmsold['stay_date'])

        # --- create group data ---
        join_keys = ["site_id", "year", "stay_date"]

        # Comp rooms: sum per night of the complimentary segments.
        comp = (
            lasted_rmsold[lasted_rmsold["market_segment"].isin(self._COMP_SEGMENTS)]
            .groupby(join_keys, as_index=False)["room_sold"]
            .sum()
            .rename(columns={"room_sold": "comp"})
        )

        # House use rooms: sum per night of the house-use segments.
        house_use = (
            lasted_rmsold[lasted_rmsold["market_segment"].isin(self._HOUSE_USE_SEGMENTS)]
            .groupby(join_keys, as_index=False)["room_sold"]
            .sum()
            .rename(columns={"room_sold": "house_use"})
        )

        # Room sold: every other segment.
        room_sold = (
            lasted_rmsold[~lasted_rmsold["market_segment"].isin(self._COMP_SEGMENTS | self._HOUSE_USE_SEGMENTS)]
            .groupby(join_keys, as_index=False)["room_sold"]
            .sum()
        )

        # --- build anf_avai: one row per stay_date across the target years ---
        # The current-year pass also publishes next year so forward bookings are visible;
        # a backfill year is closed history, so it stays on its own.
        target_years = [year, year + 1] if year == config.this_year.year else [year]
        # One row per day from 1 Jan of the first year to 31 Dec of the last.
        year_start = pd.Timestamp(year=target_years[0], month=1, day=1)
        year_end   = pd.Timestamp(year=target_years[-1], month=12, day=31)
        anf_avai   = pd.DataFrame({'stay_date': pd.date_range(start=year_start, end=year_end, freq='D')})
        # Add the site and year to each day.
        anf_avai['site_id'] = site_id
        anf_avai['year'] = anf_avai['stay_date'].dt.year

        # --- merge room sold and maintenance info ---
        anf_avai = anf_avai.merge(room_sold, on=['site_id', 'year', 'stay_date'], how='left')
        anf_avai = anf_avai.merge(comp, on=['site_id', 'year', 'stay_date'], how='left')
        anf_avai = anf_avai.merge(house_use, on=['site_id', 'year', 'stay_date'], how='left')
        anf_avai = anf_avai.merge(anf_roos, on=['site_id', 'year', 'stay_date'], how='left')
        anf_avai = anf_avai.merge(a_sleepers, on=['site_id', 'year', 'stay_date'], how='left')
        # Days with no data get 0.
        anf_avai = anf_avai.fillna(0)

        # Add 'dfs' and 'roos' as 0 when the out-of-order data did not have them.
        for col in ('dfs', 'roos'):
            if col not in anf_avai.columns:
                anf_avai[col] = 0

        # --- add total_stock; vacant and occ are derived downstream (see README) ---
        anf_avai['total_stock'] = total_stock

        # --- final table ---
        selected_cols = ['site_id','year','stay_date','room_sold','comp','house_use','dfs','roos','total_stock','sleepers']
        anf_avai = anf_avai[selected_cols]

        # Counts as whole numbers.
        int_cols = ['year', 'room_sold', 'comp', 'house_use', 'dfs', 'roos', 'total_stock', 'sleepers']
        anf_avai[int_cols] = anf_avai[int_cols].astype(int)

        # Log the row count. saved stays True only if every year saves.
        logger.info(f"availability {year}: {len(anf_avai)} rows for {target_years}")
        saved = True
        # Save one CSV per target year.
        if not anf_avai.empty:
            for yr in target_years:
                saved &= self._save_grouped_csv(anf_avai, "availability", group_id, site_id, yr)
                # self._save_grouped_json(anf_avai, "availability", group_id, site_id, yr)
            # return self.upload_to_supabase(anf_avai, "availability")

        # True if all saves worked.
        return saved

    # Build the EOD (end of day) report: money per night, section and code.
    def process_eod(self,
                    group_id: str,
                    site_id: str,
                    eod: pd.DataFrame,
                    year: int) -> pd.DataFrame:
        # Sum net, tax and gross per site, year, night, section and code.
        a_eod = (eod
                 .groupby(['site_id', 'year', 'stay_date', 'section', 'code'], as_index=False)
                 .agg(net=('net', 'sum'),
                      tax=('tax', 'sum'),
                      gross=('gross', 'sum'))
        )

        # Log the count. Save the CSV when there are rows.
        logger.info(f"eod {year}: {len(a_eod)} rows")
        saved = True
        if not a_eod.empty:
            saved = self._save_grouped_csv(a_eod, "eod", group_id, site_id, year)
            # self._save_grouped_json(a_eod, "eod", group_id, site_id, year)
            # return self.upload_to_supabase(a_eod, "eod")

        # True if the save worked or there was nothing to save.
        return saved

    # Actual + forecast report: rooms and revenue per snapshot, night, segment and rate.
    def process_actual_forecast(self,
                                group_id: str,
                                site_id: str,
                                anf_rmsold: pd.DataFrame,
                                a_rev: pd.DataFrame,
                                f_rev: pd.DataFrame,
                                year: int) -> pd.DataFrame:

        # Grouping keys shared by all three inputs.
        keys = ['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan']

        # as_of gets the same coercion as stay_date: it is a merge key and drives the horizon
        # window, and a year with no data leaves it object dtype, where .dt raises.
        for frame in (a_rev, f_rev, anf_rmsold):
            frame['stay_date'] = self._format_date(frame['stay_date'])
            frame['as_of'] = self._format_date(frame['as_of'])

        # Sum actual revenue per key.
        a_rev_agg = (a_rev[keys + ['revenue_net']]
                     .groupby(keys, as_index=False)
                     .agg(revenue_net=('revenue_net', 'sum')))

        # Sum forecast revenue per key.
        f_rev_agg = (f_rev[keys + ['revenue_net']]
                     .groupby(keys, as_index=False)
                     .agg(revenue_net=('revenue_net', 'sum')))

        # Empty parts dropped first: concat infers dtypes from them, and pandas is
        # deprecating the exclusion that currently saves us.
        parts = [f for f in (a_rev_agg, f_rev_agg) if not f.empty]
        anf_rev = pd.concat(parts, ignore_index=True) if parts else a_rev_agg

        # Sum rooms sold per key.
        rmsold_agg = (anf_rmsold[keys + ['room_sold']]
                      .groupby(keys, as_index=False)
                      .agg(room_sold=('room_sold', 'sum')))

        # outer join = keep keys found in either table.
        anf_merge = rmsold_agg.merge(anf_rev, how='outer', on=keys)
        # Value columns only: a blanket fillna(0) writes the int 0 over a NaT and flips
        # as_of to object dtype, which .dt then refuses.
        values = ['room_sold', 'revenue_net']
        anf_merge[values] = anf_merge[values].apply(pd.to_numeric, errors='coerce').fillna(0)

        # Cap the forecast at a rolling 13-month window from the start of as_of's month;
        # without it, group/tour blocks booked years out leak far beyond the display range.
        as_of_month_start = anf_merge['as_of'].dt.to_period('M').dt.to_timestamp()
        horizon_end = as_of_month_start + self._HORIZON
        # Keep nights from the month start up to (not including) the horizon end.
        anf = anf_merge[
            (anf_merge['stay_date'] >= as_of_month_start) &
            (anf_merge['stay_date'] < horizon_end)
        ]

        # Sum again per key, so each key has one row.
        anf = (anf
               .groupby(['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan'], as_index=False)
               .agg(room_sold=('room_sold', 'sum'),
                    revenue_net=('revenue_net', 'sum'))
        )

        # Log the count. Save the CSV when there are rows.
        logger.info(f"actual_forecast {year}: {len(anf)} rows")
        saved = True
        if not anf.empty:
            saved = self._save_grouped_csv(anf, "actual forecast", group_id, site_id, year)
            # self._save_grouped_json(anf, "actual forecast", group_id, site_id, year)
            # return self.upload_to_supabase(anf, "actualforecast")

        # True if the save worked or there was nothing to save.
        return saved

    # Public entry point. Run _transform and record the step's status for the run.
    def transform(self):
        with etl_status.status_scope(step="transform"):
            return self._transform()

    def process_reservation(self, group_id: str, site_id: str, f_block: pd.DataFrame) -> bool:
        """Build and save the reservation report, one file per year created (arrival when
        unknown). Never raises: a failure is logged, not allowed to cost the other outputs."""
        try:
            # Build the report. No rows: nothing to save, still a success.
            res = self.reservation(group_id, site_id, f_block)
            if res.empty:
                return True
            # File year = year of the created date; fall back to the arrival date.
            when = pd.to_datetime(res['created_date']).fillna(pd.to_datetime(res['arrival']))
            res['year'] = when.dt.year.astype('Int64')
            # Folder for this site. Save one CSV per year, without the year column.
            dest = f"{config.paths['trans_dir']}/{group_id}/{site_id}"
            for yr, group in res.groupby('year'):
                filename = f"{site_id} reservation {int(yr)}.csv"
                buf = StringIO()
                group.drop(columns=['year']).to_csv(buf, index=False, encoding="utf-8")
                self.sp.upload_bytes(buf.getvalue().encode("utf-8"), dest, filename)
                logger.info(f"  Saved {filename} ({len(group)} rows)")
            # All files saved.
            return True
        # Any failure: log it with the stack trace and return False.
        except Exception as e:
            logger.error(f"Failed to build or save the reservation report - {e}", exc_info=True)
            return False

# Properties do not spell it alike: KEAVIL sends BEDROOM, others BEDROOMS.
BEDROOM_GROUP_CODES = frozenset({"BEDROOM", "BEDROOMS", "SUITES"})


# Empty block table with fixed column types, so joins and concats still work.
def empty_f_block() -> pd.DataFrame:
    """Typed empty group-block result, for a property that has no blocks at all."""
    return pd.DataFrame({
        "site_id": pd.Series(dtype="object"),
        "year": pd.Series(dtype="Int64"),
        "as_of": pd.Series(dtype="datetime64[ns]"),
        "stay_date": pd.Series(dtype="datetime64[ns]"),
        "market_segment": pd.Series(dtype="object"),
        "rate_plan": pd.Series(dtype="object"),
        "media_source": pd.Series(dtype="object"),
        "allotment_ref": pd.Series(dtype="object"),
        "room_sold": pd.Series(dtype="Int64"),
        "revenue_net": pd.Series(dtype="float64"),
        "fnb_net": pd.Series(dtype="float64"),
        "mod_net": pd.Series(dtype="float64"),
    })


# Empty out-of-order table with fixed column types.
def empty_anf_roos() -> pd.DataFrame:
    """Typed empty maintenance result. Dtypes matter: this frame is a merge key."""
    return pd.DataFrame({
        "site_id": pd.Series(dtype="object"),
        "year": pd.Series(dtype="Int64"),
        "stay_date": pd.Series(dtype="datetime64[ns]"),
    })


# PMS API transform. It turns cleaned PMS data into report tables.
class PMSTransform(Transform):
    # Set up file storage and get the cleaned data for each site.
    def __init__(self, group_ids = None, current_year_only: bool = True, years: list = None,
                 cleaned_df: dict = None):
        # Let the base Transform class store the group ids and the years to process.
        super().__init__(group_ids, current_year_only, years)
        # sp writes the report files; sp_read reads files. Both are the local disk.
        self.sp = LocalStore()
        self.sp_read = self.sp

        # No cleaned data was passed in, so clean the raw data here.
        if cleaned_df is None:
            # Standalone use (a notebook, a manual run) still cleans for itself.
            cleaner = Clean(self.group_ids)
            cleaned_df = cleaner.all()
            # Remember the sites the cleaner skipped, and drop them from the list to process.
            skipped = set(cleaner.skipped_sites)
            self.group_ids = [g for g in self.group_ids if (g[0], g[1]) not in skipped]
        # Keep the cleaned tables. Keys look like '<group>_<site>_<table>'.
        self.cleaned_df = cleaned_df

    # The PMS stamps this into the description of any charge moved between folios.
    _TRANSFER_MARK = "Txfr from room"
    # Text values that mean a charge has no rate plan (PackageCode is empty).
    _NO_RATE_PLAN = frozenset({"None", "nan", "NaT", "<NA>", ""})

    # ItemType 0 = General: a charge typed by hand, not a sold item.
    _ITEM_GENERAL = 0
    _STATUS_OPEN = 0   # posted, not yet settled or moved to the ledger

    # Remove money moves that only shift room charges onto a booking with no bedroom.
    def _drop_roomless_transfers(self, sales: pd.DataFrame, group_id: str, site_id: str) -> pd.DataFrame:
        """Drop rate-planless room charges transferred onto a booking that sells no bedroom - the
        money left the bedroom ledger, and SourceBookingType still names the origin, not the host."""
        # Read this site's room picks. With no picks or no sales, there is nothing to check.
        picks = self.cleaned_df.get(f"{group_id}_{site_id}_roompicks")
        if picks is None or picks.empty or sales.empty:
            return sales

        # Booking reference and booking type of each room pick, as text.
        ref  = picks['data.Reference'].astype(str)
        kind = picks['data.RoomPick.BookingType'].astype(str)
        # Only bookings with no bedroom at all: one that also sells bedrooms earns real room
        # revenue, which the PMS report counts and this must not touch.
        roomless = set(pd.unique(ref[kind != "Bedroom"])) - set(pd.unique(ref[kind == "Bedroom"]))
        # No roomless booking means no charge can match, so return the sales unchanged.
        if not roomless:
            return sales

        # True where the charge description holds the transfer mark (any letter case).
        transferred = (sales['data.Details.Description'].astype(str)
                       .str.contains(self._TRANSFER_MARK, case=False, na=False))
        # True where the charge sits on a roomless booking.
        onto_roomless = sales['data.Details.BookRef'].astype(str).isin(roomless)
        # A room billed to a group's own account is also a transfer, but it is a real sale and
        # carries a rate plan. Only a bare money movement has none.
        no_rate_plan = sales['data.Details.PackageCode'].astype(str).isin(self._NO_RATE_PLAN)
        # A hand-typed General charge never counts; a sold item (type 200) counts once settled or
        # moved on, or at once on a group master - not while open on an NRA (status 0).
        general = (sales['data.Details.ItemType'].eq(self._ITEM_GENERAL)
                   if 'data.Details.ItemType' in sales else True)
        # Group master accounts that hold no bedroom.
        masters = set(pd.unique(ref[kind == "Master"])) & roomless
        # True where the charge is still open (Status 0) and is not on a group master.
        still_open = (sales['data.Details.Status'].eq(self._STATUS_OPEN)
                      & ~sales['data.Details.BookRef'].astype(str).isin(masters))
        # Drop a charge only when it is a transfer, onto a roomless booking, with no rate plan,
        # and is a General item or still open.
        dropped = transferred & onto_roomless & no_rate_plan & (general | still_open)
        # Log how many charges were dropped and their net total.
        if dropped.any():
            logger.info(f"  dropped {int(dropped.sum())} charge(s) transferred onto a roomless account, "
                        f"{sales.loc[dropped, 'data.Details.NettTotal'].sum():.2f} net")
        # Return only the rows that were not dropped. '~' means NOT.
        return sales[~dropped]

    # ItemType 130 = FunctionRoomHire (meeting-room hire).
    _ITEM_ROOM_HIRE = 130

    # Remove meeting-room hire charges. They are not bedroom revenue.
    @classmethod
    def _drop_room_hire(cls, sales: pd.DataFrame, fintrans: pd.DataFrame) -> pd.DataFrame:
        """Drop meeting-room hire moved onto an NRA or Master, and adjustments against it: the
        charge has ItemType 130, an adjustment shares its SourceTransId."""
        # Without both columns we cannot find room hire, so keep every row.
        if 'data.Details.ItemType' not in sales or 'data.Details.SourceTransId' not in sales:
            return sales
        # Small helper: read SourceTransId as a number. Bad values become NaN (missing).
        src = lambda d: pd.to_numeric(d['data.Details.SourceTransId'], errors='coerce')
        # SourceTransIds of every room-hire charge, taken from all transactions.
        hire = src(fintrans)[fintrans['data.Details.ItemType'].eq(cls._ITEM_ROOM_HIRE)]
        # Drop room-hire charges, and any charge whose source is a room-hire charge.
        dropped = sales['data.Details.ItemType'].eq(cls._ITEM_ROOM_HIRE) | src(sales).isin(set(hire[hire > 0]))
        # Log the count and net total of the dropped charges.
        if dropped.any():
            logger.info(f"  dropped {int(dropped.sum())} room-hire charge(s), "
                        f"{sales.loc[dropped, 'data.Details.NettTotal'].sum():.2f} net")
        # Keep only the rows that were not dropped.
        return sales[~dropped]

    # Helper that marks the charges which come from a real room charge.
    @staticmethod
    def _has_source(sales: pd.DataFrame) -> pd.Series:
        """True where the charge stands for an original room charge. A negative SourceTransId
        marks a hand-typed charge, not a real source."""
        # No SourceTransId column: no row has a source.
        if 'data.Details.SourceTransId' not in sales:
            return pd.Series(False, index=sales.index)
        # Read SourceTransId as a number; missing becomes 0. Only values above 0 count.
        return pd.to_numeric(sales['data.Details.SourceTransId'], errors='coerce').fillna(0).gt(0)

    # Remove charges with no source on a booking that has no bedroom and no master.
    def _drop_unsourced_on_roomless(self, sales: pd.DataFrame, group_id: str, site_id: str) -> pd.DataFrame:
        """Drop the plus side of a transfer onto an NRA or function account: it has no source
        charge, and the PMS room report counts only the minus left on the guest's room."""
        # Read room picks. Return the sales unchanged when an input is missing or empty.
        picks = self.cleaned_df.get(f"{group_id}_{site_id}_roompicks")
        if picks is None or picks.empty or sales.empty or 'data.Details.SourceTransId' not in sales:
            return sales
        # A column the reader filled with "None" is unknown, not zero - judging by it would drop all
        if pd.to_numeric(sales['data.Details.SourceTransId'], errors='coerce').isna().all():
            # Warn and keep every row: we cannot judge without the source ids.
            logger.warning("  SourceTransId missing - unsourced charges on roomless accounts left in a_rev")
            return sales
        # Booking reference and booking type of each room pick.
        ref  = picks['data.Reference'].astype(str)
        kind = picks['data.RoomPick.BookingType'].astype(str)
        # References with no Bedroom and no Master pick, for example NRA or Function accounts.
        roomless = set(pd.unique(ref)) - set(pd.unique(ref[kind.isin(["Bedroom", "Master"])]))
        # Drop a charge on such a booking when it has no real source charge.
        dropped = sales['data.Details.BookRef'].astype(str).isin(roomless) & ~self._has_source(sales)
        # Log the count and net total of the dropped charges.
        if dropped.any():
            logger.info(f"  dropped {int(dropped.sum())} unsourced charge(s) on a roomless account, "
                        f"{sales.loc[dropped, 'data.Details.NettTotal'].sum():.2f} net")
        # Keep only the rows that were not dropped.
        return sales[~dropped]

    # Remove hand-typed charges with no rate plan that sit on a group's master room pick.
    def _drop_unsourced_on_master_pick(self, sales: pd.DataFrame, group_id: str, site_id: str) -> pd.DataFrame:
        """Drop a hand-typed, rate-planless charge sitting on a group's master room pick. One
        reference holds bedrooms and the master, so only RoomPickId tells which it is on."""
        # Read room picks. Return the sales unchanged when data or a needed column is missing.
        picks = self.cleaned_df.get(f"{group_id}_{site_id}_roompicks")
        if (picks is None or picks.empty or sales.empty or 'data.EntityId' not in picks
                or 'data.Details.RoomPickId' not in sales):
            return sales
        # Map each pick id (EntityId, as text) to its booking type.
        kind = dict(zip(picks['data.EntityId'].astype(str), picks['data.RoomPick.BookingType'].astype(str)))
        # The pick id on each charge, as a whole number that allows missing values (Int64).
        pick = pd.to_numeric(sales['data.Details.RoomPickId'], errors='coerce').astype('Int64')
        # Join BookRef and RoomPickId as 'ref/pick' (the EntityId form) and look up its type.
        host = (sales['data.Details.BookRef'].astype(str) + '/' + pick.astype(str)).map(kind)
        # True where the charge has no rate plan.
        bare = sales['data.Details.PackageCode'].astype(str).isin(self._NO_RATE_PLAN)
        # Drop charges on a master pick that have no rate plan and no real source.
        dropped = host.eq("Master") & bare & ~self._has_source(sales)
        # Log the count and net total of the dropped charges.
        if dropped.any():
            logger.info(f"  dropped {int(dropped.sum())} hand-typed charge(s) on a group master, "
                        f"{sales.loc[dropped, 'data.Details.NettTotal'].sum():.2f} net")
        # Keep only the rows that were not dropped.
        return sales[~dropped]


    # EntryType 300 = deposit advance, 310 = deposit refund.
    _DEPOSIT, _DEPOSIT_REFUND = 300, 310

    # EntryType 700 = LedgerDebit. These booking types bill to a folio (a guest bill).
    _LEDGER_DEBIT = 700
    _FOLIO_BOOKING_TYPES = ("Bedroom", "Master", "NRA", "Function")

    # Find ledger debits that only repeat a folio charge, so they are not counted twice.
    def _folio_ledger_debits(self, df: pd.DataFrame) -> pd.Series:
        """Ledger debits that name a folio booking type: the folio charge moved to the ledger, already
        counted on the folio. Only in history before Mar 2025; the PMS reports leave them out."""
        # Old files can lack SourceBookingType. Then no row is marked.
        if 'data.Details.SourceBookingType' not in df:
            return pd.Series(False, index=df.index)
        # A ledger debit (700) whose source booking type is a folio type.
        moved = (df['data.Details.EntryType'].eq(self._LEDGER_DEBIT)
                 & df['data.Details.SourceBookingType'].astype(str).isin(self._FOLIO_BOOKING_TYPES))
        # Log how many events are marked.
        if moved.any():
            logger.info(f"  dropped {int(moved.sum())} folio ledger debit event(s)")
        # Return a True/False mask: a Series of booleans, one per row.
        return moved

    # Find deposit refunds that have no deposit before them on the same booking.
    def _orphan_refunds(self, df: pd.DataFrame) -> pd.Series:
        """Deposit refunds with no earlier deposit on their booking - the PMS EOD report omits
        them (a refund and re-deposit posted together, net nil)."""
        # Transaction id and booking reference of every row.
        trans_id = df['data.Details.TransId']
        book_ref = df['data.Details.BookRef'].astype(str)
        # Rows that are deposits (EntryType 300).
        deposits = df['data.Details.EntryType'].eq(self._DEPOSIT)
        # The first (lowest) deposit TransId on each booking.
        first_deposit = trans_id[deposits].groupby(book_ref[deposits]).min()
        # For each row, the first deposit id of its booking. NaN when the booking has none.
        prior = book_ref.map(first_deposit)
        # A refund (310) is an orphan when no deposit id is lower than its own TransId.
        orphan = df['data.Details.EntryType'].eq(self._DEPOSIT_REFUND) & ~(prior < trans_id)
        # Log the orphan refunds once per TransId, with their gross total.
        if orphan.any():
            dropped = df.loc[orphan].drop_duplicates('data.Details.TransId')
            logger.info(f"  dropped {len(dropped)} orphan deposit refund(s), "
                        f"{dropped['data.Details.GrossTotal'].sum():.2f} gross")
        # Return the True/False mask of orphan refunds.
        return orphan

    # Build two tables from money transactions: EOD totals and actual room revenue.
    def fintrans(self, group_id: str, site_id: str, year: int) -> pd.DataFrame:
        """Transform 'fintransactions' data to get EOD revenue and accoomodation revenue"""
        # Log the start, then read this site's cleaned transactions.
        logger.info(f"fintrans {year}: start")
        df = self.cleaned_df[f"{group_id}_{site_id}_fintrans"]

        ## --- For EOD ---
        # --- setting filters ---
        entry_type = df['data.Details.EntryType']
        status     = df['data.Details.Status']

        # Sales: EntryType 100, 220, 800; 700 unless Status 1000; 50 only when Status 50 (paid off).
        # Ledger debits that repeat a folio charge are left out.
        SALES_FILTER = (
                entry_type.isin([100, 220, 800]) |
                ((entry_type == 700) & (status != 1000)) |
                ((entry_type == 50)  & (status == 50))
            ) & ~self._folio_ledger_debits(df)

        # Payments: EntryType 200, 300, 310, 800; 50 only when Status 0 (open).
        # Deposit refunds with no earlier deposit are left out.
        PAYMENTS_FILTER = (
                entry_type.isin([200, 300, 310, 800]) |
                ((entry_type == 50)  & (status == 0))
            ) & ~self._orphan_refunds(df)

        # Inner helper: filter rows, keep one row per transaction, add dates, tag the section.
        def section(df, row_filter, code_col, section):
            """Helper function to clean numbers."""
            # Keep only the rows the filter marks. copy() makes a new table we can change safely.
            df = df[row_filter].copy()

            # Parse eventTime into datetimes.
            df['eventTime'] = self._format_date(df['eventTime'])

            df = self._one_row_per_trans(df) # newest event per TransId; see the helper

            # --- get date and year ---
            formatted_date = self._format_date(df['data.Details.AttributableDate'])
            df['stay_date'] = formatted_date.dt.date
            df['year'] = formatted_date.dt.year.astype('Int64')

            # Drop rows with no code, and rows with a gross total of 0.
            df = df[
                (df[code_col].astype(str) != 'None') &
                (df['data.Details.GrossTotal'] != 0)
            ] # filter out NA

            df['section'] = section # define section (sales, payment)
            df = df.rename(columns={code_col: 'code'}) # change the code column to get column 'code'
            # Return the cleaned section.
            return df

        # --- get each section data ---
        sales    = section(df, SALES_FILTER,    'data.Details.AnalCode',    'Sales')
        payments = section(df, PAYMENTS_FILTER, 'data.Details.PaymentCode', 'PMS Payments')
        # Stack sales and payments into one table. ignore_index=True renumbers the rows.
        combined = pd.concat([sales, payments], ignore_index=True)

        # --- get final table for EOD ---
        eod = (combined
               .groupby(['data.Details.SiteId', 'year', 'stay_date', 'data.Details.TransId', 'section', 'code'], as_index=False)
               .agg(net=('data.Details.NettTotal','sum'),
                     tax=('data.Details.TaxTotal','sum'),
                     gross=('data.Details.GrossTotal','sum'))
                     .rename(columns={'data.Details.SiteId':'site_id',
                                      'data.Details.TransId':'trans_id'})
        )

        ## --- For Actual Revenue ---
        # Each charge as it stood at its night's audit close.
        closed = self._before_audit_close(df, group_id, site_id)
        # Build the sales section again, from the closed events only.
        sales = section(df[closed], SALES_FILTER[closed], 'data.Details.AnalCode', 'Sales')
        sales = sales[sales['data.Details.RevenueType.Description'] == "Accommodation"].copy() # Accommodation Revenue
        sales = sales[sales['data.Details.BookRef'].astype(str) != "None"]   # Booking Transactions relavant
        sales = sales[sales['data.Details.NettTotal'] != 0]   # None zero
        # A bedroom sells a room night, a Function folio never does. A Master or NRA counts its
        # rate-planned or sourced charges (a room refund keyed onto an NRA), not a bare adjustment.
        src = sales['data.Details.SourceBookingType'].astype(str)
        # True where the charge has no rate plan.
        bare = sales['data.Details.PackageCode'].astype(str).isin(self._NO_RATE_PLAN)
        # Keep Bedroom charges, and Master or NRA charges with a rate plan or a real source.
        sales = sales[src.eq("Bedroom") | (src.isin(["Master", "NRA"]) & (~bare | self._has_source(sales)))]
        # Remove room hire, roomless transfers and unsourced charges. Each step logs its drops.
        sales = self._drop_room_hire(sales, df)
        sales = self._drop_roomless_transfers(sales, group_id, site_id)
        sales = self._drop_unsourced_on_roomless(sales, group_id, site_id)
        sales = self._drop_unsourced_on_master_pick(sales, group_id, site_id)
        # True where the charge has no market source code.
        no_market_source = sales['data.Details.MarketSourceCode'].isna() | (sales['data.Details.MarketSourceCode'].astype(str) == "None")
        sales.loc[no_market_source, 'data.Details.MarketSourceCode'] = "DIRECT"   # Cancellation/no-show fees carry no Market Source Code; treat as direct

        # --- defined as_of date ---
        # as_of = stay_date to (as_of_date, EOM(stay_date)).min, trimmed to the pass year
        as_of_min = self._format_date(sales['data.Details.AttributableDate'])
        # End of the stay-date month (EOM).
        eom            = as_of_min.dt.to_period('M').dt.to_timestamp('M')
        # Stop at the run's as_of date when the month end is later.
        as_of_max = eom.clip(upper=config.as_of_date)
        # One list of as_of dates per row, trimmed to this year.
        sales['as_of'] = self._as_of_spans(as_of_min, as_of_max, year)
        # explode makes one row per list item (per as_of date). Rows with no date are dropped.
        sales = sales.explode('as_of').dropna(subset=['as_of']).reset_index(drop=True)

        # --- change cols name ---
        new_sales_df = sales.rename(columns={
            'data.Details.TransId':          'trans_id',
            'data.Details.BookRef':          'book_ref',
            'data.Details.SiteId':           'site_id',
            'data.Details.PackageCode':      'rate_plan',
            'data.Details.MarketSourceCode': 'market_segment',
            'data.Details.NettTotal':        'revenue_net'
        }).copy()

        # --- change type ---
        new_sales_df['stay_date'] = self._format_date(new_sales_df['stay_date']).dt.date
        # The year comes from as_of, not from the stay date.
        new_sales_df['year'] = self._format_date(new_sales_df['as_of']).dt.year.astype('Int64')

        # Sum net room revenue per site, as_of, stay date, segment, rate plan, booking, trans.
        a_rev = (
            new_sales_df
            .groupby(['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan','book_ref', 'trans_id'], as_index=False)
            .agg({'revenue_net': 'sum'})
        )

        # Log the row counts and return both tables.
        logger.info(f"fintrans {year}: eod={len(eod)} rows, a_rev={len(a_rev)} rows")
        return eod, a_rev

    # The only columns kept before the stay-date explode, to save memory.
    _AFTER_STAY_EXPLODE = ('data.SiteId', 'data.EntityId', 'data.Reference',
                           'data.RoomPick.RoomBlockRef', 'data.RoomPick.MediaSource',
                           'data.RoomPick.StatusCode', 'pick_arrival', 'as_of', 'year',
                           'market_segment', 'rate_plan', 'revenuetype', 'revenue_net', 'sleepers')

    # Build room-sold, actual sleepers and forecast revenue tables from room picks.
    def roompicks(self, group_id: str, site_id: str, f_block: pd.DataFrame, year: int) -> pd.DataFrame:
        """transform roompicks data to get A&F Room Sold and Forecast Revenue"""
        # Log the start, then read this site's room picks and status codes.
        logger.info(f"roompicks {year}: start")
        df = self.cleaned_df[f"{group_id}_{site_id}_roompicks"]
        statuscodes = self.cleaned_df[f"{group_id}_{site_id}_statuscodes"]
        # Log the row count and memory use.
        _trace(f"roompicks {year}: input", df)

        # --- transform process ---
        # Reservation-only columns would ride every explode below - 13M rows at the largest site.
        df = (df[df['data.RoomPick.BookingType'] == 'Bedroom']
              .drop(columns=list(self._RESERVATION_ONLY), errors='ignore').copy())

        df['time']        = self._format_date(df['time']) # format 'time'

        # Before the two groupbys: they pick the last update per day and the next update
        # per booking, and an echo pick left in would end the real one's as_of span.
        df = self._drop_cancel_echo(df)

        df['system_date'] = self._business_date(df['time'], group_id, site_id)   # the PMS day it landed in

        df = df.sort_values('time').groupby(['data.EntityId', 'system_date']).last().reset_index() # keep lasted update per 'EntityId', 'system_date'

        # --- get next update info ---
        next_system_date = df.groupby('data.EntityId')['system_date'].shift(-1)
        # The last day this update is true: the day before the next update.
        df['before_next_update'] = self._format_date(next_system_date) - pd.Timedelta(days=1)

        # --- get only statuscode affects availability ---
        # Here, not after the explodes - StatusCode is per booking, so those rows were always
        # doomed. No higher either: the groupbys above depend on which rows are present.
        df = df[df['data.RoomPick.StatusCode'].isin(statuscodes['data.Details.Code'])].reset_index(drop=True)
        # Log the row count and memory use.
        _trace(f"roompicks {year}: after statuscode filter", df)

        # --- flatten nested list 'RateLines' ---
        df['data.RoomPick.RateLines'] = self._parse_record_column(
            df['data.RoomPick.RateLines'], site_id, 'RateLines')
        # One row per rate line. explode turns each list item into its own row.
        df = df.explode('data.RoomPick.RateLines').reset_index(drop=True)
        # Drop picks with no rate lines.
        df = df[df['data.RoomPick.RateLines'].notna()].reset_index(drop=True)
        _trace(f"roompicks {year}: after ratelines explode", df)

        # Copy each rate line's fields into columns: arrival and departure dates first.
        rl = df['data.RoomPick.RateLines'].tolist()
        df['arrival']       = [x['From']                   for x in rl]
        df['departure']     = [x['To']                     for x in rl]
        # Rate plan, and market segment ('NA' when missing).
        df['rate_plan']      = [x['RatePlanCode']            for x in rl]
        df['market_segment'] = [x.get('MarketSegment', "NA") for x in rl]
        # sleepers = total guests of every kind on the rate line.
        df['sleepers']      = [sum(x['Guests'].values())    for x in rl]
        # Revenue is a list of revenue items; an empty list when missing.
        df['revenue'] = [x.get('Revenue', []) for x in rl]
        # Drop the raw rate-line column.
        df.drop(columns=['data.RoomPick.RateLines'], inplace=True)

        # --- flatten nested list 'revenue' ---
        df = df.explode('revenue').reset_index(drop=True)
        # df = df[df['revenue'].notna()].reset_index(drop=True)
        _trace(f"roompicks {year}: after revenue explode", df)

        # Revenue type and net amount (before tax) of each revenue item; 'NA' and 0 when empty.
        rev = df['revenue'].tolist()
        df['revenuetype'] = [x.get('RevenueTypeLongDescription', "NA") if isinstance(x, dict) else "NA" for x in rev]
        df['revenue_net'] = [x.get('AmountBeforeTax', 0) if isinstance(x, dict) else 0 for x in rev]
        # Drop the raw revenue column.
        df.drop(columns=['revenue'], inplace=True)

        # --- format date to datetime ---
        df['arrival']   = self._format_date(df['arrival'])
        df['departure'] = self._format_date(df['departure'])
        # The booking arrives once: a later rate line's start is not a second arrival
        df['pick_arrival'] = df.groupby(['data.EntityId', 'system_date'])['arrival'].transform('min')

        # --- get 'net' revenue before explode 'stay_date'
        df['nights'] = (df['departure'] - df['arrival']).dt.days
        # Spread the revenue evenly over the nights. A 0-night stay gets 0.
        df['revenue_net']   = np.where(df['nights'] != 0, df['revenue_net'] / df['nights'], 0)

        # --- define 'as_of' date ---
        # as_of logic: create date -> update date -> next/lasted update date -> end of month of departure date (if there is no next update)
        as_of_min = self._format_date(df['system_date'])
        # End of the departure month (EOM).
        eom = df['departure'].dt.to_period('M').dt.to_timestamp('M')
        as_of_max = df[['before_next_update']].assign(eom=eom).min(axis=1)   # as_of_max = min(eom[departure], before_next_update) per row
        # No next update: use EOM. Never go past the run's as_of date.
        as_of_max = as_of_max.fillna(eom).clip(upper=pd.Timestamp(config.as_of_date))
        # The helper column is no longer needed.
        df.drop(columns=['before_next_update'], inplace=True)

        # Trim the as_of span to this year, then make one row per as_of day (both ends kept).
        as_of_start, as_of_end = self._as_of_bounds(as_of_min, as_of_max, year)
        df = self._expand_daily(df, 'as_of', as_of_start, as_of_end, inclusive='both')
        _trace(f"roompicks {year}: after as_of explode", df)

        # --- define 'year' for categorize ---
        df['year'] = self._format_date(df['as_of']).dt.year.astype('Int64')

        # --- get separate row of 'stay_date' ---
        df = df[df['arrival'] != df['departure']].reset_index(drop=True) # drop dayuse room

        # Clipped to the reporting horizon before exploding, not filtered after. The window
        # process_actual_forecast keeps is [start of as_of's month, +13 months), and the stay
        # range is [arrival, departure), so their intersection is exactly what survived before.
        month_start = df['as_of'].dt.to_period('M').dt.to_timestamp()
        # Start the stay at the as_of month start when the arrival is earlier.
        stay_from = df['arrival'].where(df['arrival'] >= month_start, month_start)
        # process_availability reports through the end of the last target year, which reaches
        # further than the forecast horizon - clip to whichever of the two is wider.
        last_year = year + 1 if year == config.this_year.year else year
        # The day after 31 Dec of the last year (the end day is not included).
        avail_end = pd.Timestamp(year=last_year, month=12, day=31) + pd.Timedelta(days=1)
        # Cap = as_of month start + 13 months, but never earlier than the availability end.
        cap = (month_start + self._HORIZON).clip(lower=avail_end)
        # End the stay at the cap when the departure is later.
        stay_to = df['departure'].where(df['departure'] <= cap, cap)
        # Only what is read below rides the explode: at the largest site it makes 13M rows.
        df = df[[c for c in self._AFTER_STAY_EXPLODE if c in df.columns]]
        # One row per stay night, from stay_from up to but not including stay_to.
        df = self._expand_daily(df, 'stay_date', stay_from, stay_to, inclusive='left')
        _trace(f"roompicks {year}: after stay_date explode", df)

        # The PMS drops a room once its arrival has passed with the booking still short of a
        # checked-in status - a no-show, or a cancellation whose event never arrived.
        arrived = df['data.RoomPick.StatusCode'].astype(str).isin(self._arrived_codes(statuscodes))
        # Keep rooms that arrived, and rooms whose arrival is still after the as_of date.
        df = df[arrived | (df['pick_arrival'] > df['as_of'])].reset_index(drop=True)
        # pick_arrival is no longer needed.
        df.drop(columns=['pick_arrival'], inplace=True)
        _trace(f"roompicks {year}: after dropping never-arrived rooms", df)

        # Give the columns short report names.
        df = df.rename(columns={'data.SiteId': 'site_id',
                             'data.EntityId': 'entity_id',
                             'data.Reference': 'book_ref',
                             'data.RoomPick.RoomBlockRef': 'allotment_ref',
                             'data.RoomPick.MediaSource': 'media_source'})

        # --- For Actual & Forecast room sold
        # --- save a&f room sold and sleepers---
        rmsold = (
            df
            .groupby(
                ['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan', 'media_source', 'entity_id', 'book_ref', 'allotment_ref'],
                as_index=False
            )
            # room_sold = number of distinct picks in each group (nunique counts unique values).
            .agg(
                room_sold=('entity_id', 'nunique')
            )
        )

        # --- append block room ---
        anf_rmsold = pd.concat([rmsold, f_block], ignore_index=True)
        # Drop revenue columns the block rows bring in; the room-sold table does not need them.
        anf_rmsold = anf_rmsold.drop(columns=['revenue_net', 'fnb_net', 'mod_net'], errors='ignore')

        # --- filter accommodation revenue type only ---
        accom = df[df['revenuetype'] == "Accommodation"].copy()
        f_accom = accom[accom['stay_date'] > accom['as_of']] # For forcast revenue

        # --- For Actual Sleepers ---
        # One row per room-night, not per revenue row: a comp room carries no Accommodation
        # line, so filtering on revenue type kept its room and dropped its guests.
        # as_of >= stay_date then keep='first': the first snapshot that knows the night
        # happened, matching a_rmsold. A night added at check-out is in no earlier one.
        a_nights = (df[df['as_of'] >= df['stay_date']]
                    .sort_values('as_of')
                    .drop_duplicates(subset=['entity_id', 'stay_date'], keep='first'))
        # Total sleepers per site, year and stay night.
        a_sleepers = (
            a_nights
            .groupby(
                ['site_id', 'year', 'stay_date'],
                as_index=False
            )
            .agg(
                sleepers=('sleepers', 'sum')
            )
        )

        # --- For Forecast Revenue ---
        grouped_rev = (
            f_accom
            .groupby(
                ['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan', 'media_source', 'entity_id', 'book_ref', 'allotment_ref'],
                as_index=False
            )
            .agg(
                revenue_net = ('revenue_net', 'sum'),
            )
        )

        # dropna=False is load-bearing: f_block has no entity_id/book_ref, so the concat fills
        # them with NaN and the default groupby would drop every block row and all its revenue.
        rev = pd.concat([grouped_rev, f_block], ignore_index=True)
        # Sum the revenue again per group, so block rows and pick rows share one table.
        f_rev = (rev
                 .groupby(
                     ['site_id', 'year', 'as_of', 'stay_date', 'market_segment', 'rate_plan', 'media_source', 'entity_id', 'book_ref', 'allotment_ref'],
                     as_index=False, dropna=False)
                     .agg(
                         revenue_net = ('revenue_net', 'sum'),
                     )
        )

        # Log the row counts and return the three tables.
        logger.info(f"roompicks {year}: anf_rmsold={len(anf_rmsold)}, a_sleepers={len(a_sleepers)}, f_rev={len(f_rev)} rows")
        return anf_rmsold, a_sleepers, f_rev

    # ── reservation report: one row per pick and per block, as it stands now ──
    # Columns only the reservation report uses. roompicks() drops them early to save memory.
    _RESERVATION_ONLY = ('data.RoomPick.SourceName', 'data.RoomPick.AgentName')
    # Room-pick columns the reservation report reads.
    _PICK_COLS = ('time', 'data.EntityId', 'data.Reference', 'data.RoomPick.RoomBlockRef',
                  'data.RoomPick.CreationDate', 'data.RoomPick.StatusCode',
                  'data.RoomPick.CancellationDateUtc', 'data.RoomPick.SourceName', 'data.RoomPick.AgentName',
                  'data.RoomPick.RateLines')

    # Turn a UTC time stamp into UK local clock time.
    @classmethod
    def _local_time(cls, series: pd.Series) -> pd.Series:
        """A UTC stamp as UK local time, so a late-evening cancel keeps its own date."""
        # Parse the text as UTC times. A value that does not parse becomes NaT (pandas 'no time').
        utc = pd.to_datetime(cls._text(series), format='mixed', errors='coerce', utc=True)
        # Convert to UK time, then drop the time zone tag so the result is a plain (naive) datetime.
        return utc.dt.tz_convert(cls._AUDIT_TZ).dt.tz_localize(None)

    # Build one header row per group block from the allotments stream.
    def _block_headers(self, group_id: str, site_id: str) -> pd.DataFrame:
        """One row per block: its latest header, plus the cancel time history or snapshot holds."""
        # This site's block header history. .get gives None when the site has none.
        al = self.cleaned_df.get(f"{group_id}_{site_id}_allotments")
        # No usable history: return an empty table with the expected columns.
        if al is None or al.empty or 'AllotmentRef' not in al:
            return pd.DataFrame(columns=['group_name', 'block_created', 'block_updated',
                                         'block_status', 'block_cancel',
                                         'block_arrival', 'block_departure'])
        # Add a parsed time column `_t` and sort the rows oldest first.
        al = al.assign(_t=self._format_date(al['Time'])).sort_values('_t')
        # Keep the newest row of each block, indexed by its block reference.
        last = al.drop_duplicates('AllotmentRef', keep='last').set_index('AllotmentRef')
        # Helper: read one column of the latest rows as clean text, or all null if it is missing.
        get = lambda col: self._text(last[col]) if col in last else pd.Series(None, index=last.index)
        # Latest cancel time of each block in UK time, taken from the full history.
        cancel = (self._local_time(al['CancelTimeStampUTC']).groupby(al['AllotmentRef']).max()
                  if 'CancelTimeStampUTC' in al else pd.Series(dtype='datetime64[ns]'))
        # The header snapshot is a separate copy of the block headers.
        snap = self.cleaned_df.get(f"{group_id}_{site_id}_allotmentsnapshot")
        # Fill missing cancel times from the snapshot. combine_first keeps the history value
        # and takes the snapshot value only where the history has none.
        if snap is not None and not snap.empty and 'CancelTimeStampUTC' in snap:
            from_snap = self._local_time(snap['CancelTimeStampUTC']).groupby(snap['AllotmentRef']).max()
            cancel = cancel.combine_first(from_snap)
        # Build the result, one row per block. .dt.normalize() drops the time part of a date.
        return pd.DataFrame({
            'group_name': get('Description'),
            'block_created': self._local_time(get('CreatedTimeStampUTC')),
            'block_updated': self._local_time(last['Time']),
            # Status is a number. Int64 is the pandas integer type that allows nulls.
            'block_status': pd.to_numeric(last['Status'], errors='coerce').astype('Int64'),
            # reindex puts the cancel times in block order and leaves NaT where a block has none.
            'block_cancel': cancel.reindex(last.index),
            'block_arrival': self._format_date(get('DateArrive')).dt.normalize(),
            'block_departure': self._format_date(get('DateDepart')).dt.normalize(),
        })

    # Build one row per bedroom booking (room pick).
    def _booking_rows(self, group_id: str, site_id: str) -> pd.DataFrame:
        """One row per bedroom pick, from its latest state, with the whole stay's value.
        Segment and rate plan come from the first rate line."""
        # The full room pick history of this site.
        df = self.cleaned_df[f"{group_id}_{site_id}_roompicks"]
        # Copy only the columns used: the full history runs to millions of rows.
        keep = [c for c in self._PICK_COLS if c in df.columns]
        # Keep bedroom bookings only. Function room bookings are left out on purpose.
        df = df.loc[df['data.RoomPick.BookingType'] == 'Bedroom', keep]
        # No bedroom bookings: return an empty report with the standard columns.
        if df.empty:
            return pd.DataFrame(columns=self.RESERVATION_COLS)
        # Drop the extra picks that a cancellation itself writes.
        df = self._drop_cancel_echo(df)
        # Sort by event time and keep only the latest state of each pick (EntityId).
        df = (df.assign(_t=self._format_date(df['time'])).sort_values('_t')
              .drop_duplicates('data.EntityId', keep='last').reset_index(drop=True))

        # Parse each pick's RateLines text into a list of rate lines, one per date range.
        lines = self._parse_record_column(df['data.RoomPick.RateLines'], site_id, 'RateLines')
        # Collect one record per rate line in `recs`.
        recs = []
        # Walk each pick and its rate lines. A value that is not a list gives no lines.
        for i, rate_lines in zip(df.index, lines):
            for x in rate_lines if isinstance(rate_lines, (list, tuple)) else []:
                # Skip a rate line that did not parse into a dict.
                if not isinstance(x, dict):
                    continue
                # Start each revenue column at 0.0 for this rate line.
                rev = dict.fromkeys(self._REVENUE_COLS, 0.0)
                # Add each revenue item's amount before tax to its column: accommodation, F&B or MOD.
                for item in x.get('Revenue') or []:
                    if isinstance(item, dict):
                        rev[self._revenue_bucket(item)] += float(item.get('AmountBeforeTax') or 0)
                # Save the line: its pick, date range, rate plan, segment ('NA' if missing) and revenue.
                recs.append({'_pick': i, 'line_from': x.get('From'), 'line_to': x.get('To'),
                             'rate_plan': x.get('RatePlanCode'),
                             'market_segment': x.get('MarketSegment', 'NA'), **rev})
        # No rate lines at all: return an empty report.
        if not recs:
            return pd.DataFrame(columns=self.RESERVATION_COLS)

        # Make a table of the rate lines and turn From and To into dates.
        out = pd.DataFrame(recs)
        out['line_from'] = self._format_date(out['line_from']).dt.normalize()
        out['line_to'] = self._format_date(out['line_to']).dt.normalize()
        # Sort lines by pick, then by start date. 'stable' keeps the original order for ties.
        out = out.sort_values(['_pick', 'line_from'], kind='stable')
        # Join each pick's lines: first arrival, last departure, segment and rate plan of the
        # first line, and the summed revenue.
        out = out.groupby('_pick').agg(
            arrival=('line_from', 'min'), departure=('line_to', 'max'),
            market_segment=('market_segment', 'first'), rate_plan=('rate_plan', 'first'),
            **{c: (c, 'sum') for c in self._REVENUE_COLS})

        # `out` is indexed by pick row number, so look up the matching pick rows.
        pick = df.loc[out.index]
        # Mark these rows as bookings and copy the pick's reference fields.
        out['record_type'] = 'booking'
        out['book_ref'] = pick['data.Reference']
        out['pick_id'] = pick['data.EntityId']
        out['block_ref'] = self._text(pick['data.RoomPick.RoomBlockRef'])
        # Dates and status of the booking. Cancel and update times become UK local time.
        out['created_date'] = self._format_date(pick['data.RoomPick.CreationDate'])
        out['booking_status'] = pick['data.RoomPick.StatusCode']
        out['cancel_date'] = self._local_time(pick['data.RoomPick.CancellationDateUtc'])
        out['last_update'] = self._local_time(pick['time'])
        # Channel and travel agent profiles; the PMS Company report lists a booking under both
        for col, src in (('source_name', 'SourceName'), ('agent_name', 'AgentName')):
            # Build the full column name. Fill the column only if the extract has it, else None.
            src = f'data.RoomPick.{src}'
            out[col] = self._text(pick[src]) if src in pick else None
        # Rooms sold = number of nights between arrival and departure.
        out['room_sold'] = (out['departure'] - out['arrival']).dt.days
        # Return a clean 0..n index; reset_index drops the old pick numbers.
        return out.reset_index(drop=True)

    # Build one row per group block for the reservation report.
    def _block_rows(self, f_block: pd.DataFrame, headers: pd.DataFrame,
                    valid_ids: pd.Series) -> pd.DataFrame:
        """One row per block: held rooms not yet picked up, summed over a live block's future
        nights as of today, or a cancelled block's nights as they stood before the cancel."""
        # No block data: return an empty report.
        if f_block is None or f_block.empty:
            return pd.DataFrame(columns=self.RESERVATION_COLS)
        # Work on a copy and parse the two date columns.
        fb = f_block.copy()
        fb['as_of'] = self._format_date(fb['as_of'])
        fb['stay_date'] = self._format_date(fb['stay_date'])
        # Keep only the latest as_of (business date) of each block night (stay_date).
        fb = fb[fb['as_of'] == fb.groupby(['allotment_ref', 'stay_date'])['as_of'].transform('max')]
        # Older data can lack the F&B and MOD revenue columns, so add them as 0.0.
        for col in ('fnb_net', 'mod_net'):
            if col not in fb:
                fb[col] = 0.0

        # Copy the block headers and parse their date columns.
        head = headers.copy()
        for col in ('block_cancel', 'block_created', 'block_arrival', 'block_departure'):
            head[col] = pd.to_datetime(head[col], errors='coerce')
        # A block is cancelled when it has a cancel time and its status is not a counting status.
        head['cancelled'] = (head['block_cancel'].notna()
                             & ~head['block_status'].isin(pd.to_numeric(valid_ids, errors='coerce')))
        # Line up a header row with each block night row (reindex by block reference).
        cut = head.reindex(fb['allotment_ref'])
        # A live row is one whose latest as_of is today's report date.
        today = pd.Timestamp(config.as_of_date).normalize()
        live = (fb['as_of'] == today).to_numpy()
        # A lost row is a night of a cancelled block on or after its cancel date.
        lost = (cut['cancelled'].fillna(False).astype(bool).to_numpy()
                & (fb['stay_date'].to_numpy() >= cut['block_cancel'].dt.normalize().to_numpy()))
        # Keep live and lost rows only, sorted by block and night.
        fb = fb[live | lost].sort_values(['allotment_ref', 'stay_date'])
        # Nothing left: return an empty report.
        if fb.empty:
            return pd.DataFrame(columns=self.RESERVATION_COLS)

        # Sum rooms and revenue per block. Segment and rate plan come from the first night.
        out = fb.groupby('allotment_ref').agg(
            market_segment=('market_segment', 'first'), rate_plan=('rate_plan', 'first'),
            room_sold=('room_sold', 'sum'), accom_revenue=('revenue_net', 'sum'),
            fnb_revenue=('fnb_net', 'sum'), mod_revenue=('mod_net', 'sum'))
        # Put the headers in the same order as the summed blocks.
        head = head.reindex(out.index)
        # True where the block is cancelled. A block with no header counts as not cancelled.
        cancelled = head['cancelled'].fillna(False).astype(bool)
        # Build one report row per block. The cancel date shows only for a cancelled block.
        return pd.DataFrame({
            'record_type': 'block',
            'book_ref': out.index,
            'block_ref': out.index,
            'group_name': head['group_name'],
            'created_date': head['block_created'],
            'block_status': head['block_status'],
            'cancel_date': head['block_cancel'].where(cancelled),
            'arrival': head['block_arrival'],
            'departure': head['block_departure'],
            'market_segment': out['market_segment'],
            'rate_plan': out['rate_plan'],
            'room_sold': out['room_sold'],
            'accom_revenue': out['accom_revenue'],
            'fnb_revenue': out['fnb_revenue'],
            'mod_revenue': out['mod_revenue'],
        }).reset_index(drop=True)

    # Map each status number to the hotel's own label.
    def _status_names(self, group_id: str, site_id: str) -> pd.Series:
        """The hotel's own name for each status number, e.g. 9004 -> Group Confirmed."""
        # Status names of this site. If there are none, return an empty map.
        sn = self.cleaned_df.get(f"{group_id}_{site_id}_statusnames")
        if sn is None or sn.empty or 'data.Details.Description' not in sn:
            return pd.Series(dtype='object')
        # Make a Series: the index is the status id as a number, the value is its name.
        names = pd.Series(self._text(sn['data.Details.Description']).to_numpy(),
                          index=pd.to_numeric(sn['data.Details.StatusCodeId'], errors='coerce'))
        # Drop entries with no id or no name.
        names = names[names.index.notna() & names.notna()]
        # When an id appears twice, keep its last name.
        return names[~names.index.duplicated(keep='last')]

    # Build the reservation report for one site.
    def reservation(self, group_id: str, site_id: str, f_block: pd.DataFrame) -> pd.DataFrame:
        """One row per bedroom pick and one per held block, each in its latest state."""
        # .get: a site Clean skipped has no frames, and that is an empty report, not an error
        rp = self.cleaned_df.get(f"{group_id}_{site_id}_roompicks")
        # Status codes: the status ids that count as a live booking or block.
        statuscodes = self.cleaned_df.get(f"{group_id}_{site_id}_statuscodes")
        # No picks or no status codes: return an empty report.
        if rp is None or rp.empty or statuscodes is None or statuscodes.empty:
            return pd.DataFrame(columns=self.RESERVATION_COLS)
        # Build the three parts: block headers, booking rows and block rows.
        headers = self._block_headers(group_id, site_id)
        bookings = self._booking_rows(group_id, site_id)
        blocks = self._block_rows(f_block, headers, statuscodes['data.Details.StatusCodeId'])

        # Give each booking its block's group name and status.
        if not bookings.empty:
            bookings['group_name'] = bookings['block_ref'].map(headers['group_name'])
            bookings['block_status'] = bookings['block_ref'].map(headers['block_status'])
        # Each room keeps its own dates; the block row takes the group's latest change or pickup
        touched = (bookings.groupby('block_ref')['last_update'].max() if not bookings.empty
                   else pd.Series(dtype='datetime64[ns]'))
        # For each block, the later of its last header change and its last pickup.
        group_last = pd.concat([headers['block_updated'], touched], axis=1).max(axis=1)
        # Give each block row that date as its last update.
        if not blocks.empty:
            blocks['last_update'] = blocks['block_ref'].map(group_last)

        # A status the hotel has not named keeps its number, so nothing reads as blank
        names = self._status_names(group_id, site_id)
        # Add the status name to both parts. Int64 lets the status id be null.
        for part in (bookings, blocks):
            if not part.empty:
                ids = pd.to_numeric(part['block_status'], errors='coerce').astype('Int64')
                part['block_status_name'] = ids.map(names).fillna(ids.astype('string'))
        # Give both parts the same report columns and stack them into one table.
        parts = [p.reindex(columns=self.RESERVATION_COLS) for p in (bookings, blocks) if not p.empty]
        out = (pd.concat(parts, ignore_index=True) if parts
               else pd.DataFrame(columns=self.RESERVATION_COLS))
        # Revenue columns: make them numbers, fill blanks with 0 and round to 2 decimals.
        for col in self._REVENUE_COLS:
            out[col] = pd.to_numeric(out[col], errors='coerce').fillna(0).round(2)
        # Date only, like arrival and departure; cancel_date is already UK local, so its day holds.
        for col in ('created_date', 'last_update', 'cancel_date'):
            out[col] = pd.to_datetime(out[col], errors='coerce').dt.normalize()
        # Log the counts and return the report.
        logger.info(f"reservation: {len(bookings)} pick(s) and {len(blocks)} block(s)")
        return out

    # Header columns that hold the rate plan, market segment and media source codes.
    _HEADER_CODES = ('PackageCode', 'SourceCode', 'MediaCode')
    # The PMS label used when a block has no market segment.
    _NO_SEGMENT = '[No Market Segment]'

    # Add the bulk block upload to the blockday history.
    @staticmethod
    def _with_uploads(blockdays: pd.DataFrame, uploads) -> tuple:
        """Blockdays plus the PMS's bulk upload, a checkpoint of every block on that day:
        later history overrides it. Also returns the blocks known only from the upload."""
        # No upload: return the history unchanged and no upload-only blocks.
        if uploads is None or uploads.empty or 'AllotmentRef' not in uploads:
            return blockdays, set()
        # Blocks already in the history.
        known = set(blockdays['AllotmentRef']) if 'AllotmentRef' in blockdays else set()
        # Blocks that appear only in the upload.
        unseen = set(uploads['AllotmentRef']) - known
        logger.info(f"blockdays: {len(uploads)} uploaded block day(s), {len(unseen)} block(s) "
                    f"known only from the upload")
        # Use the history's columns, or the upload's columns if the history has none.
        cols = list(blockdays.columns) if len(blockdays.columns) else list(uploads.columns)
        # Stack the upload under the history, with the same columns.
        merged = pd.concat([blockdays, uploads.reindex(columns=cols)], ignore_index=True)
        return merged, unseen

    # Add cancels that only the header snapshot records.
    def _with_lost_cancels(self, allotments: pd.DataFrame, snapshot, valid_ids) -> pd.DataFrame:
        """Add a cancellation only the header snapshot knows: the history still has the block
        live, the snapshot has it cancelled, so it ends at the snapshot's cancel time."""
        # No snapshot cancel data or no headers: nothing to add.
        if snapshot is None or snapshot.empty or 'CancelTimeStampUTC' not in snapshot or allotments.empty:
            return allotments
        # Snapshot cancel time, and the snapshot rows cancelled with a non-counting status.
        when = self._format_date(snapshot['CancelTimeStampUTC'])
        cancelled = snapshot[when.notna() & ~snapshot['Status'].isin(valid_ids)].assign(Time=when)
        # The latest history row of each block.
        last = (allotments.assign(_t=self._format_date(allotments['Time']))
                .sort_values('_t').drop_duplicates('AllotmentRef', keep='last').set_index('AllotmentRef'))
        # Blocks whose latest history row still has a counting (live) status.
        live = last[last['Status'].isin(valid_ids)]
        # Snapshot cancels of live blocks that come after the block's latest history row.
        lost = cancelled[cancelled['AllotmentRef'].isin(live.index)]
        lost = lost[lost['Time'] > lost['AllotmentRef'].map(live['_t'])]
        # No such cancels: return the history unchanged.
        if lost.empty:
            return allotments
        # Log them and add them to the history as extra rows.
        logger.info(f"blockdays: {len(lost)} cancellation(s) known only from the header snapshot")
        return pd.concat([allotments, lost.reindex(columns=allotments.columns)], ignore_index=True)

    # Build f_block: rooms held per block per stay night, as of each business date.
    def blockdays(self, group_id: str, site_id: str, year: int) -> pd.DataFrame:
        """transform blockdays, allotments, statuscodes to get group block info"""
        logger.info(f"blockdays {year}: start")
        # Copy the blockday, block header and status code streams of this site.
        blockdays  = self.cleaned_df[f"{group_id}_{site_id}_blockdays"].copy()
        allotments = self.cleaned_df[f"{group_id}_{site_id}_allotments"].copy()
        statuscodes = self.cleaned_df[f"{group_id}_{site_id}_statuscodes"].copy()

        # Step -1: add the PMS's bulk upload, a checkpoint of every block that later
        # history overrides. `uploaded` holds the blocks known only from the upload.
        blockdays, uploaded = self._with_uploads(
            blockdays, self.cleaned_df.get(f"{group_id}_{site_id}_blockdayuploads"))

        # Stop early when there are no block days or no block headers.
        if blockdays.empty or allotments.empty:
            # A property with no group blocks has no folder for these streams, so an
            # empty result with the right columns is the honest answer.
            logger.info(f"blockdays {year}: no group block data - empty result")
            return empty_f_block()

        # Step 0: a BlockDayDeleted payload is all null, so untouched the delete is dropped and
        # the block's last rooms/revenue survive to ForDate - 1. Recover ForDate, zero the rest.
        is_deleted   = blockdays['EventType'] == "BlockDayDeleted"
        # For each Id, the ForDate values of its rows that are not deletes.
        updated_fd   = blockdays.loc[~is_deleted].groupby('Id')['ForDate']
        # Keep the ForDate only where an Id has exactly one.
        for_date_map = updated_fd.first()[updated_fd.nunique() == 1]   # skip Id 0, a shared placeholder
        # Give each deleted row its Id's ForDate, zero rooms and no revenue.
        blockdays.loc[is_deleted, 'ForDate']        = blockdays.loc[is_deleted, 'Id'].map(for_date_map)
        blockdays.loc[is_deleted, 'RemainingRooms'] = 0
        blockdays.loc[is_deleted, 'Revenues']       = None
        # Log how many deletes there are and how many got a ForDate.
        logger.info(f"blockdays: {int(is_deleted.sum())} deleted block day(s), "
                    f"{int(blockdays.loc[is_deleted, 'ForDate'].notna().sum())} matched to a ForDate")

        # Step 0.5: read the sweeps while EventType is still here - the ones that lost a
        # message end a block day no later batch ever restates, so Step 6.5 cannot see it.
        lost_deletes = self._missing_deletes(blockdays, group_id, site_id)
        # EventType is not needed after this point.
        blockdays.drop(columns=['EventType'], inplace=True)

        # A delete whose ForDate could not be recovered has no date to attribute rooms or
        # revenue to, and its leftover null makes the ForDate max below fail on object dtype.
        blockdays = blockdays[blockdays['ForDate'].notna()].reset_index(drop=True)

        # f_block keeps only stay_date > as_of, so a ForDate before the pass year can never
        # survive - drop it ahead of the heavy multi-step processing
        bd_years = self._format_date(blockdays['ForDate']).dt.year
        # Keep only ForDates in or after the pass year.
        blockdays = blockdays[bd_years >= year].reset_index(drop=True)

        # ========================
        # --- allotments ---
        # ========================

        # Add cancels known only from the snapshot, then parse the header times.
        # Step 1
        allotments = self._with_lost_cancels(
            allotments, self.cleaned_df.get(f"{group_id}_{site_id}_allotmentsnapshot"),
            statuscodes['data.Details.StatusCodeId'])
        # Parse the header time column to datetime.
        allotments['Time'] = self._format_date(allotments['Time'])
        # The first header codes (rate plan, segment, media) each block ever had.
        first_header = (allotments.sort_values('Time').groupby('AllotmentRef')
                        [list(self._HEADER_CODES)].first())

        # Turn each header time into the hotel business date. Audit close ends a day.
        # Step 2
        allotments['system_date'] = self._business_date(allotments['Time'], group_id, site_id)

        # Deduplicate by (AllotmentRef, system_date): keep last update per day
        # so next_sys_date_al is always different from system_date
        allotments = (allotments.sort_values(['AllotmentRef', 'Time'])
                    .groupby(['AllotmentRef', 'system_date'], as_index=False).last())

        # Steps 3 & 4: compute next_sys_date (guaranteed different after dedup)
        allotments = allotments.sort_values(['AllotmentRef', 'system_date']).reset_index(drop=True)
        # shift(-1) gives each row the business date of the block's next header row.
        next_sys_date_al = allotments.groupby('AllotmentRef')['system_date'].shift(-1)

        # Only a non-counting status that no counting one follows cancels the block; an
        # earlier run (9001 then 9003) only pauses it, or the block is lost for good.
        is_valid = allotments['Status'].isin(statuscodes['data.Details.StatusCodeId'])
        # Business date of each header row as a timestamp.
        sys_ts = self._format_date(allotments['system_date'])
        # Last date on which each block had a counting status. transform keeps one value per row.
        last_valid = sys_ts.where(is_valid).groupby(allotments['AllotmentRef']).transform('max')
        # Trailing: a non-counting row after the last counting one, or a block with none at all.
        trailing = ~is_valid & (last_valid.isna() | (sys_ts > last_valid))
        # Cancel date per block: its first trailing non-counting date.
        cancel_map = (allotments[trailing]
                    .groupby('AllotmentRef')['system_date'].min().to_dict())
        # Paused: a non-counting row that a counting row follows later.
        paused = ~is_valid & ~trailing
        # Each pause runs from its row's date to the day before the next header row.
        pauses = pd.DataFrame({
            'AllotmentRef': allotments.loc[paused, 'AllotmentRef'],
            'pause_from': sys_ts[paused],
            'pause_to': self._format_date(next_sys_date_al[paused]) - pd.Timedelta(days=1),
        })

        # Last stay night (ForDate) of each block, taken from the block days.
        max_fd_map = blockdays.groupby('AllotmentRef')['ForDate'].max()
        allotments['_max_ForDate'] = allotments['AllotmentRef'].map(max_fd_map)
        # Day before the last stay night, the next header date, and this row's own date.
        before_fd   = self._format_date(allotments['_max_ForDate']) - pd.Timedelta(days=1)
        next_ts     = self._format_date(next_sys_date_al)
        as_of_min_al = self._format_date(allotments['system_date'])

        # as_of_max: the day before the next row, a cancellation included - the PMS drops a block
        # on its cancel day, as roompicks drops a pick. No next row: the day before the last ForDate.
        as_of_max_al = (next_ts - pd.Timedelta(days=1)).where(next_ts.notna(), before_fd)

        # Valid rows -> date range; invalid rows -> [] (cancellation terminators)
        allotments['as_of'] = [
            (pd.date_range(start=mn, end=mx, freq='D').tolist() if pd.notna(mx) and mx >= mn else [mn])
            if v else []
            for v, mn, mx in zip(is_valid, as_of_min_al.values, as_of_max_al.values)
        ]

        # Step 4.1: explode as_of
        allotments = allotments.explode('as_of').dropna(subset=['as_of']).reset_index(drop=True)
        # Remove the helper column.
        allotments.drop(columns=['_max_ForDate'], inplace=True)

        # ========================
        # --- blockdays ---
        # ========================

        # Parse the time of each block day event.
        # Step 5
        blockdays['Time'] = self._format_date(blockdays['Time'])

        # Turn each event time into the hotel business date.
        # Step 6
        blockdays['system_date'] = self._business_date(blockdays['Time'], group_id, site_id)

        # Filter: exclude blockday records with system_date > cancel_date for that AllotmentRef
        bd_cancel_dt = self._format_date(blockdays['AllotmentRef'].map(cancel_map))
        # Keep rows with no cancel, or rows dated on or before the cancel date.
        mask_bd_ok   = bd_cancel_dt.isna() | (self._format_date(blockdays['system_date']) <= bd_cancel_dt)
        blockdays = blockdays[mask_bd_ok].reset_index(drop=True)

        # Step 6.5: read the re-pushes off the raw batches - Step 7 keeps one row per day and
        # would merge a restatement with whatever single update followed it that day.
        closures = self._unless_updated_later(self._repush_closures(blockdays), blockdays)
        # Log how many block days a re-push ended.
        logger.info(f"blockdays {year}: {len(closures)} block day(s) ended by a re-push")
        # Add the closures that stand in for the deletes the event log never sent.
        closures = pd.concat([closures, lost_deletes], ignore_index=True)

        # Step 7: keep last update per Id, system_date, AllotmentRef, ForDate
        blockdays = (blockdays
                    .sort_values('Time')
                    .groupby(['Id', 'system_date', 'AllotmentRef', 'ForDate'])
                    .last()
                    .reset_index())

        # Step 8: define as_of per Id, AllotmentRef, ForDate
        blockdays = blockdays.sort_values(['Id', 'AllotmentRef', 'ForDate', 'system_date'])
        # For each block day, the business date of its next row (shift(-1)).
        next_sys_date_bd   = blockdays.groupby(['Id', 'AllotmentRef', 'ForDate'])['system_date'].shift(-1)
        # as_of runs from this row's date to the day before the next row,
        # or to the day before the stay night when there is no next row.
        as_of_min_bd        = self._format_date(blockdays['system_date'])
        before_next_bd     = self._format_date(next_sys_date_bd) - pd.Timedelta(days=1)
        before_stay_date_bd = self._format_date(blockdays['ForDate']) - pd.Timedelta(days=1)
        as_of_max_bd = before_next_bd.where(before_next_bd.notna(), before_stay_date_bd)

        # Step 8.0: a state the next re-push dropped holds only up to the day before it
        before_repush_bd = self._repush_cap(blockdays, closures) - pd.Timedelta(days=1)
        # Use the earlier of the two end dates (min across the two columns).
        as_of_max_bd = pd.concat([as_of_max_bd, before_repush_bd], axis=1).min(axis=1)

        # Build the list of as_of dates of each row, limited to the pass year.
        blockdays['as_of'] = self._as_of_spans(as_of_min_bd, as_of_max_bd, year)

        # Step 8.1: explode as_of
        blockdays = blockdays.explode('as_of').dropna(subset=['as_of']).reset_index(drop=True)

        # Cap blockdays as_of before cancel_date per AllotmentRef: off the books on the day itself
        blockdays['as_of'] = self._format_date(blockdays['as_of'])
        # Cancel date per row. Keep rows with no cancel or with as_of before it.
        bd_cancel_ts = self._format_date(blockdays['AllotmentRef'].map(cancel_map))
        blockdays = blockdays[bd_cancel_ts.isna() | (blockdays['as_of'] < bd_cancel_ts)].reset_index(drop=True)

        # Off the books, too, on any day its status did not count
        if not pauses.empty:
            # Pair each row (its row number kept in 'index') with every pause of its block.
            hit = (blockdays[['AllotmentRef', 'as_of']].reset_index()
                   .merge(pauses, on='AllotmentRef'))
            # Row numbers whose as_of falls inside a pause.
            hit = hit.loc[hit['as_of'].between(hit['pause_from'], hit['pause_to']), 'index']
            # Drop those rows.
            blockdays = blockdays.drop(index=hit.unique()).reset_index(drop=True)

        # Step 9: merge allotments into blockdays on ['AllotmentRef', 'as_of'],
        #         then forward-fill Status sorted by as_of asc
        allot_merge = allotments.copy()
        # Parse as_of in the header copy so the merge keys match.
        allot_merge['as_of'] = self._format_date(allot_merge['as_of'])

        # Left merge: keep every block day and add the header row of the same block and date.
        blockdays = blockdays.merge(allot_merge, on=['AllotmentRef', 'as_of'], how='left')
        # Sort by block, night and date. ffill fills a missing Status from the previous date.
        blockdays = blockdays.sort_values(['AllotmentRef', 'ForDate', 'as_of'])
        blockdays['Status'] = blockdays.groupby(['AllotmentRef', 'ForDate'])['Status'].ffill()

        # An uploaded block has no live header row before its first event, which is often
        # its cancellation - take its codes from the earliest header it ever had.
        for col in self._HEADER_CODES:
            # The block's earliest header value of this code.
            fill = blockdays['AllotmentRef'].map(first_header[col])
            # Fill a missing code with it, but only for blocks known only from the upload.
            blockdays[col] = blockdays[col].where(
                blockdays[col].notna() | ~blockdays['AllotmentRef'].isin(uploaded), fill)

        # Step 10: Accommodation revenue, one value per block day. Not a row filter: a package
        # priced all on Food has no Accommodation line but still holds rooms.
        revenues = self._parse_record_column(blockdays['Revenues'], site_id, 'Revenues')
        # Accommodation, F&B and MOD Nett revenue of each block day.
        blockdays['Revenue.Nett'] = [self._accommodation_nett(r) for r in revenues]
        blockdays['Revenue.Fnb'] = [self._bucket_nett(r, 'fnb_revenue') for r in revenues]
        blockdays['Revenue.Mod'] = [self._bucket_nett(r, 'mod_revenue') for r in revenues]
        # True where the block day has an Accommodation revenue line.
        priced = pd.Series([self._has_accommodation(r) for r in revenues], index=blockdays.index)
        # The raw Revenues column is not needed any more.
        blockdays.drop(columns=['Revenues'], inplace=True)

        # Step 11: filter RemainingRooms != 0. Id 0 is a shared placeholder that restates the
        # block's size unpriced, so it counts only with a room price, as before.
        blockdays = blockdays[(blockdays['RemainingRooms'] != 0)
                              & ((blockdays['Id'] != 0) | priced)].reset_index(drop=True)

        # Add the site id and the as_of year.
        blockdays['site_id'] = site_id
        blockdays['year'] = blockdays['as_of'].dt.year.astype('Int64')

        # A block with no market segment gets the PMS's own label, which market_segment.csv maps.
        no_segment = blockdays['SourceCode'].isna() | blockdays['SourceCode'].astype(str).isin(['None', ''])
        # Replace the missing segment with the PMS label.
        blockdays.loc[no_segment, 'SourceCode'] = self._NO_SEGMENT

        # Step 12: aggregate
        f_block = (
            blockdays
            # Group by site, year, as_of, stay night, codes and block.
            .groupby(['site_id', 'year', 'as_of', 'ForDate', 'SourceCode', 'PackageCode', 'MediaCode', 'AllotmentRef'], as_index=False)
            # Sum the rooms and each revenue type.
            .agg(room_sold = ('RemainingRooms', 'sum'),
                 revenue_net = ('Revenue.Nett', 'sum'),
                 fnb_net = ('Revenue.Fnb', 'sum'),
                 mod_net = ('Revenue.Mod', 'sum'))
                 # Rename to the report column names.
                 .rename(columns={'ForDate': 'stay_date',
                                  'SourceCode': 'market_segment',
                                  'PackageCode': 'rate_plan',
                                  'MediaCode': 'media_source',
                                  'AllotmentRef': 'allotment_ref'
                                  })
        )

        # RemainingRooms is double in any year whose file was written all-null, so pin the
        # count instead of letting it inherit whichever dtype that year's parquet happened to get.
        f_block['room_sold'] = f_block['room_sold'].astype('Int64')

        # Keep as_of up to the report date, and stay nights after as_of (future nights only).
        f_block = f_block[(f_block['as_of'] <= config.as_of_date) &
                          (f_block['stay_date'] > f_block['as_of'])]

        # Make all column names lower case text.
        f_block.columns = f_block.columns.astype(str).str.lower()

        # Log the row count and return f_block.
        logger.info(f"blockdays {year}: f_block={len(f_block)} rows")
        return f_block

    # Return the count of sellable bedrooms for one site.
    def rooms(self, group_id: str, site_id: str) -> int:
        """Sellable bedrooms for one site. Must be a plain int - a Series here becomes an
        index-aligned column of mostly NaN, and availability dies on astype(int)."""
        # Get the cleaned rooms table for this site. Keys look like '<group>_<site>_rooms'.
        df = self.cleaned_df[f"{group_id}_{site_id}_rooms"]
        # Clean groups by (site, code), so filter on both - one file can hold several sites.
        mine = df[df['data.Details.SiteId'] == site_id]
        # Keep only bedroom group codes and take their total_stock (room count) column.
        match = mine[mine['data.Details.GroupCode'].isin(BEDROOM_GROUP_CODES)]['total_stock']

        # No bedroom row means the group code list is out of date. Stop with a clear error.
        if match.empty:
            raise ValueError(
                f"{site_id}: no bedroom group code in {sorted(BEDROOM_GROUP_CODES)}. "
                f"Found {sorted(mine['data.Details.GroupCode'].unique().tolist())} - "
                f"add the spelling to BEDROOM_GROUP_CODES if one of these is bedrooms."
            )
        # Add up the stock of all bedroom rows and return it as a plain int.
        return int(match.sum())

    # Build per-night counts of rooms taken out of service (dfs, oos, ooo, ...).
    def maintenance(self, group_id: str, site_id: str) -> pd.DataFrame:
        """transform maintenancewindows to get the rooms information (total_stock, room_sold, dfs, roomavai)"""
        # Log the start, then copy the table so the shared cleaned data stays unchanged.
        logger.info("maintenance: start")
        dfs = self.cleaned_df[f"{group_id}_{site_id}_maintenance"].copy()

        # No maintenance windows: return an empty frame with the expected columns.
        if dfs.empty:
            logger.info("maintenance: no maintenance windows - empty result")
            return empty_anf_roos()

        # Turn the event time text into real dates.
        dfs['eventTime'] = self._format_date(dfs['eventTime'])
        # Keep only the latest event per window and room. groupby().last() takes the last row
        # of each group, and the sort by time makes that row the newest.
        dfs = (
            dfs
            .sort_values(['data.Details.EntityId', 'eventTime'])
            .groupby(['data.Details.SiteId','data.Details.EntityId', 'data.Details.RoomID'], as_index=False)
            .last()
        )

        # --- expand stay_date range from StartDate to EndDate (exclusive of EndDate) ---
        # Turn the start and end dates into real dates.
        dfs['data.Details.StartDate'] = self._format_date(dfs['data.Details.StartDate'])
        dfs['data.Details.EndDate']   = self._format_date(dfs['data.Details.EndDate'])

        # For each window, list every night from StartDate up to the day before EndDate.
        dfs['stay_date'] = [
            pd.date_range(start=s, end=e, freq='D', inclusive='left').tolist()
            for s, e in zip(dfs['data.Details.StartDate'], dfs['data.Details.EndDate'])
        ]
        # explode gives one row per night. Drop windows with no nights and renumber the rows.
        dfs = dfs.explode('stay_date').dropna(subset=['stay_date']).reset_index(drop=True)

        # --- aggregate unique rooms per stay_date and ActionDescription ---
        dfs = (
            dfs
            .groupby(['eventType', 'data.Details.SiteId', 'stay_date', 'data.Details.ActionDescription'], as_index=False)
            .agg(rooms=('data.Details.RoomID', 'nunique'))
        )

        # Drop deleted windows; those rooms are back in service.
        dfs = dfs[dfs['eventType'] != "RoomMaintenanceDeleted"]

        # --- pivot ActionDescription into columns (dfs, oos, ooo, ...) ---
        anf_roos = dfs.pivot_table(
            index=['data.Details.SiteId', 'stay_date'],
            columns='data.Details.ActionDescription',
            values='rooms',
            aggfunc='sum'
        ).reset_index().fillna(0)
        # Clear the column axis name that pivot_table leaves behind.
        anf_roos.columns.name = None
        # Rename columns: site_id, stay_date, then each action name in lower case.
        anf_roos.columns = ['site_id', 'stay_date'] + [c.lower() for c in anf_roos.columns[2:]]
        # Make stay_date a real date and add the calendar year of each night.
        anf_roos['stay_date'] = self._format_date(anf_roos['stay_date'])
        anf_roos['year'] = anf_roos['stay_date'].dt.year.astype('Int64') #should contain ['site_id', 'year', 'stay_date', 'dfs', ...]

        # Log the row count and return the per-night table.
        logger.info(f"maintenance: {len(anf_roos)} date rows")
        return anf_roos

    # Run the full transform for every site and year. Return True only if all succeed.
    def _transform(self):
        _ = self.sp.drive_id  # pre-warm cache before parallel saves

        # Build and save all outputs for one site and one year.
        def _process_year(group_id, site_id, year, anf_roos, total_stock):
            # Note the start time so the log can show how long the year took.
            t0 = datetime.now()
            logger.info(f"{year} ── Transform started ──────────────────────")

            # Phase 1: fintrans + blockdays in parallel
            logger.info(f"{year} Phase 1: fintrans + blockdays (parallel)")
            # Run two workers. call_tagged tags each task with a name for the logs.
            with ContextThreadPoolExecutor(max_workers=2) as executor:
                # fintrans gives EOD money and actual revenue. blockdays gives group block nights.
                fut_fintrans  = executor.submit(call_tagged, "fintrans",  self.fintrans,  group_id, site_id, year)
                fut_blockdays = executor.submit(call_tagged, "blockdays", self.blockdays, group_id, site_id, year)
                # Wait for both tasks and collect their results.
                eod, a_rev = fut_fintrans.result()
                f_block    = fut_blockdays.result()
            # Free memory now, then log how much the process uses.
            gc.collect()
            logger.info(memory.usage(f"{year} after phase 1"))

            # Phase 2: roompicks needs f_block from blockdays
            logger.info(f"{year} Phase 2: roompicks")
            # Turn room picks into rooms sold, actual sleepers and forecast revenue.
            with log_context("roompicks"):
                anf_rmsold, a_sleepers, f_rev = self.roompicks(group_id, site_id, f_block, year)
            # Free memory and log usage again.
            gc.collect()
            logger.info(memory.usage(f"{year} after phase 2"))

            # Phase 3: 3 saves in parallel
            logger.info(f"{year} Phase 3: saving outputs (parallel)")
            # Save availability, EOD and actual forecast at the same time with 3 workers.
            with ContextThreadPoolExecutor(max_workers=3) as executor:
                fut_avai = executor.submit(call_tagged, "availability", self.process_availability, group_id, site_id, anf_rmsold, anf_roos, total_stock, a_sleepers, year)
                fut_eod  = executor.submit(call_tagged, "eod",          self.process_eod,          group_id, site_id, eod, year)
                fut_anf  = executor.submit(call_tagged, "actual_forecast", self.process_actual_forecast, group_id, site_id, anf_rmsold, a_rev, f_rev, year)
                # Wait for all three saves. Each result is True when the save worked.
                results  = [fut_avai.result(), fut_eod.result(), fut_anf.result()]
            # Delete the large tables this year no longer needs, then free memory.
            del anf_rmsold, a_sleepers, f_rev, eod, a_rev
            gc.collect()
            logger.info(memory.usage(f"{year} after phase 3"))

            # Phase 4: the reservation report, alone once the other outputs are freed.
            # It is latest-state, so only the current year's pass, whose f_block is today's, writes it.
            if year == config.this_year.year:
                # Log the phase, save the reservation report and add its result to the list.
                logger.info(f"{year} Phase 4: reservation")
                results.append(call_tagged("reservation", self.process_reservation, group_id, site_id, f_block))
            # f_block is no longer needed. Free it and log memory use.
            del f_block
            gc.collect()
            logger.info(memory.usage(f"{year} after phase 4"))

            # Work out the run time in whole seconds.
            elapsed = int((datetime.now() - t0).total_seconds())
            # The year passes only if every output saved.
            success = all(results)
            # Log the result and return it to the site loop.
            logger.info(f"{year} ── Transform {'OK' if success else 'FAILED'} in {elapsed}s ──────────────────")
            return success

        # Run all years for one site. Return True only if every year succeeded.
        def _process_site(group_id, site_id):
            # Tag every log line and status row from here with this group/site.
            label = f"{group_id}/{site_id}"
            with log_context(label), etl_status.status_scope(group_id=group_id, site_id=site_id):

                # maintenance and rooms run before the year loop, so a failure here would
                # otherwise escape with no status row of its own.
                try:
                    # Load out-of-order nights and the bedroom count at the same time.
                    with ContextThreadPoolExecutor(max_workers=2) as executor:
                        fut_maintenance = executor.submit(call_tagged, "maintenancewindows", self.maintenance, group_id, site_id)
                        fut_rooms       = executor.submit(call_tagged, "rooms",              self.rooms,       group_id, site_id)
                        # Wait for both results.
                        anf_roos    = fut_maintenance.result()
                        total_stock = fut_rooms.result()
                # Log the full error and mark the site as failed.
                except Exception as exc:
                    logger.error(f"Site failed before any year could run: {exc}", exc_info=True)
                    return False
                # Log the stock and the list of years to process.
                logger.info(f"  total_stock = {total_stock}, years = {self.years}")

                # One year per pass keeps the as_of explosion in RAM; a year that fails must not
                # cost the years after it, so each is caught on its own.
                failed = 0
                # Process each year in turn and count failures.
                for year in self.years:
                    try:
                        # A year can return False without raising; count that as a failure too.
                        if not _process_year(group_id, site_id, year, anf_roos, total_stock):
                            failed += 1
                    except Exception as exc:
                        # exc_info, not a joined traceback: the log file keeps the full trace
                        # while the status row keeps one readable line.
                        logger.error(f"{year} Year failed: {exc}", exc_info=True)
                        failed += 1
                    # Free memory between years.
                    gc.collect()
                # Write one status row for the site: OK, or SKIPPED with the failed year count.
                site_ok = failed == 0
                etl_status.record(etl_status.OK if site_ok else etl_status.SKIPPED,
                                  "transformed" if site_ok
                                  else f"{failed} of {len(self.years)} years failed")
                # Tell the caller if the site passed.
                return site_ok

        # Optimization 4: parallelize per site, capped - see SITE_WORKERS
        # Start as True; any failed site sets it to False.
        all_success = True
        # Choose how many sites run at once.
        workers = self._site_workers(len(self.group_ids))
        # Log the number of sites and workers.
        logger.info(f"Transforming {len(self.group_ids)} site(s) across {workers} workers.")
        # Start one task per site in a thread pool.
        with ContextThreadPoolExecutor(max_workers=workers) as executor:
            # Map each running task (a future) to its group and site, to know which one ended.
            futures = {
                executor.submit(_process_site, group_id, site_id): (group_id, site_id)
                for group_id, site_id, *_ in self.group_ids
            }
            # Handle each site as soon as it finishes, in any order.
            for future in as_completed(futures):
                # Look up which site this task was for.
                group_id, site_id = futures[future]
                # Here, not inside _process_site: this also covers a site that died before
                # its own cleanup could run. A standalone run holds every site at once.
                self._release_site(group_id, site_id)
                # Get any error the task raised and did not catch.
                exc = future.exception()
                if exc:
                    # Scoped, not just tagged: an unattributed ERROR row hides behind the
                    # Admin tab's hotel filter.
                    with log_context(f"{group_id}/{site_id}"), \
                         etl_status.status_scope(group_id=group_id, site_id=site_id):
                        logger.error(f"Unhandled exception: {exc}", exc_info=exc)
                    # A crash means the whole run is not a success.
                    all_success = False
                # A site that returned False also fails the run.
                elif not future.result():
                    all_success = False

        # Return True only if every site succeeded.
        return all_success

