# Project helpers: a named logger, a log-context tag, and a thread pool that keeps that tag.
from services.logger import get_logger, log_context, ContextThreadPoolExecutor
# LocalStore reads parquet files from the demo_data/raw folder.
from services.local_storage import LocalStore
# etl_status records skipped or failed streams for the run status report.
from services import etl_status
# as_completed gives back each thread result as soon as it finishes.
from concurrent.futures import as_completed
# config holds site lists and folder paths.
import config
# pyarrow.compute builds row filters that run while the parquet file is read.
import pyarrow.compute as pc
# pandas holds each cleaned table as a DataFrame.
import pandas as pd

# Logger for this module. Messages show the name 'api_clean_data'.
logger = get_logger('api_clean_data')

# Clean reads raw PMS parquet back and keeps only the rows and columns
# that the transform step needs.
class Clean:
    # Streams that must exist. If one is missing, the whole site is skipped.
    REQUIRED_STREAMS = etl_status.REQUIRED_STREAMS

    # group_ids: list of (group id, site id, ...) tuples. None means all sites.
    def __init__(self, group_ids: list = None):
        # `is None`, not `or`: an explicit empty list means no sites, not "use them all".
        self.group_ids = config.pms['sites'] if group_ids is None else list(group_ids)
        # Root folder that holds the raw parquet files.
        self.raw_dir = config.paths['raw_dir']
        # Output: maps a name like '<group>_<site>_fintrans' to its cleaned DataFrame.
        self.cleaned_df = {}
        # Sites that failed to clean, as (group id, site id) pairs.
        self.skipped_sites = []
        # Reader for the raw folder on the local disk.
        self.sp_reader = LocalStore()

    # ── Private Helpers ───────────────────────────────────────────

    # Read one raw stream for one site. rows is an optional row filter, cols the columns to keep.
    def _read_parquet(
        self,
        groupId: str,
        siteId: str,
        stream: str,
        rows: pc.Expression = None,
        cols: list = None
    ) -> pd.DataFrame:
        # Raw folder path: <raw dir>/<group>/<site>/<stream>.
        path = f"{self.raw_dir}/{groupId}/{siteId}/{stream}"
        # Read all parquet files in that folder. Apply the row filter and column list at read time.
        df = self.sp_reader.read_parquet(path, rows=rows, cols=cols)

        # file_count, not df.empty: a row filter that matches nothing is not a missing stream.
        if df.attrs.get("file_count", 1) == 0:
            # A required stream with no files stops this site with MissingStreamError.
            if stream in self.REQUIRED_STREAMS:
                raise etl_status.MissingStreamError(groupId, siteId, stream)
            # An optional stream with no files is logged and marked SKIPPED. An empty table returns.
            logger.info(f"No {stream} files - skipping this stream")
            etl_status.record(etl_status.SKIPPED, f"no {stream} data", stream=stream)
        # Give back the table, which can be empty.
        return df
    
    # ── Clean Methods ─────────────────────────────────────────────     
      
    # Money postings (charges, payments, ledger moves) for one site.
    def fintransactions(self, groupId: str, siteId: str):
        # Columns to keep from each fintransactions event.
        NEEDED_COLS = [
                'eventTime',
                'data.Details.EntityId',
                'data.Details.SiteId',
                'data.Details.TransId',
                'data.Details.AttributableDate',
                'data.Details.EntryType',
                # 0 is "General" - a charge typed in by hand, not a room night sold
                'data.Details.ItemType',
                'data.Details.AnalCode',
                'data.Details.Description',
                'data.Details.PackageCode',
                'data.Details.BookRef',
                'data.Details.PaymentCode',
                'data.Details.Status',
                'data.Details.MarketSourceCode',
                'data.Details.NettTotal',
                'data.Details.TaxTotal',
                'data.Details.GrossTotal',
                'data.Details.SourceBookingType',
                # set when a charge stands for an original room charge it was moved or adjusted from
                'data.Details.SourceTransId',
                # which room pick of the booking the charge sits on - a group's master is one
                'data.Details.RoomPickId',
                # AUTO marks the night audit's own postings - their time is the audit close
                'data.Details.OperatorCode',
                'data.Details.RevenueType.Description',
                'data.Details.SentToEventGrid'
                ]
        
        # Shortcuts to the two columns that the filters below test.
        entry_type = pc.field('data.Details.EntryType')
        status = pc.field('data.Details.Status')

        # Sales rows: 100 FolioCharge, 220 FolioAdjustment, 800 LedgerCredit, 700 LedgerDebit
        # unless status 1000 FolioChargePaidOff, and 50 DirectPost with status 50 (paid off).
        SALES_FILTER = (
                entry_type.isin([100, 220, 800]) |
                ((entry_type == 700) & (status != 1000)) |
                ((entry_type == 50)  & (status == 50))
            )
        
        # Payment rows: 200 FolioCredit, 300 FolioDepositAdvance, 310 FolioDepositRefund,
        # 800 LedgerCredit, and 50 DirectPost with status 0 Default (not yet paid off).
        PAYMENTS_FILTER = (
                entry_type.isin([200, 300, 310, 800]) |
                ((entry_type == 50)  & (status == 0))
            )
        
        # Keep a row if it is a sale or a payment. Both reports read the same table.
        COMBINED_FILTER = SALES_FILTER | PAYMENTS_FILTER

        # Read the stream with the row filter and column list applied.
        return self._read_parquet(groupId, siteId, "fintransactions", COMBINED_FILTER, NEEDED_COLS)
    
    # Status codes that take a room out of availability (AffectsAvailability is True).
    def statuscodes(self, groupId: str, siteId: str):
        # Status id, short code and the availability flag.
        NEEDED_COLS = [
            'data.Details.StatusCodeId',
            'data.Details.Code',
            'data.Details.AffectsAvailability'
                ]

        # Read all status codes, then keep only the ones that use up a room.
        df = self._read_parquet(groupId, siteId, "statuscodes", cols=NEEDED_COLS)
        df = df[df['data.Details.AffectsAvailability'] == True]

        # Give back the filtered status codes.
        return df

    def status_names(self, groupId: str, siteId: str):
        # Every status the hotel names, cancelled included; the numbers differ between hotels
        NEEDED_COLS = ['data.Details.StatusCodeId', 'data.Details.Description']
        # No row filter here: all statuses are kept.
        return self._read_parquet(groupId, siteId, "statuscodes", cols=NEEDED_COLS)
    
    # Room picks: one row per room booked on a reservation, with its rate lines.
    def roompicks(self, groupId: str, siteId: str):
        # Event envelope (time, type) plus the booking and room-pick fields the transform uses.
        NEEDED_COLS = [
            'time', 
            'type',
            'data.SiteId', 
            'data.EntityId', 
            'data.Reference',
            'data.RoomPick.RoomBlockRef',
            'data.RoomPick.CreationDate',
            'data.RoomPick.BookingType',
            'data.RoomPick.StatusCode',
            'data.RoomPick.MediaSource',
            'data.RoomPick.RateLines',
            # Needed to spot picks a cancellation wrote: the cancelled pick carries a stamp,
            # the rooms it restated do not. See Transform._drop_cancel_echo.
            'data.RoomPick.CancellationDateUtc',
            # for the reservation report only
            'data.RoomPick.SourceName',
            'data.RoomPick.AgentName',
                ]

        # Read the room picks with only these columns.
        return self._read_parquet(groupId, siteId, "roompicks", cols=NEEDED_COLS)

    # Block days: rooms held for a group block (allotment) on each night, and their revenue.
    def blockdays(self, groupId: str, siteId: str):
        # Columns to keep. Id is the block day, AllotmentRef the block, ForDate the night.
        NEEDED_COLS = [
            'EventType',   # needed to spot BlockDayDeleted - its payload is otherwise all null
            'Id',
            'Time',
            '_Time',       # envelope of the push, so a whole-block restatement can be spotted
            'AllotmentRef',
            'SiteId',
            'ForDate',
            'RemainingRooms',
            'Revenues',
            # a delete carries no payload, so which line it ended is read off the Updated
            # events - the pair below is what identifies one room type's line in a block
            'RoomType.RoomTypeCode',
            'RoomType.NumberOfAdults',
                ]

        # Read the block days with only these columns.
        return self._read_parquet(groupId, siteId, "blockdays", cols=NEEDED_COLS)

    def blockday_uploads(self, groupId: str, siteId: str):
        """The block days the PMS loaded in one bulk upload - same columns as blockdays."""
        # Same column list as blockdays, so the two tables can be stacked.
        NEEDED_COLS = [
            'EventType', 'Id', 'Time', '_Time', 'AllotmentRef', 'SiteId', 'ForDate',
            'RemainingRooms', 'Revenues', 'RoomType.RoomTypeCode', 'RoomType.NumberOfAdults',
                ]

        # Read the one-off upload folder 'blockdayuploads'.
        return self._read_parquet(groupId, siteId, "blockdayuploads", cols=NEEDED_COLS)

    def allotment_snapshot(self, groupId: str, siteId: str):
        """Every block header as it stands now - its cancel time is the one the history can lose."""
        # Block reference, status, cancel time and the codes that classify the block.
        NEEDED_COLS = [
            'AllotmentRef', 'Status', 'CancelTimeStampUTC', 'PackageCode', 'SourceCode', 'MediaCode',
                ]

        # Read the current block headers from 'allotmentsnapshot'.
        return self._read_parquet(groupId, siteId, "allotmentsnapshot", cols=NEEDED_COLS)

    # Allotments: the history of each group block header.
    def allotments(self, groupId: str, siteId: str):
        # Block reference, status, codes and event Time.
        NEEDED_COLS = [
            'SiteId',
            'AllotmentRef',
            'Status',
            # 'CancelTimeStampUTC',
            'PackageCode',
            'SourceCode',
            'MediaCode',
            'Time',
            # for the reservation report only
            'Description',
            'CreatedTimeStampUTC',
            'CancelTimeStampUTC',
            'DateArrive',
            'DateDepart',
                ]

        # Read the block header history with only these columns.
        return self._read_parquet(groupId, siteId, "allotments", cols=NEEDED_COLS)
   
    # Rooms: count of sellable bedrooms per room type (GroupCode).
    def rooms(self, groupId: str, siteId: str):
        # Site, room type, room id, RFlag and RoomClass.
        NEEDED_COLS = [
            'data.Details.SiteId',
            'data.Details.GroupCode',
            'data.Details.Id',
            'data.Details.RFlag',
            'data.Details.RoomClass'
                ]

        # Read the room list.
        df = self._read_parquet(groupId, siteId, "rooms", cols=NEEDED_COLS)
        # Function rooms (bars, meeting rooms) share GroupCode BEDROOMS; only RoomClass marks them.
        # Keep rooms where RFlag is False and RoomClass is 'ric_NormalBedroom'.
        df = df[(df['data.Details.RFlag']==False) & (df['data.Details.RoomClass']=='ric_NormalBedroom')]
        # Count distinct room ids per site and room type. The result column is total_stock.
        grouped = (df
                   .groupby(['data.Details.SiteId', 'data.Details.GroupCode'], as_index=False)
                   .agg(total_stock=('data.Details.Id', 'nunique'))
        )

        # Give back the stock table, not the raw room list.
        return grouped
    
    # Maintenance windows: rooms out of service between a start and end date.
    def maintenance(self, groupId: str, siteId: str):
        # Event type and time, the room id, the window dates and the action text.
        NEEDED_COLS = [
            'eventType',
            'eventTime',
            'data.Details.EntityId',
            'data.Details.SiteId',
            'data.Details.RoomID',
            'data.Details.StartDate',
            'data.Details.EndDate',
            'data.Details.ActionDescription'
                ]
        
        # Read the maintenance windows with only these columns.
        return self._read_parquet(groupId, siteId, "maintenancewindows", cols=NEEDED_COLS)          

    # ── Orchestration ─────────────────────────────────────────────

    def _streams(self, key: str) -> dict:
        """Output name -> (raw folder, clean method) for one site."""
        # Each entry: output name -> (raw folder name, method that cleans it).
        return {
            f"{key}_fintrans":    ("fintransactions", self.fintransactions),
            f"{key}_statuscodes": ("statuscodes",     self.statuscodes),
            f"{key}_statusnames": ("statuscodes",     self.status_names),
            f"{key}_roompicks":   ("roompicks",       self.roompicks),
            f"{key}_blockdays":   ("blockdays",       self.blockdays),
            f"{key}_blockdayuploads": ("blockdayuploads", self.blockday_uploads),
            f"{key}_allotments":  ("allotments",      self.allotments),
            f"{key}_allotmentsnapshot": ("allotmentsnapshot", self.allotment_snapshot),
            f"{key}_rooms":       ("rooms",           self.rooms),
            f"{key}_maintenance": ("maintenancewindows", self.maintenance),
        }

    # Clean every site and give back one dict of all cleaned tables.
    def all(self) -> dict:
        # Run one clean method with the stream name attached to logs and status records.
        def _tagged(stream, fn, groupid, siteid):
            with log_context(stream), etl_status.status_scope(stream=stream):
                return fn(groupid, siteid)

        # Clean all streams of one site in parallel. Return {output name: DataFrame}.
        def _clean_site(groupid, siteid):
            # Key used as the prefix of every output name for this site.
            key = f"{groupid}_{siteid}"
            logger.info("Cleaning site")
            # Get the output-name to (stream, method) map for this site.
            streams = self._streams(key)
            # Collect the cleaned tables here.
            results = {}
            # Run up to 10 stream reads at the same time.
            with ContextThreadPoolExecutor(max_workers=10) as executor:
                # Start one task per stream. Map each task back to its output name.
                futures = {
                    executor.submit(_tagged, stream, fn, groupid, siteid): name
                    for name, (stream, fn) in streams.items()
                }
                # Store each result as it finishes. result() raises any task error.
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            # Give back all tables for this site.
            return results

        # Tag every status record below with step 'clean'.
        with etl_status.status_scope(step="clean"):
            # Loop over each site. Extra fields after the two ids are ignored.
            for groupid, siteid, *_ in self.group_ids:
                # Label 'group/site' that goes on each log line for this site.
                label = f"{groupid}/{siteid}"
                with log_context(label), etl_status.status_scope(group_id=groupid, site_id=siteid):
                    # Add this site's tables to the overall output.
                    try:
                        self.cleaned_df.update(_clean_site(groupid, siteid))
                    # A required stream is missing: log it and skip the whole site.
                    except etl_status.MissingStreamError as exc:
                        # Scoped to the stream, or the Admin tab's filters hide the row.
                        with etl_status.status_scope(stream=exc.stream):
                            logger.error(f"Skipping site: {exc}")
                        # Remember the skipped site.
                        self.skipped_sites.append((groupid, siteid))
                    # Any other error, for example a failed read: skip only this site.
                    except Exception as exc:
                        # A 503 on one hotel's parquet used to abort the other 24. Never
                        # transform partial data - drop this hotel, keep the rest.
                        logger.error(f"Skipping site after an unrecoverable read: {exc}")
                        # Remember the skipped site.
                        self.skipped_sites.append((groupid, siteid))

        # Give back the cleaned tables for all sites that worked.
        return self.cleaned_df
