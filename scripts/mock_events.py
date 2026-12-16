"""Turns the simulated bookings into the raw events the fake PMS API serves.
Each stream is written as one gzipped NDJSON file per UTC day, like the real event log."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from services import mock_api

LOCAL_TZ = "Europe/London"   # the transform reads audit times in this zone

# StatusCodeId, Code, Description, AffectsAvailability. 103 and 104 mean "arrived".
STATUS_CODES = [
    (1, "PROV", "Provisional", True),
    (100, "CONF", "Confirmed", True),
    (103, "RES", "Resident", True),
    (104, "CHKO", "Checked Out", True),
    (105, "CAN", "Cancelled", False),
    (106, "NOSH", "No Show", False),
    (9001, "GPRV", "Group Provisional", True),
    (9003, "GCAN", "Group Cancelled", False),
    (9004, "GCNF", "Group Confirmed", True),
]
STATUS_ID = {code: sid for sid, code, _, _ in STATUS_CODES}


# ── Time helpers ────────────────────────────────────────────────────────────
def to_utc(local: pd.Series) -> pd.Series:
    """Hotel wall-clock times to naive UTC."""
    s = pd.to_datetime(pd.Series(local))
    winter = np.zeros(len(s), dtype=bool)   # an hour that happens twice reads as the later one
    return (s.dt.tz_localize(LOCAL_TZ, nonexistent="shift_forward", ambiguous=winter)
            .dt.tz_convert("UTC").dt.tz_localize(None))


def iso(ts) -> str | None:
    """UTC time as the API writes it, e.g. 2026-12-01T15:04:05.120Z."""
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def day_iso(ts) -> str | None:
    """A calendar date as the API writes it, e.g. 2026-12-01T00:00:00."""
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%dT00:00:00")


class EventWriter:
    """Collects events per stream and UTC day, then writes one gzip file per day."""

    def __init__(self, group_id: str, site_id: str, until: pd.Timestamp):
        self.group_id, self.site_id = group_id, site_id
        self.until = until            # nothing after this UTC time exists yet
        self.counter = 0

    def next_id(self) -> str:
        self.counter += 1
        return f"{self.site_id.lower()}-{self.counter:010d}"

    def write_log(self, stream: str, events: list, times: list) -> int:
        """events and times line up; times are naive UTC. Returns the day files written."""
        if not events:
            return 0
        frame = pd.DataFrame({"t": pd.to_datetime(times), "e": events})
        frame = frame[frame["t"] <= self.until].sort_values("t", kind="stable")
        days = 0
        for day, part in frame.groupby(frame["t"].dt.normalize()):
            path = mock_api.log_path(self.group_id, self.site_id, stream, day.date())
            path.parent.mkdir(parents=True, exist_ok=True)
            body = "\n".join(json.dumps(e, separators=(",", ":")) for e in part["e"]) + "\n"
            path.write_bytes(gzip.compress(body.encode("utf-8"), compresslevel=6, mtime=0))
            days += 1
        return days

    def write_snapshot(self, stream: str, events: list) -> None:
        path = mock_api.snapshot_path(self.group_id, self.site_id, stream)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(json.dumps(e, separators=(",", ":")) for e in events) + "\n"
        path.write_bytes(gzip.compress(body.encode("utf-8"), compresslevel=6, mtime=0))

    def envelope(self, event_type: str, when, details: dict) -> dict:
        """The wrapper most streams share: details sit under data.Details."""
        eid, stamp = self.next_id(), iso(when)
        return {"id": eid, "subject": f"{self.site_id}/{event_type}", "eventType": event_type,
                "eventTime": stamp, "_Time": stamp,
                "data": {"EventId": eid, "EventType": event_type, "Timestamp": stamp,
                         "Details": details}}


# ── Snapshots ───────────────────────────────────────────────────────────────
def status_codes(w: EventWriter, when) -> None:
    w.write_snapshot("statuscodes", [
        w.envelope("StatusCodeUpdated", when, {
            "SiteId": w.site_id, "StatusCodeId": sid, "Code": code,
            "Description": desc, "AffectsAvailability": affects})
        for sid, code, desc, affects in STATUS_CODES])


def rooms(w: EventWriter, site: dict, when) -> None:
    """Every bedroom, plus meeting rooms the clean step must leave out."""
    events, types = [], ["DBL", "TWN", "KNG", "STE"]
    for n in range(1, site["rooms"] + 1):
        floor, number = divmod(n - 1, 20)
        events.append(w.envelope("RoomUpdated", when, {
            "SiteId": w.site_id, "Id": 1000 + n, "RoomNumber": f"{floor + 1}{number + 1:02d}",
            "GroupCode": "BEDROOMS", "RoomTypeCode": types[n % len(types)],
            "RFlag": False, "RoomClass": "ric_NormalBedroom"}))
    for n, name in enumerate(["Boardroom", "Garden Suite"], start=1):
        events.append(w.envelope("RoomUpdated", when, {
            "SiteId": w.site_id, "Id": 9000 + n, "RoomNumber": name, "GroupCode": "FUNCTION",
            "RoomTypeCode": "MTG", "RFlag": False, "RoomClass": "ric_FunctionRoom"}))
    w.write_snapshot("rooms", events)


# ── Room picks ──────────────────────────────────────────────────────────────
def _rate_line(p, vat: float) -> dict:
    nights = int(p.nights)
    accom = round(float(p.rate) * nights, 2)
    revenue = [{"RevenueTypeLongDescription": "Accommodation", "RevenueTypeGroup": "Accommodation",
                "AnalysisCode": "RM100", "AmountBeforeTax": accom,
                "AmountAfterTax": round(accom * (1 + vat), 2)}]
    if p.breakfast > 0:
        food = round(float(p.breakfast) * nights, 2)
        revenue.append({"RevenueTypeLongDescription": "Food", "RevenueTypeGroup": "FoodAndDrink",
                        "AnalysisCode": "FB100", "AmountBeforeTax": food,
                        "AmountAfterTax": round(food * (1 + vat), 2)})
    adults = min(int(p.guests), 2)
    return {"From": day_iso(p.arrival), "To": day_iso(p.departure), "RatePlanCode": p.rate_plan,
            "RoomTypeCode": p.room_type, "MarketSegment": p.code,
            "Guests": {"Adults": adults, "Children": int(p.guests) - adults, "Infants": 0},
            "Revenue": revenue}


def roompicks(w: EventWriter, picks: pd.DataFrame, vat: float) -> int:
    """Created -> (cancelled | resident -> checked out | no-show), one event per change."""
    events, times = [], []
    for p in picks.itertuples(index=False):
        line = _rate_line(p, vat)
        steps = [("RoomPickCreated", p.created_ts, "CONF")]
        if pd.notna(p.cancel_ts):
            steps.append(("RoomPickUpdated", p.cancel_ts, "CAN"))
        elif pd.notna(p.noshow_ts):
            steps.append(("RoomPickUpdated", p.noshow_ts, "NOSH"))
        else:
            if pd.notna(p.checkin_ts):
                steps.append(("RoomPickUpdated", p.checkin_ts, "RES"))
            if pd.notna(p.checkout_ts):
                steps.append(("RoomPickUpdated", p.checkout_ts, "CHKO"))
        for kind, when, code in steps:
            stamp = iso(when)
            events.append({
                "id": w.next_id(), "subject": f"roompicks/{w.site_id}/{p.pick_id}", "type": kind,
                "time": stamp, "_Time": stamp,
                "data": {"SiteId": w.site_id, "EntityId": p.pick_id, "Reference": p.book_ref,
                         "CreationDate": iso(p.created_ts),
                         "RoomPick": {
                             "RoomPickId": int(p.room), "BookingType": "Bedroom",
                             "StatusId": STATUS_ID[code], "StatusCode": code,
                             "RoomBlockRef": p.block_ref or None, "CreationDate": iso(p.created_ts),
                             "MediaSource": p.media, "SourceName": p.source_name or None,
                             "AgentName": p.agent_name or None,
                             "CancellationDateUtc": stamp if code == "CAN" else None,
                             "RateLines": [line]}}})
            times.append(when)
    return w.write_log("roompicks", events, times)


# ── Group blocks ────────────────────────────────────────────────────────────
def _header(w: EventWriter, b, when, status: int, cancel=None) -> dict:
    stamp = iso(when)
    return {"EventType": "AllotmentUpdated", "Time": stamp, "_Time": stamp,
            "SiteId": w.site_id, "AllotmentRef": b.block_ref, "Status": status,
            "PackageCode": b.rate_plan, "SourceCode": b.code, "MediaCode": "GROUP",
            "Description": b.group_name, "CreatedTimeStampUTC": iso(b.created_ts),
            "CancelTimeStampUTC": iso(cancel), "DateArrive": day_iso(b.arrival),
            "DateDepart": day_iso(b.departure)}


def _block_days(w: EventWriter, b, when, rooms_held: int, kind="BlockDayUpdated") -> list:
    stamp = iso(when)
    return [{"EventType": kind, "Id": int(b.block_no) * 100 + i, "Time": stamp, "_Time": stamp,
             "AllotmentRef": b.block_ref, "SiteId": w.site_id,
             "ForDate": day_iso(b.arrival + pd.Timedelta(days=i)), "RemainingRooms": rooms_held,
             "RoomType": {"RoomTypeCode": "DBL", "NumberOfAdults": 2},
             "Revenues": [{"RevenueType": "Accommodation", "RevenueGroupType": "Accommodation",
                           "Nett": round(float(b.rate) * rooms_held, 2)}]}
            for i in range(int(b.nights))]


def blocks(w: EventWriter, blocks_df: pd.DataFrame, now, checkpoint) -> tuple:
    """Header and block-day history, plus the two snapshots built from them."""
    headers, header_t, days, days_t = [], [], [], []
    latest, upload = {}, []
    for b in blocks_df.itertuples(index=False):
        first = 9001 if b.provisional else 9004
        trail = [(b.created_ts, first, None)]
        if b.provisional and pd.notna(b.confirm_ts):
            trail.append((b.confirm_ts, 9004, None))
        if pd.notna(b.cancel_ts):
            trail.append((b.cancel_ts, 9003, b.cancel_ts))
        for when, status, cancel in trail:
            if when <= now:
                headers.append(_header(w, b, when, status, cancel))
                header_t.append(when)
                latest[b.block_ref] = headers[-1]
        if b.created_ts <= now:
            # Whole block held at creation; the rooming list turns it into room picks.
            for e in _block_days(w, b, b.created_ts, int(b.size)):
                days.append(e)
                days_t.append(b.created_ts)
        if pd.notna(b.rooming_ts) and b.rooming_ts <= now:
            for e in _block_days(w, b, b.rooming_ts, 0):
                days.append(e)
                days_t.append(b.rooming_ts)
        # A one-off bulk upload re-sent every block that was live at the checkpoint.
        live_then = (b.created_ts <= checkpoint
                     and (pd.isna(b.cancel_ts) or b.cancel_ts > checkpoint)
                     and (pd.isna(b.rooming_ts) or b.rooming_ts > checkpoint)
                     and b.arrival > checkpoint)
        if live_then:
            upload += _block_days(w, b, checkpoint, int(b.size), kind="BlockDayUpload")
    n = w.write_log("allotments", headers, header_t) + w.write_log("blockdays", days, days_t)
    w.write_snapshot("allotments", list(latest.values()))
    if upload:       # no live block at the checkpoint: the hotel never had an upload
        w.write_snapshot("blockdays", upload)
    return n


# ── Maintenance ─────────────────────────────────────────────────────────────
def maintenance(w: EventWriter, windows: pd.DataFrame) -> int:
    events = [w.envelope("RoomMaintenanceCreated", m.created_ts, {
        "EntityId": int(m.entity), "SiteId": w.site_id, "RoomID": int(m.room_id),
        "StartDate": day_iso(m.start), "EndDate": day_iso(m.end),
        "ActionDescription": m.action}) for m in windows.itertuples(index=False)]
    return w.write_log("maintenancewindows", events, list(windows["created_ts"]))


# ── Financial transactions ──────────────────────────────────────────────────
FIN_COLUMNS = ["t", "night", "entry", "item", "anal", "desc", "plan", "ref", "pay",
               "segment", "net", "tax", "source_type", "pick", "operator", "revenue_type"]


def fintransactions(w: EventWriter, postings: pd.DataFrame) -> int:
    """postings uses FIN_COLUMNS; TransIds follow posting order, as in the PMS."""
    postings = postings.sort_values("t", kind="stable").reset_index(drop=True)
    events = []
    for trans_id, p in enumerate(postings.itertuples(index=False), start=500001):
        net, tax = round(float(p.net), 2), round(float(p.tax), 2)
        details = {
            "EntityId": str(trans_id), "SiteId": w.site_id, "TransId": trans_id,
            "AttributableDate": day_iso(p.night), "EntryType": int(p.entry),
            "ItemType": int(p.item), "AnalCode": p.anal or None, "Description": p.desc,
            "PackageCode": p.plan or None, "BookRef": p.ref or None, "PaymentCode": p.pay or None,
            "Status": 0, "MarketSourceCode": p.segment or None, "NettTotal": net,
            "TaxTotal": tax, "GrossTotal": round(net + tax, 2),
            "SourceBookingType": p.source_type or None, "SourceTransId": 0,
            "RoomPickId": int(p.pick) if p.pick else None, "OperatorCode": p.operator,
            "RevenueType": {"Description": p.revenue_type or None}, "SentToEventGrid": True}
        events.append(w.envelope("FinancialTransactionCreated", p.t, details))
    return w.write_log("fintransactions", events, list(postings["t"]))


def postings_frame(rows: list) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=FIN_COLUMNS)
    return frame[np.abs(frame["net"].astype(float)) + np.abs(frame["tax"].astype(float)) > 0]


def clear_store() -> None:
    root = Path(mock_api.store_root())
    if root.exists():
        import shutil
        shutil.rmtree(root)
