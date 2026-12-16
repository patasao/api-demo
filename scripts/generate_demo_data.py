"""Builds demo_data/ from a seeded simulation of three fictional hotels: the reference CSVs
the dashboard reads, and the raw events the mock PMS API serves to the pipeline."""

import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from scripts import mock_events as ev  # noqa: E402

OUT = config.DATA_DIR
LATEST = config.as_of_date.date()
TS_LATEST = pd.Timestamp(LATEST)
SEED = 20261208
rng = np.random.default_rng(SEED)

# The pipeline runs at 04:00 on DEMO_TODAY, so the API holds nothing after that.
NOW = ev.to_utc(pd.Series([pd.Timestamp(config.DEMO_TODAY) + pd.Timedelta(hours=4)]))[0]
HISTORY_FROM = date(2024, 7, 1)       # first day of the event log
ARRIVAL_FROM = date(2024, 12, 15)
ARRIVAL_TO = date(2027, 12, 31)
UPLOAD_CHECKPOINT = pd.Timestamp("2025-06-02 10:00")   # the one-off bulk block upload (UTC)

SITES = [
    # site_id, name, country, fy start, rooms, base ADR, base occupancy, service charge
    dict(site="FSRIVER", name="Fablestay Riverside", country="UK", fy=4, rooms=72,
         adr=118.0, occ=0.78, svc=0.0, spa=False, groups=True),
    dict(site="FSOLDTWN", name="Fablestay Old Town", country="UK", fy=4, rooms=48,
         adr=104.0, occ=0.82, svc=0.0, spa=False, groups=False),
    dict(site="FSBEACH", name="Fablestay Beach Resort", country="TH", fy=1, rooms=90,
         adr=3400.0, occ=0.70, svc=0.10, spa=True, groups=True),
]
GROUP = "FSH"
VAT = {"UK": (0.20, 0.20), "TH": (0.07, 0.07)}

# ms_dor, raw codes, rate plans, share, mean lead days, cancel rate, rate factor, group
SEGMENTS = [
    ("OTA", ["OTAC", "OTA"], ["OTA-RO", "OTA-BB"], 0.36, 24, 0.24, 1.00, False),
    ("DIRECT", ["DIRECT", "DIRECTNC"], ["BAR-RO", "BAR-BB"], 0.21, 16, 0.12, 1.06, False),
    ("CORPORATE", ["CORPORATE", "CORPORATEC"], ["CORP-BB"], 0.14, 9, 0.10, 0.92, False),
    ("CRO", ["CRO"], ["CRO-BB"], 0.08, 20, 0.15, 1.00, False),
    ("LEISURE", ["LEISURE"], ["PKG-DBB"], 0.07, 45, 0.10, 1.15, False),
    ("TOURS", ["TOURSNC"], ["TOUR-DBB"], 0.09, 150, 0.15, 0.74, True),
    ("MICE", ["MICE"], ["MICE-BB"], 0.04, 70, 0.10, 0.90, True),
    ("COMP", ["COMP"], ["COMP"], 0.006, 5, 0.0, 0.0, False),
    ("HOUSEUSE", ["HOUSEUSE"], ["HOUSE"], 0.004, 2, 0.0, 0.0, False),
]
NON_SELLING = {"COMP", "HOUSEUSE"}
MEDIA = {"OTA": "OTA", "DIRECT": "WEB", "CORPORATE": "EMAIL", "CRO": "CRO", "LEISURE": "WEB",
         "TOURS": "GROUP", "MICE": "GROUP", "COMP": "HOTEL", "HOUSEUSE": "HOTEL"}
SEASON = {1: 0.72, 2: 0.80, 3: 0.88, 4: 0.95, 5: 1.0, 6: 1.08, 7: 1.12, 8: 1.12,
          9: 1.02, 10: 0.97, 11: 0.88, 12: 0.92}
BEACH_SEASON = {1: 1.12, 2: 1.12, 3: 1.05, 4: 1.0, 5: 0.80, 6: 0.78, 7: 0.85, 8: 0.86,
                9: 0.72, 10: 0.82, 11: 1.02, 12: 1.15}
DOW = [0.95, 1.02, 1.04, 1.02, 1.05, 1.10, 0.82]

OTA_CHANNELS = ["StayFinder", "Skyroute Travel", "BedBazaar", "TripNest"]
COMPANIES = ["Acme Engineering Ltd", "Brightline Consulting", "Northwind Logistics",
             "Pembury Health Trust", "Kestrel Software", "Orchard Legal LLP"]
TOUR_GROUPS = ["Bluebell Coach Holidays", "Heritage Rail Tours", "Silverline Travel Club",
               "Golden Years Getaways", "Meadow Walking Breaks", "Lakeside Choir Tour"]
MICE_GROUPS = ["Annual Sales Kick-off", "Regional Medical Forum", "Tech Partner Summit",
               "Charity Gala Dinner", "Wedding Party - Harper", "Leadership Offsite"]
ROOM_TYPES = ["DBL", "TWN", "KNG", "STE"]


def season(site: dict, d: date) -> float:
    return (BEACH_SEASON if site["country"] == "TH" else SEASON)[d.month]


def nightly_rate(site: dict, factor: float, d: date) -> float:
    if factor == 0:
        return 0.0
    base = site["adr"] * factor * (0.85 + 0.25 * season(site, d)) * (0.94 + 0.08 * DOW[d.weekday()])
    trend = 1.0 + 0.04 * ((d - date(2025, 1, 1)).days / 365)
    return round(base * trend * rng.uniform(0.93, 1.07), 2)


def _created(arrival: date, lead_mean: float) -> date:
    lead = int(min(rng.exponential(lead_mean), 400))
    return max(arrival - timedelta(days=lead), HISTORY_FROM)


def _cancel(created: date, arrival: date, rate: float):
    if rng.random() >= rate or (arrival - created).days < 1:
        return None
    return created + timedelta(days=int(rng.integers(0, (arrival - created).days)))


def _segment(ms: str):
    return next(s for s in SEGMENTS if s[0] == ms)


# ── Booking simulation ──────────────────────────────────────────────────────
def simulate_picks(site: dict) -> pd.DataFrame:
    """One row per individual room pick: a room, its stay, how it was booked."""
    rows, ref = [], 10000
    for d in pd.date_range(ARRIVAL_FROM, ARRIVAL_TO).date:
        target = site["rooms"] * site["occ"] * season(site, d) * DOW[d.weekday()]
        for ms, codes, plans, share, lead, cxl, factor, is_group in SEGMENTS:
            if is_group:
                continue
            los = 2.3 if ms in ("LEISURE", "OTA") else 1.8
            gross = target * share / los / (1 - cxl)
            if ms == "CORPORATE" and d.weekday() >= 4:
                gross *= 0.35
            for _ in range(rng.poisson(gross)):
                ref += 1
                nights = int(min(1 + rng.poisson(los - 1), 10))
                n_rooms = 1 if rng.random() < 0.88 else 2
                created = _created(d, lead)
                cancel = _cancel(created, d, cxl)
                plan = plans[int(rng.integers(len(plans)))]
                rate = nightly_rate(site, factor, d)
                noshow = cancel is None and ms not in NON_SELLING and rng.random() < 0.012
                code = codes[int(rng.integers(len(codes)))]
                for room in range(1, n_rooms + 1):
                    rows.append(dict(book_ref=f"FS{ref:06d}", room=room, block_ref="",
                                     group_name="", ms_dor=ms, code=code, rate_plan=plan,
                                     created=created, cancel=cancel, arrival=d,
                                     nights=nights, rate=rate, noshow=noshow,
                                     guests=int(rng.choice([1, 2, 2, 2, 3]))))
    picks = pd.DataFrame(rows)
    for c in ("created", "cancel", "arrival"):
        picks[c] = pd.to_datetime(picks[c])
    picks = picks[picks["created"] <= TS_LATEST].reset_index(drop=True)
    return _fit_capacity(site, picks), ref


def simulate_blocks(site: dict, ref: int) -> tuple:
    """Group blocks and the picks their rooming lists turned into."""
    if not site["groups"]:
        return pd.DataFrame(), pd.DataFrame()
    blocks, picks, block_no = [], [], 100
    for month in pd.date_range(ARRIVAL_FROM, ARRIVAL_TO, freq="MS").date:
        for ms, names, per_month in (("TOURS", TOUR_GROUPS, 5), ("MICE", MICE_GROUPS, 2)):
            _, codes, plans, _, lead, cxl, factor, _ = _segment(ms)
            for _ in range(rng.poisson(per_month * site["rooms"] / 96)):
                block_no += 1
                arrival = month + timedelta(days=int(rng.integers(0, 27)))
                nights = int(rng.integers(2, 5)) if ms == "TOURS" else int(rng.integers(1, 4))
                created = _created(arrival, lead)
                rooming = max(arrival - timedelta(days=10), min(created + timedelta(days=1), arrival))
                cancel = _cancel(created, arrival, cxl)
                if cancel is not None and cancel >= rooming:
                    cancel = None      # groups here only cancel before the rooming list
                provisional = rng.random() < 0.25
                confirm = None
                if provisional:
                    confirm = min(created + timedelta(days=int(rng.integers(5, 40))),
                                  rooming - timedelta(days=1))
                    if confirm <= created or (cancel is not None and confirm >= cancel):
                        confirm = None
                blocks.append(dict(
                    block_no=block_no, block_ref=f"GB{block_no:05d}", ms_dor=ms,
                    group_name=names[int(rng.integers(len(names)))], code=codes[0],
                    rate_plan=plans[0], created=created, cancel=cancel, confirm=confirm,
                    rooming=rooming, provisional=provisional, arrival=arrival, nights=nights,
                    size=int(rng.integers(6, max(8, site["rooms"] // 5))),
                    rate=nightly_rate(site, factor, arrival)))
    blocks = pd.DataFrame(blocks)
    for c in ("created", "cancel", "confirm", "rooming", "arrival"):
        blocks[c] = pd.to_datetime(blocks[c])
    blocks = blocks[blocks["created"] <= TS_LATEST].reset_index(drop=True)
    blocks["departure"] = blocks["arrival"] + pd.to_timedelta(blocks["nights"], unit="D")
    for b in blocks.itertuples(index=False):
        if pd.notna(b.cancel) or b.rooming > TS_LATEST:
            continue
        ref += 1
        wash = int(rng.integers(0, max(1, b.size // 5)))
        for room in range(1, b.size - wash + 1):
            picks.append(dict(book_ref=f"FS{ref:06d}", room=room, block_ref=b.block_ref,
                              group_name=b.group_name, ms_dor=b.ms_dor, code=b.code,
                              rate_plan=b.rate_plan, created=b.rooming, cancel=pd.NaT,
                              arrival=b.arrival, nights=b.nights, rate=b.rate, noshow=False,
                              guests=2))
    return blocks, pd.DataFrame(picks)


def _nights(picks: pd.DataFrame) -> pd.DataFrame:
    """Every pick exploded to one row per night it holds."""
    rep = picks.loc[picks.index.repeat(picks["nights"])].copy()
    rep["stay_date"] = rep["arrival"] + pd.to_timedelta(rep.groupby(level=0).cumcount(), unit="D")
    rep["pick"] = rep.index
    return rep.reset_index(drop=True)


def _fit_capacity(site: dict, picks: pd.DataFrame) -> pd.DataFrame:
    """Drops random live picks on any night that would sell more rooms than exist."""
    limit = int(site["rooms"] * 0.97)   # leaves room for group blocks
    for _ in range(6):
        nights = _nights(picks)
        live = nights[nights["cancel"].isna()]
        load = live.groupby("stay_date").size()
        over = load[load > limit]
        if over.empty:
            break
        drop = set()
        for day, count in over.items():
            candidates = live[live["stay_date"] == day]["pick"]
            extra = int(count - limit)
            drop.update(rng.choice(candidates.unique(), size=min(extra, candidates.nunique()),
                                   replace=False))
        picks = picks.drop(index=list(drop)).reset_index(drop=True)
    return picks


def _num(ref: str) -> int:
    """A stable number from a booking reference; Python's hash() changes every run."""
    return int(ref[2:])


def _clock(days: pd.Series, lo: float, hi: float) -> pd.Series:
    """A random hotel wall-clock time between lo and hi hours on each day, as UTC."""
    hours = rng.uniform(lo, hi, len(days))
    return ev.to_utc(pd.to_datetime(days).reset_index(drop=True)
                     + pd.to_timedelta(hours, unit="h"))


def with_lifecycle(site: dict, picks: pd.DataFrame) -> pd.DataFrame:
    """Adds the times of each status change, and the fields the API sends."""
    p = picks.reset_index(drop=True).copy()
    p["pick_id"] = p["book_ref"] + "/" + p["room"].astype(str)
    p["departure"] = p["arrival"] + pd.to_timedelta(p["nights"], unit="D")
    p["created_ts"] = _clock(p["created"], 8, 21)
    # Rooms of one booking are made together.
    p["created_ts"] = p.groupby("book_ref")["created_ts"].transform("min")
    group = p["block_ref"] != ""
    p.loc[group, "created_ts"] = _clock(p.loc[group, "created"], 11, 11.01).to_numpy()
    p["cancel"] = pd.to_datetime(p["cancel"])
    cancel_ts = _clock(p["cancel"].fillna(p["created"]), 8, 21)
    cancel_ts = cancel_ts.where(cancel_ts > p["created_ts"],
                                p["created_ts"] + pd.Timedelta(hours=2))
    p["cancel_ts"] = cancel_ts.where(p["cancel"].notna() & (cancel_ts <= NOW))
    live = p["cancel_ts"].isna()
    p["noshow"] = p["noshow"] & live & (p["arrival"] <= TS_LATEST)
    p["noshow_ts"] = _clock(p["arrival"] + pd.Timedelta(days=1), 2.4, 2.6).where(p["noshow"])
    arrived = live & ~p["noshow"] & (p["arrival"] <= TS_LATEST)
    checkin = _clock(p["arrival"], 14, 20)
    checkin = checkin.where(checkin > p["created_ts"], p["created_ts"] + pd.Timedelta(minutes=30))
    p["checkin_ts"] = checkin.where(arrived)
    p["checkout_ts"] = _clock(p["departure"], 8, 11.5).where(arrived & (p["departure"] <= TS_LATEST))
    p["room_type"] = [ROOM_TYPES[(_num(b) + r) % len(ROOM_TYPES)]
                      for b, r in zip(p["book_ref"], p["room"])]
    p["media"] = p["ms_dor"].map(MEDIA)
    p["source_name"] = [OTA_CHANNELS[_num(b) % len(OTA_CHANNELS)] if ms == "OTA"
                        else "Hotel Website" if ms == "DIRECT"
                        else "Central Reservations" if ms == "CRO" else ""
                        for b, ms in zip(p["book_ref"], p["ms_dor"])]
    p["agent_name"] = [COMPANIES[_num(b) % len(COMPANIES)] if ms == "CORPORATE"
                       else g if ms in ("TOURS", "MICE") else ""
                       for b, ms, g in zip(p["book_ref"], p["ms_dor"], p["group_name"])]
    per = site["adr"] / 110.0
    has_bf = p["rate_plan"].str.contains("BB")      # BB and DBB plans include breakfast
    p["breakfast"] = np.where(has_bf, (8.5 * per * p["guests"]).round(2), 0.0)
    return p


def block_times(blocks: pd.DataFrame) -> pd.DataFrame:
    if blocks.empty:
        return blocks
    b = blocks.copy()
    b["created_ts"] = _clock(b["created"], 9, 17)
    b["confirm_ts"] = _clock(b["confirm"].fillna(b["created"]), 9, 17).where(b["confirm"].notna())
    b["cancel_ts"] = _clock(b["cancel"].fillna(b["created"]), 9, 17).where(b["cancel"].notna())
    b["rooming_ts"] = _clock(b["rooming"], 11, 11.01)
    b["rooming_ts"] = b["rooming_ts"].where(b["rooming_ts"] > b["created_ts"],
                                            b["created_ts"] + pd.Timedelta(hours=1))
    early = b["cancel_ts"].notna() & (b["cancel_ts"] <= b["created_ts"])
    b.loc[early, "cancel_ts"] = b.loc[early, "created_ts"] + pd.Timedelta(hours=3)
    return b


def maintenance_windows(site: dict) -> pd.DataFrame:
    """Rooms taken off sale: DFS (short repairs) most months, ROOS (longer works) rarely."""
    rows, entity = [], 1
    for month in pd.date_range("2024-12-01", "2027-03-01", freq="MS"):
        for action, per_month, length in (("DFS", 3, (1, 4)), ("ROOS", 0.3, (5, 15))):
            for _ in range(rng.poisson(per_month * site["rooms"] / 72)):
                start = month + pd.Timedelta(days=int(rng.integers(0, 27)))
                end = start + pd.Timedelta(days=int(rng.integers(*length)))
                rows.append(dict(entity=entity, room_id=1001 + int(rng.integers(site["rooms"])),
                                 start=start, end=end, action=action,
                                 created=start - pd.Timedelta(days=int(rng.integers(0, 14)))))
                entity += 1
    m = pd.DataFrame(rows)
    m["created_ts"] = _clock(m["created"], 9, 17)
    return m[m["created_ts"] <= NOW].reset_index(drop=True)


# ── Financial postings ──────────────────────────────────────────────────────
# code, section, major_segment, segment
EOD_LINES = [
    ("RM100", "Sales", "Room Revenues", "Rooms Charge"),
    ("RM110", "Sales", "Room Revenues", "Extra Bed"),
    ("RM200", "Sales", "Other Room Revenues", "Cancellation Charge"),
    ("RM210", "Sales", "Other Room Revenues", "Non-Arrival/No Show"),
    ("RM220", "Sales", "Other Room Revenues", "Misc. Room(s) Revenue"),
    ("FB100", "Sales", "Food Revenues", "Food (Breakfast)"),
    ("FB110", "Sales", "Food Revenues", "Food (Lunch)"),
    ("FB120", "Sales", "Food Revenues", "Food (Dinner)"),
    ("FB200", "Sales", "Beverage Revenues", "Beverage (Breakfast)"),
    ("FB210", "Sales", "Beverage Revenues", "Beverage (Lunch)"),
    ("FB220", "Sales", "Beverage Revenues", "Beverage (Dinner)"),
    ("FB300", "Sales", "Other F&B Revenues", "Room Service & Minibar"),
    ("FB310", "Sales", "Other F&B Revenues", "Other F&B Revenue"),
    ("FB320", "Sales", "Other F&B Revenues", "Room Hire"),
    ("MS100", "Sales", "Miscellaneous Revenues", "Laundry"),
    ("MS110", "Sales", "Miscellaneous Revenues", "Car Park"),
    ("BC100", "Sales", "Business Centre", "Equipment Rental"),
    ("OI100", "Sales", "Other Income", "Shop Rental"),
    ("OI110", "Sales", "Other Income", "Miscellaneous Others"),
    ("TP100", "Sales", "Tips & Service Charge", "Accrued Tips"),
    ("PY100", "PMS Payments", "Collections", "Credit Card"),
    ("PY110", "PMS Payments", "Collections", "Cash"),
    ("PY120", "PMS Payments", "Collections", "BACS"),
    ("PY130", "PMS Payments", "Collections", "City Ledger"),
]
SPA_LINES = [
    ("SP100", "Sales", "Spa Revenues", "Massage & Treatment"),
    ("SP110", "Sales", "Spa Revenues", "Spa Package"),
    ("SP120", "Sales", "Spa Revenues", "Spa Retail & Merchandise"),
]
SVC_LINES = [
    ("SC100", "Sales", "Tips & Service Charge", "Service Charge (Rooms)"),
    ("SC110", "Sales", "Tips & Service Charge", "Service Charge (Others)"),
]
# Outlet spend per in-house guest, in a 110-a-night currency; scaled to each hotel's ADR.
PER_GUEST = {"Food (Breakfast)": 2.0, "Food (Lunch)": 3.2, "Food (Dinner)": 9.0,
             "Beverage (Breakfast)": 0.8, "Beverage (Lunch)": 1.5,
             "Beverage (Dinner)": 5.5, "Room Service & Minibar": 1.4,
             "Other F&B Revenue": 0.9, "Laundry": 0.25, "Car Park": 1.6,
             "Equipment Rental": 0.3, "Shop Rental": 0.25, "Miscellaneous Others": 0.4,
             "Massage & Treatment": 6.0, "Spa Package": 3.0,
             "Spa Retail & Merchandise": 1.2, "Accrued Tips": 0.3}
REVENUE_TYPE = {"F": "Food", "S": "Spa", "M": "Other", "B": "Other", "O": "Other", "T": "Other"}


def eod_lines(site: dict) -> list:
    return EOD_LINES + (SPA_LINES if site["spa"] else []) + (SVC_LINES if site["svc"] else [])


def _audit_time(nights: pd.Series) -> pd.Series:
    """Night audit at about 03:02 the next morning; a few minutes for all its postings."""
    start = pd.to_datetime(nights).reset_index(drop=True) + pd.Timedelta(days=1, hours=3, minutes=2)
    return ev.to_utc(start + pd.to_timedelta(rng.uniform(0, 240, len(start)), unit="s"))


def postings(site: dict, picks: pd.DataFrame) -> pd.DataFrame:
    """Every financial posting: room charges, fees, outlet takings and payments."""
    vat_accom, vat_other = ev_vat = VAT[site["country"]]
    scale = site["adr"] / 110.0
    code_of = {seg: code for code, _, _, seg in eod_lines(site)}
    live = picks[picks["cancel_ts"].isna() & ~picks["noshow"]]
    nights = _nights(live)
    nights = nights[nights["stay_date"] <= TS_LATEST].reset_index(drop=True)
    rows = []

    # Room charges, posted by the night audit (operator AUTO).
    charged = nights[nights["rate"] > 0].reset_index(drop=True)
    for r, t in zip(charged.itertuples(index=False), _audit_time(charged["stay_date"])):
        rows.append((t, r.stay_date, 100, 100, "RM100", "Room Charge", r.rate_plan, r.book_ref,
                     "", r.code, r.rate, r.rate * vat_accom, "Bedroom", r.room, "AUTO",
                     "Accommodation"))

    # No-show fee the morning after arrival, and some late cancellation fees.
    for r in picks[picks["noshow"]].itertuples(index=False):
        rows.append((r.noshow_ts + pd.Timedelta(hours=7), r.arrival, 100, 0, "RM210",
                     "No Show Charge", r.rate_plan, r.book_ref, "", r.code, r.rate,
                     r.rate * vat_accom, "Bedroom", r.room, "FOH", "Other"))
    late = picks[picks["cancel_ts"].notna()
                 & ((picks["arrival"] - picks["cancel"]).dt.days <= 1) & (picks["rate"] > 0)]
    for r in late[rng.random(len(late)) < 0.5].itertuples(index=False):
        rows.append((r.cancel_ts + pd.Timedelta(minutes=5), r.cancel, 100, 0, "RM200",
                     "Cancellation Charge", r.rate_plan, r.book_ref, "", "", r.rate,
                     r.rate * vat_accom, "Bedroom", r.room, "FOH", "Other"))

    # Deposits on leisure packages, settled against the bill at check-out.
    deposit = {}
    for r in picks[(picks["ms_dor"] == "LEISURE") & (picks["room"] == 1)].itertuples(index=False):
        gross = round(r.rate * (1 + vat_accom), 2)
        deposit[r.book_ref] = gross
        rows.append((r.created_ts + pd.Timedelta(minutes=5), r.created, 300, 0, "",
                     "Deposit", "", r.book_ref, "PY100", "", -gross, 0.0, "", 0, "FOH", ""))

    # One payment per booking at check-out.
    out = live[live["checkout_ts"].notna()].copy()
    out["bill"] = (out["rate"] * (1 + vat_accom) + out["breakfast"] * (1 + vat_other)) * out["nights"]
    bills = out.groupby("book_ref").agg(bill=("bill", "sum"), t=("checkout_ts", "min"),
                                        day=("departure", "first"), ms=("ms_dor", "first"))
    for ref, b in bills.iterrows():
        amount = b.bill - deposit.get(ref, 0.0)
        if amount <= 0:
            continue
        pay = ("PY130" if b.ms in ("CORPORATE", "TOURS", "MICE")
               else "PY120" if b.ms == "OTA" and _num(ref) % 5 < 2
               else "PY110" if _num(ref) % 10 == 0 else "PY100")
        rows.append((b.t + pd.Timedelta(minutes=2), b.day, 200, 0, "", "Payment", "", ref, pay,
                     "", -amount, 0.0, "", 0, "FOH", ""))

    # Outlet takings: one total per code per day, from the guests in house.
    guests = nights.groupby("stay_date")["guests"].sum()
    breakfast = nights.groupby("stay_date")["breakfast"].sum()
    room_rev = charged.groupby("stay_date")["rate"].sum()
    days = pd.date_range(ARRIVAL_FROM, LATEST)
    outlet_t = _clock(pd.Series(days), 21, 22)
    audit_t = _audit_time(pd.Series(days))
    for d, t, t_audit in zip(days, outlet_t, audit_t):
        g = float(guests.get(d, 0))
        sales = {seg: g * per * scale * rng.uniform(0.7, 1.3)
                 for seg, per in PER_GUEST.items() if seg in code_of}
        sales["Food (Breakfast)"] += float(breakfast.get(d, 0.0))
        if rng.random() < 0.3:
            sales["Extra Bed"] = 25 * scale * int(rng.integers(1, 3))
        if rng.random() < 0.10:
            sales["Misc. Room(s) Revenue"] = site["adr"] * rng.uniform(0.1, 0.5)
        if d.weekday() < 5 and rng.random() < 0.35:
            sales["Room Hire"] = 350 * scale * rng.uniform(0.6, 1.8)
        outlet_gross = 0.0
        for seg, net in sales.items():
            code = code_of[seg]
            tax = 0.0 if seg == "Accrued Tips" else net * vat_other
            item = 130 if seg == "Room Hire" else 0
            rows.append((t, d, 100, item, code, seg, "", "", "", "", net, tax, "", 0, "POS",
                         REVENUE_TYPE.get(code[0], "Other")))
            outlet_gross += net + tax
        if site["svc"]:
            other = sum(v for k, v in sales.items() if k != "Accrued Tips")
            for code, net in (("SC100", float(room_rev.get(d, 0.0)) * site["svc"]),
                              ("SC110", other * site["svc"])):
                rows.append((t_audit, d, 100, 0, code, "Service Charge", "", "", "", "", net,
                             0.0, "", 0, "AUTO", "Other"))
        for pay, share in (("PY100", 0.55), ("PY110", 0.08)):
            rows.append((t + pd.Timedelta(minutes=10), d, 200, 0, "", "Outlet Payment", "", "",
                         pay, "", -outlet_gross * share * rng.uniform(0.85, 1.15), 0.0, "", 0,
                         "POS", ""))
    return ev.postings_frame(rows)


# ── Reference CSVs the dashboard reads (not produced by the pipeline) ───────
def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1)


def budgets(site: dict) -> tuple:
    """Budgets come from the demand model, not the bookings, so variances look real."""
    monthly = []
    scale = site["adr"] / 110.0
    for m in pd.date_range("2025-01-01", "2027-12-01", freq="MS").date:
        days = (add_months(m, 1) - m).days
        expected = sum(site["rooms"] * site["occ"] * season(site, m + timedelta(days=i))
                       * DOW[(m + timedelta(days=i)).weekday()] for i in range(days))
        expected = min(expected, site["rooms"] * days * 0.95)

        def add(desc, sheet, seg, accom=0.0, rns=0.0, value=0.0):
            monthly.append(dict(site_id=site["site"], description=desc, month=m.isoformat(),
                                sheet=sheet, monthly_budget_accom=round(accom, 2),
                                monthly_budget_rns=round(rns), monthly_budget=round(value, 2),
                                eod_segment=seg, year=m.year, country=site["country"]))

        selling = [s for s in SEGMENTS if s[0] not in NON_SELLING
                   and (site["groups"] or not s[7])]
        weight = sum(s[3] for s in selling)
        for ms, _, _, share, _, _, factor, _ in selling:
            rns = expected * share / weight * rng.uniform(0.95, 1.10)
            adr = site["adr"] * factor * (0.85 + 0.25 * season(site, m)) * rng.uniform(0.98, 1.06)
            add(ms.replace(" ", ""), "RoomBUD MS", ms, accom=rns * adr, rns=rns)
        guests = expected * 1.65
        add("NOOFROOMSAVAILABLE", "Rooms Budget", "Room Available", value=site["rooms"] * days)
        add("NOOFGUESTS", "Rooms Budget", "No. Guests In-House", value=guests)
        food = sum(PER_GUEST[k] for k in ("Food (Breakfast)", "Food (Lunch)", "Food (Dinner)")) + 4.5
        bev = sum(PER_GUEST[k] for k in PER_GUEST if k.startswith("Beverage"))
        add("FOODREVENUE", "F&B Budget", "Total Food Revenues", value=guests * food * scale * 1.04)
        add("BEVERAGEREVENUE", "F&B Budget", "Total Beverage Revenues",
            value=guests * bev * scale * 1.04)
        add("OTHERFBREVENUE", "F&B Budget", "Other F&B Revenue",
            value=guests * PER_GUEST["Other F&B Revenue"] * scale * 1.05)
        for seg in ("Laundry", "Car Park", "Equipment Rental", "Shop Rental",
                    "Miscellaneous Others"):
            add(seg.upper().replace(" ", ""), "MOD Budget", seg,
                value=guests * PER_GUEST[seg] * scale * rng.uniform(0.95, 1.1))
        if site["spa"]:
            for seg in ("Massage & Treatment", "Spa Package", "Spa Retail & Merchandise"):
                add(seg.upper().replace(" ", ""), "Spa Budget", seg,
                    value=guests * PER_GUEST[seg] * scale * rng.uniform(0.95, 1.1))
    monthly = pd.DataFrame(monthly)
    daily = []
    for _, r in monthly.iterrows():
        m = date.fromisoformat(r["month"])
        days = (add_months(m, 1) - m).days
        for i in range(days):
            daily.append(dict(site_id=r["site_id"], eod_segment=r["eod_segment"],
                              year=m.year, stay_date=(m + timedelta(days=i)).isoformat(),
                              daily_budget_accom=round(r["monthly_budget_accom"] / days, 2),
                              daily_budget_rns=round(r["monthly_budget_rns"] / days, 2),
                              daily_budget=round(r["monthly_budget"] / days, 2),
                              country=r["country"]))
    return monthly, pd.DataFrame(daily)


def configs() -> dict:
    all_hotel = pd.DataFrame([dict(country=s["country"], site_id=s["site"], hotel_name=s["name"],
                                   status="active", is_long_stay=False, fiscal_month=s["fy"])
                              for s in SITES])
    ms_rows, eod_rows, svc_rows = [], [], []
    for s in SITES:
        ms_rows.append(dict(site_id=s["site"], code="[No Market Segment]", ms_dor="DIRECT"))
        for ms, codes, *_ in SEGMENTS:
            ms_rows += [dict(site_id=s["site"], code=c, ms_dor=ms) for c in codes]
        eod_rows += [dict(site_id=s["site"], major_segment=major, segment=seg, code=code)
                     for code, _, major, seg in eod_lines(s)]
        if s["svc"]:
            for line in ("Actual&Forecast Revenue", "Room Budget", "Rooms Charge",
                         "Food (Breakfast)", "Food (Lunch)", "Food (Dinner)",
                         "Beverage (Dinner)"):
                svc_rows.append(dict(site_id=s["site"], eod_segment=line, svc_rate=s["svc"]))
    vat = pd.DataFrame([dict(country=c, is_long_stay=False, vat_accom=a, vat_other=o)
                        for c, (a, o) in VAT.items()])
    return {"all_hotel": all_hotel, "market_segment": pd.DataFrame(ms_rows),
            "eod_segment": pd.DataFrame(eod_rows), "vat_config": vat,
            "svc_config": pd.DataFrame(svc_rows, columns=["site_id", "eod_segment", "svc_rate"])}


def access_files() -> tuple:
    access = pd.DataFrame([
        ("demo.admin@example.com", "ALL", "Admin"),
        ("revenue.manager@example.com", "ALL", ""),
        ("gm.riverside@example.com", "FSRIVER", ""),
        ("gm.oldtown@example.com", "FSOLDTWN", ""),
        ("gm.beach@example.com", "FSBEACH", ""),
        ("former.staff@example.com", "FSRIVER", ""),
    ], columns=["email", "site_id", "role"])
    stamp = lambda days: (pd.Timestamp(LATEST) - pd.Timedelta(days=days)).isoformat() + "+00:00"
    log = pd.DataFrame([
        ("demo.admin@example.com", stamp(300), stamp(0), 412, "allowed", "All"),
        ("revenue.manager@example.com", stamp(280), stamp(1), 198, "allowed", "All"),
        ("gm.riverside@example.com", stamp(250), stamp(2), 120, "allowed", "1"),
        ("gm.oldtown@example.com", stamp(200), stamp(6), 87, "allowed", "1"),
        ("former.staff@example.com", stamp(330), stamp(140), 15, "allowed", "1"),
        ("unknown.visitor@example.net", stamp(20), stamp(20), 1, "blocked", "0"),
    ], columns=["email", "first_seen", "last_seen", "sign_ins", "status", "hotels"])
    return access, log


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    paths = config.paths
    for name, frame in configs().items():
        write(frame, Path(paths["config_dir"]) / f"{name}.csv")
    access, log = access_files()
    write(access, Path(paths["config_dir"]) / "web_app_site_access.csv")
    write(log, Path(paths["status_dir"]) / "web_app_sign_in.csv")
    write(pd.DataFrame(columns=["site_id", "as_of", "tab", "section", "key", "value",
                                "updated_at"]),
          Path(paths["input_dir"]) / "all_inputs.csv")
    monthly, daily = [], []
    snapshot_time = NOW - pd.Timedelta(hours=1)
    for site in SITES:
        print(f"Simulating {site['name']} ...")
        picks, last_ref = simulate_picks(site)
        blocks, group_picks = simulate_blocks(site, last_ref)
        picks = with_lifecycle(site, pd.concat([picks, group_picks], ignore_index=True))
        blocks = block_times(blocks)

        w = ev.EventWriter(GROUP, site["site"], NOW)
        ev.status_codes(w, snapshot_time)
        ev.rooms(w, site, snapshot_time)
        files = ev.roompicks(w, picks, VAT[site["country"]][0])
        if not blocks.empty:
            files += ev.blocks(w, blocks, NOW, UPLOAD_CHECKPOINT)
        files += ev.maintenance(w, maintenance_windows(site))
        files += ev.fintransactions(w, postings(site, picks))
        print(f"  {len(picks):,} room picks, {len(blocks):,} group blocks, "
              f"{w.counter:,} events in {files:,} daily log files")

        m, d = budgets(site)
        monthly.append(m)
        daily.append(d)
    write(pd.concat(monthly, ignore_index=True), Path(paths["budget_dir"]) / "_monthly_budget.csv")
    write(pd.concat(daily, ignore_index=True), Path(paths["budget_dir"]) / "_daily_budget.csv")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Done: {size / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
