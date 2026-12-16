"""api_transform_data.py: room revenue (a_rev), EOD ledger, comp sleepers and no-shows."""

import pandas as pd
import pytest
from datetime import datetime

import config
from process.api_transform_data import PMSTransform
from process.api_transform_data import PMSTransform, empty_f_block


# ---- a_rev_audit_close ----
# Actual revenue reads each charge as it stood at its night's audit close, 04:00 UK time the
# morning after, because the PMS room report is a snapshot taken then.

GROUP_AUDIT, SITE_AUDIT = "GRP", "SITE1"
YEAR_AUDIT = 2026
SUMMER, WINTER = "2026-07-24", "2026-01-14"

GUEST_AUDIT, NRA_AUDIT = "BK0001", "BK0002"
TRANSFER_AUDIT = "Rooms (Txfr from room 1 - Guest)"


def _event(when, book_ref, *, night=SUMMER, status=0, trans_id=1, net=150.0,
           item_type=0, rate_plan="None", description=TRANSFER_AUDIT) -> dict:
    """One version of one accommodation charge, as the log records it."""
    return {
        "eventTime": when,
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_AUDIT,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{night}T00:00:00",
        "data.Details.EntryType": 100,
        "data.Details.ItemType": item_type,
        "data.Details.AnalCode": "ROOMS",
        "data.Details.Description": description,
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": book_ref,
        "data.Details.PaymentCode": "None",
        "data.Details.Status": status,
        "data.Details.MarketSourceCode": "OTAC",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        "data.Details.SourceBookingType": "Bedroom",
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }


def _a_rev_audit(monkeypatch, events, as_of="2026-07-31") -> pd.DataFrame:
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(as_of))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_AUDIT}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP_AUDIT}_{SITE_AUDIT}_fintrans": pd.DataFrame(events),
        f"{GROUP_AUDIT}_{SITE_AUDIT}_roompicks": pd.DataFrame([
            {"data.Reference": GUEST_AUDIT, "data.RoomPick.BookingType": "Bedroom"},
            {"data.Reference": NRA_AUDIT, "data.RoomPick.BookingType": "NRA"},
        ]),
    }
    return api.fintrans(GROUP_AUDIT, SITE_AUDIT, YEAR_AUDIT)[1]


def _night_total(a_rev, night=SUMMER) -> float:
    rows = a_rev[pd.to_datetime(a_rev.stay_date) == pd.Timestamp(night)]
    return round(rows.drop_duplicates("trans_id").revenue_net.sum(), 2)


def test_a_charge_moved_onto_a_non_room_account_after_the_close_still_counts(monkeypatch):
    """Moved at checkout two days later: the PMS had already counted it on the guest's room."""
    a_rev = _a_rev_audit(monkeypatch, [
        _event("2026-07-24T10:00:00Z", GUEST_AUDIT),
        _event("2026-07-26T07:07:42Z", NRA_AUDIT),
        _event("2026-07-27T12:22:05Z", NRA_AUDIT, status=1000),
    ])
    assert _night_total(a_rev) == 150.0


def test_a_charge_moved_onto_a_non_room_account_before_the_close_is_not_counted(monkeypatch):
    a_rev = _a_rev_audit(monkeypatch, [
        _event("2026-07-24T10:00:00Z", GUEST_AUDIT),
        _event("2026-07-24T21:00:00Z", NRA_AUDIT),
    ])
    assert _night_total(a_rev) == 0.0


def test_a_later_change_to_the_amount_is_ignored(monkeypatch):
    """The report keeps the number it froze at the close."""
    a_rev = _a_rev_audit(monkeypatch, [
        _event("2026-07-24T10:00:00Z", GUEST_AUDIT, item_type=100, rate_plan="OTARO"),
        _event("2026-07-30T10:00:00Z", GUEST_AUDIT, item_type=100, rate_plan="OTARO", net=90.0),
    ])
    assert _night_total(a_rev) == 150.0


def test_a_charge_first_posted_after_the_close_is_not_counted(monkeypatch):
    a_rev = _a_rev_audit(monkeypatch, [
        _event("2026-07-26T09:00:00Z", GUEST_AUDIT, item_type=100, rate_plan="OTARO"),
    ])
    assert _night_total(a_rev) == 0.0


@pytest.mark.parametrize("night, when, counted", [
    # 04:00 UK is 03:00 UTC in summer and 04:00 UTC in winter
    (SUMMER, "2026-07-25T02:59:00Z", True),
    (SUMMER, "2026-07-25T03:30:00Z", False),
    (WINTER, "2026-01-15T03:30:00Z", True),
    (WINTER, "2026-01-15T04:30:00Z", False),
])
def test_the_close_is_four_in_the_morning_uk_time(monkeypatch, night, when, counted):
    a_rev = _a_rev_audit(monkeypatch, [
        _event(when, GUEST_AUDIT, night=night, item_type=100, rate_plan="OTARO"),
    ])
    assert _night_total(a_rev, night) == (150.0 if counted else 0.0)


# ---- a_rev_booking_types ----
# a_rev counts guest room revenue, so it takes Bedroom charges only. 2026/01/30 FSRIVER
# FS332463: an NRA (non-resident account) charge of 117.45 with no room reached the report.

SITE_BTYPE, GROUP_BTYPE = "FSRIVER", "FSH"
YEAR_BTYPE = 2026
STAY_BTYPE = "2026-01-30"


def _charge_btype(trans_id, book_ref, booking_type, net, rate_plan="None") -> dict:
    """One accommodation folio charge, the shape that feeds a_rev."""
    return {
        "eventTime": f"{STAY_BTYPE}T17:11:35Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_BTYPE,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_BTYPE}T00:00:00",
        "data.Details.EntryType": 100,
        "data.Details.AnalCode": "ROOMS",
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": book_ref,
        "data.Details.PaymentCode": "None",
        "data.Details.Status": 1000,
        "data.Details.MarketSourceCode": "CORPORATENC",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        "data.Details.SourceBookingType": booking_type,
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }


@pytest.fixture
def a_rev_btype(monkeypatch) -> pd.DataFrame:
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_BTYPE))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_BTYPE}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {f"{GROUP_BTYPE}_{SITE_BTYPE}_fintrans": pd.DataFrame([
        _charge_btype(1, "FS300001", "Bedroom", 100.0),
        _charge_btype(2, "FS332463", "NRA", 117.45),
        _charge_btype(3, "FS300003", "Function", 200.0),
        _charge_btype(4, "FS300004", "Master", 300.0),
        _charge_btype(5, "FS300005", "None", 400.0),
        _charge_btype(6, "FS300006", "Master", 500.0, rate_plan="GRPDBB"),
    ])}
    return api.fintrans(GROUP_BTYPE, SITE_BTYPE, YEAR_BTYPE)[1]


def test_a_bedroom_charge_is_counted(a_rev_btype):
    assert set(a_rev_btype[a_rev_btype.trans_id == 1].revenue_net) == {100.0}


def test_a_non_resident_account_charge_is_not_counted(a_rev_btype):
    """The reported defect: FS332463 had no room at all, so it is not room revenue."""
    assert a_rev_btype[a_rev_btype.trans_id == 2].empty


@pytest.mark.parametrize("trans_id, booking_type", [(3, "Function"), (5, "None")])
def test_the_types_already_excluded_stay_excluded(a_rev_btype, trans_id, booking_type):
    assert a_rev_btype[a_rev_btype.trans_id == trans_id].empty, f"{booking_type} leaked back in"


def test_a_rate_planless_charge_raised_on_a_master_folio_is_not_counted(a_rev_btype):
    """FSHILL CQ310018, stay 12-16/04/2026: eight adjustments totalling -800.50 were typed
    straight onto the group's own Master folio, naming no room. The PMS report has none."""
    assert a_rev_btype[a_rev_btype.trans_id == 4].empty


def test_a_master_charge_carrying_a_rate_plan_is_still_counted(a_rev_btype):
    """A group's own folio does collect its real room charges, which name the rate they sold at.
    FSMILL books 710k and FSNORTH 228k this way, with no report yet to say they are wrong."""
    assert set(a_rev_btype[a_rev_btype.trans_id == 6].revenue_net) == {500.0}


def test_only_the_bedroom_and_rate_planned_master_charges_survive(a_rev_btype):
    assert set(a_rev_btype.trans_id) == {1, 6}


# ---- a_rev_ledger_transfers ----
# A hand-typed room charge moved to the ledger counts when it sits on a bedroom room pick.
# On a group master pick it is dropped, the same at every site.

YEAR_LEDGER = 2026
STAY_LEDGER = "2026-05-01"
REF = "BK0001"

FOLIO_CHARGE_LEDGER, FOLIO_ADJUSTMENT = 100, 220
LEDGER_TRANSFERRED, PAID_OFF = 300, 1000
GENERAL_LEDGER, ADULT_ACCOMMODATION_LEDGER = 0, 100


def _charge_ledger(trans_id, *, pick=1, entry_type=FOLIO_CHARGE_LEDGER, status=LEDGER_TRANSFERRED,
            item_type=GENERAL_LEDGER, rate_plan="None", net=74.0) -> dict:
    return {
        "eventTime": f"{STAY_LEDGER}T06:19:44Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": "SITE1",
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_LEDGER}T00:00:00",
        "data.Details.EntryType": entry_type,
        "data.Details.AnalCode": "NO_SHOW",
        "data.Details.Description": "No show fee",
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": REF,
        "data.Details.PaymentCode": "None",
        "data.Details.Status": status,
        "data.Details.ItemType": item_type,
        "data.Details.MarketSourceCode": "OTA",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        # names where the charge came from, not the room pick it sits on
        "data.Details.SourceBookingType": "Bedroom",
        "data.Details.SourceTransId": 0,
        "data.Details.RoomPickId": pick,
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }


def _picks(**kinds) -> pd.DataFrame:
    return pd.DataFrame([{"time": f"{STAY_LEDGER}T06:00:00Z", "data.EntityId": f"{REF}/{p[1:]}",
                          "data.Reference": REF, "data.RoomPick.BookingType": k}
                         for p, k in kinds.items()])


def _a_rev_ledger(monkeypatch, rows, picks) -> pd.DataFrame:
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_LEDGER))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_LEDGER}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {"GRP_SITE1_fintrans": pd.DataFrame(rows), "GRP_SITE1_roompicks": picks}
    return api.fintrans("GRP", "SITE1", YEAR_LEDGER)[1]


def test_a_ledger_moved_charge_on_a_bedroom_pick_counts(monkeypatch):
    a_rev = _a_rev_ledger(monkeypatch, [_charge_ledger(1)], _picks(p1="Bedroom"))
    assert set(a_rev.revenue_net) == {74.0}


def test_a_ledger_moved_charge_on_a_master_pick_is_dropped(monkeypatch):
    a_rev = _a_rev_ledger(monkeypatch, [_charge_ledger(1, pick=2)], _picks(p1="Bedroom", p2="Master"))
    assert a_rev.empty


@pytest.mark.parametrize("label, kwargs", [
    ("a real room night", {"item_type": ADULT_ACCOMMODATION_LEDGER}),
    ("settled on the folio", {"status": PAID_OFF}),
    ("a charge that names its rate", {"rate_plan": "DIRBB"}),
])
def test_other_charges_on_a_bedroom_pick_still_count(monkeypatch, label, kwargs):
    a_rev = _a_rev_ledger(monkeypatch, [_charge_ledger(1, **kwargs)], _picks(p1="Bedroom"))
    assert set(a_rev.revenue_net) == {74.0}, f"wrongly dropped: {label}"


# ---- a_rev_roomless_transfers ----
# SourceBookingType names where a charge came from, not the booking it now sits on, so a
# room charge moved onto a roomless account still reads "Bedroom". FSRIVER 2025/11/23 FS329806

SITE_ROOMLESS, GROUP_ROOMLESS = "FSH", "FSRIVER"
YEAR_ROOMLESS = 2025
STAY_ROOMLESS = "2025-11-23"

# The marker the PMS writes into the description when a charge is moved between folios.
TRANSFER_ROOMLESS = "Rooms (Txfr from room 67 - Carmarthen Round Table)"
NORMAL = "Flex Rate - Room with Breakfast Direct"
UPGRADE = "Room upgrade (Txfr from room 1 - Guest)"
LATE_CHECKOUT = "Late Check out (Txfr from room 2 - Guest)"


def _charge_roomless(trans_id, book_ref, description, net, rate_plan="None", item_type=0,
            status=1000) -> dict:
    """One accommodation folio charge, the shape that feeds a_rev."""
    return {
        "eventTime": f"{STAY_ROOMLESS}T17:11:35Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_ROOMLESS,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_ROOMLESS}T00:00:00",
        "data.Details.EntryType": 100,
        "data.Details.ItemType": item_type,
        "data.Details.AnalCode": "ROOMS",
        "data.Details.Description": description,
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": book_ref,
        "data.Details.PaymentCode": "None",
        "data.Details.Status": status,
        "data.Details.MarketSourceCode": "DIRECTNC",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        # "Bedroom" on every row: that is the defect, the field describes the origin.
        "data.Details.SourceBookingType": "Bedroom",
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }


def _pick_roomless(book_ref, booking_type) -> dict:
    return {"data.Reference": book_ref, "data.RoomPick.BookingType": booking_type}


@pytest.fixture
def a_rev_roomless(monkeypatch) -> pd.DataFrame:
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_ROOMLESS))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_ROOMLESS}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP_ROOMLESS}_{SITE_ROOMLESS}_fintrans": pd.DataFrame([
            _charge_roomless(1, "FS329806", TRANSFER_ROOMLESS, 41.67),
            _charge_roomless(2, "FS329983", TRANSFER_ROOMLESS, 55.00),
            _charge_roomless(3, "FS329806", NORMAL, 60.00),
            _charge_roomless(4, "FS329983", NORMAL, 70.00),
            _charge_roomless(5, "FS329806", TRANSFER_ROOMLESS, 45.00, rate_plan="TOURDBBNC"),
            _charge_roomless(6, "FS314420", TRANSFER_ROOMLESS, 48.81),
            _charge_roomless(7, "FS314420", TRANSFER_ROOMLESS, 51.89, rate_plan="OTAAPBB"),
            _charge_roomless(8, "FS311409", TRANSFER_ROOMLESS, 74.00),
            _charge_roomless(9, "FS314420", UPGRADE, 4.17, item_type=200),
            _charge_roomless(10, "FS314420", LATE_CHECKOUT, 16.67, item_type=200, status=0),
            _charge_roomless(11, "BK0005", UPGRADE, 16.67, item_type=200, status=0),
        ]),
        f"{GROUP_ROOMLESS}_{SITE_ROOMLESS}_roompicks": pd.DataFrame([
            _pick_roomless("FS329806", "Function"),
            _pick_roomless("FS329983", "Bedroom"),
            _pick_roomless("FS314420", "NRA"),
            _pick_roomless("FS311409", "Bedroom"),
            _pick_roomless("FS311409", "Master"),
            _pick_roomless("BK0005", "Master"),
        ]),
    }
    return api.fintrans(GROUP_ROOMLESS, SITE_ROOMLESS, YEAR_ROOMLESS)[1]


def test_a_transfer_onto_a_function_booking_is_not_counted(a_rev_roomless):
    """The reported defect: the money left the bedroom ledger for the function ledger."""
    assert a_rev_roomless[a_rev_roomless.trans_id == 1].empty


def test_a_transfer_between_bedrooms_is_still_counted(a_rev_roomless):
    """A bedroom-to-bedroom transfer keeps the money inside the bedroom report."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 2].revenue_net) == {55.00}


def test_a_normal_charge_on_a_function_booking_is_still_counted(a_rev_roomless):
    """A function booking that also sells rooms earns real room revenue - FSRIVER has 507
    such charges the PMS report counts, so the fix must not widen to them."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 3].revenue_net) == {60.00}


def test_a_transfer_carrying_a_rate_plan_is_still_counted(a_rev_roomless):
    """A room billed to a group's own account arrives as a transfer but is a real sale, so it
    carries a rate plan. FSQUAY books 626k of tour and group nights this way."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 5].revenue_net) == {45.00}


def test_a_transfer_onto_a_non_resident_account_is_not_counted(a_rev_roomless):
    """FSHILL CQ314420 "Virtual", stay 29/08/2026: a 48.81 no-show charge was pushed onto
    the house account, which has no room. The PMS report has none of these."""
    assert a_rev_roomless[a_rev_roomless.trans_id == 6].empty


def test_a_transfer_onto_a_non_resident_account_carrying_a_rate_plan_is_still_counted(a_rev_roomless):
    """FSHILL bills long-stay guests to a company account this way; the PMS report counts
    them, so the fix must not widen to a charge that names the room it was sold for."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 7].revenue_net) == {51.89}


def test_a_transfer_onto_a_master_of_a_booking_that_sells_bedrooms_is_still_counted(a_rev_roomless):
    """FSHILL CQ311409 stay 01/05/2026 and CQ313690 stay 23/07/2026: a group master that
    also sells bedrooms collects real room revenue, which the PMS report counts."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 8].revenue_net) == {74.00}


def test_a_sold_item_transferred_onto_a_non_resident_account_is_still_counted(a_rev_roomless):
    """An upgrade moved onto an NRA is item type 200, not hand-typed General (0), and the
    PMS report counts it."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 9].revenue_net) == {4.17}


def test_a_sold_item_still_open_on_a_non_resident_account_is_not_counted(a_rev_roomless):
    """Left unsettled (status 0) on an NRA, the PMS report does not count it yet."""
    assert a_rev_roomless[a_rev_roomless.trans_id == 10].empty


def test_a_sold_item_still_open_on_a_group_master_is_counted(a_rev_roomless):
    """Upgrades the audit routes onto a tour group's master: the PMS counts them while open."""
    assert set(a_rev_roomless[a_rev_roomless.trans_id == 11].revenue_net) == {16.67}


def test_only_the_rate_planless_roomless_transfers_are_dropped(a_rev_roomless):
    assert set(a_rev_roomless.trans_id) == {2, 3, 4, 5, 7, 8, 9, 11}


# ---- a_rev_source_trans ----
# SourceTransId says whether a charge stands for an original room charge. The PMS room report
# counts such a charge wherever it sits, and skips one with no source on a roomless account.

GROUP_SOURCE, SITE_SOURCE = "GRP", "SITE1"
YEAR_SOURCE = 2026
NIGHT = "2026-06-17"
GUEST_SOURCE, NRA_SOURCE, MASTER = "BK0001", "BK0002", "BK0003"
GROUP_REF = "BK0004"   # one reference holding both bedrooms and the group's master account


def _charge_source(trans_id, book_ref, net, *, source=0, entry_type=100, source_type="Bedroom",
            rate_plan="DIRBB", item_type=100, room_pick=None) -> dict:
    row = {
        "eventTime": f"{NIGHT}T09:00:00Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_SOURCE,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{NIGHT}T00:00:00",
        "data.Details.EntryType": entry_type,
        "data.Details.ItemType": item_type,
        "data.Details.AnalCode": "ROOMS",
        "data.Details.Description": "Flex Rate - Room with Breakfast",
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": book_ref,
        "data.Details.PaymentCode": "None",
        "data.Details.Status": 1000,
        "data.Details.MarketSourceCode": "DIRECTNC",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        "data.Details.SourceBookingType": source_type,
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }
    if source is not None:
        row["data.Details.SourceTransId"] = source
    if room_pick is not None:
        row["data.Details.RoomPickId"] = room_pick
    return row


def _total(monkeypatch, rows) -> float:
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp("2026-06-30"))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_SOURCE}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP_SOURCE}_{SITE_SOURCE}_fintrans": pd.DataFrame(rows),
        f"{GROUP_SOURCE}_{SITE_SOURCE}_roompicks": pd.DataFrame([
            {"data.Reference": GUEST_SOURCE, "data.RoomPick.BookingType": "Bedroom"},
            {"data.Reference": NRA_SOURCE, "data.RoomPick.BookingType": "NRA"},
            {"data.Reference": MASTER, "data.RoomPick.BookingType": "Master"},
            {"data.Reference": GROUP_REF, "data.EntityId": f"{GROUP_REF}/1", "data.RoomPick.BookingType": "Bedroom"},
            {"data.Reference": GROUP_REF, "data.EntityId": f"{GROUP_REF}/2", "data.RoomPick.BookingType": "Master"},
        ]),
    }
    a_rev = api.fintrans(GROUP_SOURCE, SITE_SOURCE, YEAR_SOURCE)[1]
    return round(a_rev.drop_duplicates("trans_id").revenue_net.sum(), 2)


def test_a_transfer_pair_counts_its_minus_on_the_room_but_not_its_plus_on_the_nra(monkeypatch):
    """Charges moved off a guest's room onto an NRA: the report shows only the minus."""
    assert _total(monkeypatch, [_charge_source(1, GUEST_SOURCE, -135.08), _charge_source(2, NRA_SOURCE, 135.08)]) == -135.08


def test_an_original_charge_moved_onto_an_nra_still_counts(monkeypatch):
    assert _total(monkeypatch, [_charge_source(1, NRA_SOURCE, 187.50, source=409094)]) == 187.50


def test_a_negative_source_is_no_source(monkeypatch):
    """A hand-typed room charge moved onto an NRA carries SourceTransId -2: the report skips it."""
    assert _total(monkeypatch, [_charge_source(1, NRA_SOURCE, 41.67, source=-2)]) == 0.0


def test_a_rated_room_refund_keyed_onto_an_nra_counts(monkeypatch):
    """Negative room charges posted straight onto an NRA with a rate plan: the report counts them."""
    rows = [_charge_source(1, NRA_SOURCE, -44.60, source=46172, source_type="NRA", rate_plan="OTARO")]
    assert _total(monkeypatch, rows) == -44.60


def test_a_bare_unsourced_charge_keyed_onto_an_nra_is_not_counted(monkeypatch):
    rows = [_charge_source(1, NRA_SOURCE, 41.92, source_type="NRA", rate_plan="None", entry_type=220, item_type=0)]
    assert _total(monkeypatch, rows) == 0.0


def test_meeting_room_hire_moved_onto_an_nra_is_not_counted(monkeypatch):
    """Room hire (ItemType 130) moved off a function onto an NRA, plus an adjustment against it."""
    rows = [_charge_source(1, NRA_SOURCE, 41.66, source=500, source_type="NRA", rate_plan="ROOM_HIRE", item_type=130),
            _charge_source(2, NRA_SOURCE, -20.83, source=500, source_type="NRA", rate_plan="None", entry_type=220,
                    item_type=0)]
    assert _total(monkeypatch, rows) == 0.0


def test_room_hire_leaves_other_sourced_charges_on_the_nra(monkeypatch):
    rows = [_charge_source(1, NRA_SOURCE, 41.66, source=500, source_type="NRA", rate_plan="ROOM_HIRE", item_type=130),
            _charge_source(2, NRA_SOURCE, -44.60, source=46172, source_type="NRA", rate_plan="OTARO")]
    assert _total(monkeypatch, rows) == -44.60


def test_a_master_adjustment_against_a_room_charge_counts(monkeypatch):
    """A rate-planless adjustment on a group master that corrects a room charge."""
    rows = [_charge_source(1, MASTER, -66.25, source=337324, entry_type=220, source_type="Master",
                    rate_plan="None", item_type=0)]
    assert _total(monkeypatch, rows) == -66.25


def test_a_free_standing_master_adjustment_is_not_counted(monkeypatch):
    rows = [_charge_source(1, MASTER, 125.83, source=0, entry_type=220, source_type="Master",
                    rate_plan="None", item_type=0)]
    assert _total(monkeypatch, rows) == 0.0


def test_a_column_the_reader_filled_with_none_is_not_read_as_zero(monkeypatch):
    """A file without the column comes back as the string "None" on every row."""
    assert _total(monkeypatch, [_charge_source(1, NRA_SOURCE, 135.08, source="None")]) == 135.08


def test_without_the_column_the_old_rules_apply(monkeypatch):
    rows = [_charge_source(1, NRA_SOURCE, 135.08, source=None),
            _charge_source(2, MASTER, -66.25, source=None, entry_type=220, source_type="Master",
                    rate_plan="None", item_type=0)]
    assert _total(monkeypatch, rows) == 135.08


def _moved_to_master(**kwargs):
    """A hand-typed room charge moved off a group's bedroom onto its master account."""
    base = dict(source=0, rate_plan="None", item_type=0, room_pick=2)
    return _charge_source(1, GROUP_REF, 47.92, **{**base, **kwargs})


def test_a_hand_typed_charge_on_a_groups_master_account_is_not_counted(monkeypatch):
    """SourceBookingType still says Bedroom and the reference also holds bedrooms - only
    the room pick tells the charge now sits on the master account."""
    assert _total(monkeypatch, [_moved_to_master()]) == 0.0


def test_the_same_charge_on_a_bedroom_of_the_group_still_counts(monkeypatch):
    assert _total(monkeypatch, [_moved_to_master(room_pick=1)]) == 47.92


def test_a_rated_or_sourced_charge_on_the_master_account_still_counts(monkeypatch):
    assert _total(monkeypatch, [_moved_to_master(rate_plan="DIRRO")]) == 47.92
    assert _total(monkeypatch, [_moved_to_master(source=160764)]) == 47.92


def test_without_a_room_pick_the_charge_is_judged_as_before(monkeypatch):
    assert _total(monkeypatch, [_moved_to_master(room_pick="None")]) == 47.92


# ---- folio_ledger_debits ----
# Old history carries a ledger debit (EntryType 700) for each folio charge moved to the ledger.
# The folio charge is the sale; the debit that names a folio booking type must not count twice.

YEAR_FOLIO = 2025
STAY_FOLIO = "2025-02-16"
FOLIO_CHARGE_FOLIO, LEDGER_DEBIT = 100, 700
GENERAL_FOLIO, ADULT_ACCOMMODATION_FOLIO = 0, 100


def _row_folio(trans_id, *, entry_type=LEDGER_DEBIT, source="Bedroom", item_type=GENERAL_FOLIO,
         anal="ROOMS", net=63.75) -> dict:
    return {
        "eventTime": f"{STAY_FOLIO}T09:40:40Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": "SITE1",
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_FOLIO}T00:00:00",
        "data.Details.EntryType": entry_type,
        "data.Details.AnalCode": anal,
        "data.Details.Description": "Room Only",
        "data.Details.PackageCode": "RO",
        "data.Details.BookRef": "BK0001",
        "data.Details.PaymentCode": "None",
        "data.Details.Status": 0,
        "data.Details.ItemType": item_type,
        "data.Details.MarketSourceCode": "DIRECT",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net,
        "data.Details.SourceBookingType": source,
        "data.Details.RevenueType.Description": "Accommodation",
        "data.Details.SentToEventGrid": True,
    }


def _run(monkeypatch, rows):
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_FOLIO))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_FOLIO}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {"GRP_SITE1_fintrans": pd.DataFrame(rows)}
    return api.fintrans("GRP", "SITE1", YEAR_FOLIO)


@pytest.mark.parametrize("source", ["Bedroom", "Master", "NRA", "Function"])
def test_a_folio_ledger_debit_is_in_neither_eod_nor_room_revenue(monkeypatch, source):
    eod, a_rev = _run(monkeypatch, [_row_folio(1, source=source)])
    assert eod.empty and a_rev.empty


def test_the_folio_charge_it_was_moved_from_still_counts(monkeypatch):
    eod, a_rev = _run(monkeypatch, [_row_folio(1, entry_type=FOLIO_CHARGE_FOLIO, item_type=ADULT_ACCOMMODATION_FOLIO),
                                    _row_folio(2)])
    assert set(eod.trans_id) == {1} and set(a_rev.trans_id) == {1}


def test_a_ledger_debit_posted_straight_to_the_ledger_stays_in_eod(monkeypatch):
    eod, _ = _run(monkeypatch, [_row_folio(1, source="None", anal="SUNDRY", net=40.0)])
    assert list(eod.net) == [40.0]


# ---- orphan_deposit_refunds ----
# A deposit refund with no earlier deposit on its booking never reaches the PMS EOD report.
# FSPARK 73776/73778/73780 put Credit Card 316.37 off the DetailExtract for September.

GROUP_ORPHAN, SITE_ORPHAN = "FSH", "FSPARK"
YEAR_ORPHAN = 2026
STAY_ORPHAN = "2026-09-14"


def _pay(trans_id, entry_type, gross, book_ref) -> dict:
    return {
        "eventTime": f"{STAY_ORPHAN}T08:29:29Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_ORPHAN,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_ORPHAN}T00:00:00",
        "data.Details.EntryType": entry_type,
        "data.Details.ItemType": 0,
        "data.Details.AnalCode": "None",
        "data.Details.Description": "x",
        "data.Details.PackageCode": "None",
        "data.Details.BookRef": book_ref,
        "data.Details.PaymentCode": "GP_WEB",
        "data.Details.Status": 0,
        "data.Details.MarketSourceCode": "None",
        "data.Details.NettTotal": gross / 1.2,
        "data.Details.TaxTotal": gross - gross / 1.2,
        "data.Details.GrossTotal": gross,
        "data.Details.SourceBookingType": "Bedroom",
        "data.Details.RevenueType.Description": "None",
        "data.Details.SentToEventGrid": True,
    }


@pytest.fixture
def eod(monkeypatch):
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_ORPHAN))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_ORPHAN}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {f"{GROUP_ORPHAN}_{SITE_ORPHAN}_fintrans": pd.DataFrame([
        # orphan: refund posted with no deposit before it, then the deposit re-posted
        _pay(73776, 310, 156.00, "AT306254"),
        _pay(73777, 300, -156.00, "AT306254"),
        # ordinary: deposit taken, later refunded - both belong in eod
        _pay(70000, 300, -80.00, "AT300001"),
        _pay(70001, 310, 80.00, "AT300001"),
    ])}
    eod, _ = api.fintrans(GROUP_ORPHAN, SITE_ORPHAN, YEAR_ORPHAN)
    return eod


def test_orphan_refund_is_dropped(eod):
    assert 73776 not in set(eod.trans_id)


def test_the_redeposit_stays(eod):
    assert set(eod.loc[eod.trans_id == 73777, "gross"]) == {-156.00}


def test_a_refund_of_an_earlier_deposit_stays(eod):
    assert {70000, 70001} <= set(eod.trans_id)


# ---- eod_keeps_every_transaction ----
# The booking-type and accommodation filters narrow a_rev only. eod is the whole ledger - every
# sale and every payment, food and parking included - and must never inherit them.

GROUP_EOD, SITE_EOD = "FSH", "FSHILL"
YEAR_EOD = 2026
STAY_EOD = "2026-04-12"


def _row_eod(trans_id, *, entry_type, code_field, code, revenue_type, net,
         booking_type="Bedroom", rate_plan="None", status=1000) -> dict:
    row = {
        "eventTime": f"{STAY_EOD}T17:11:35Z",
        "data.Details.EntityId": str(trans_id),
        "data.Details.SiteId": SITE_EOD,
        "data.Details.TransId": trans_id,
        "data.Details.AttributableDate": f"{STAY_EOD}T00:00:00",
        "data.Details.EntryType": entry_type,
        "data.Details.ItemType": 100,
        "data.Details.AnalCode": "None",
        "data.Details.Description": "x",
        "data.Details.PackageCode": rate_plan,
        "data.Details.BookRef": "CQ310018",
        "data.Details.PaymentCode": "None",
        "data.Details.Status": status,
        "data.Details.MarketSourceCode": "CITYEVENTNC",
        "data.Details.NettTotal": net,
        "data.Details.TaxTotal": 0.0,
        "data.Details.GrossTotal": net * 1.2,
        "data.Details.SourceBookingType": booking_type,
        "data.Details.RevenueType.Description": revenue_type,
        "data.Details.SentToEventGrid": True,
    }
    row[code_field] = code
    return row


@pytest.fixture
def frames(monkeypatch):
    monkeypatch.setattr(config, "as_of_date", pd.Timestamp(STAY_EOD))
    monkeypatch.setattr(config, "this_year", pd.Timestamp(f"{YEAR_EOD}-01-01"))
    api = object.__new__(PMSTransform)
    api.cleaned_df = {f"{GROUP_EOD}_{SITE_EOD}_fintrans": pd.DataFrame([
        # a room night sold - the only row a_rev should keep
        _row_eod(1, entry_type=100, code_field="data.Details.AnalCode", code="ROOMS",
             revenue_type="Accommodation", net=100.0, rate_plan="DIRBB"),
        # a bare adjustment on a group's master folio - a_rev drops it, eod still owes the ledger
        _row_eod(2, entry_type=100, code_field="data.Details.AnalCode", code="ROOMS_ADJ",
             revenue_type="Accommodation", net=-83.33, booking_type="Master"),
        # food, never accommodation revenue
        _row_eod(3, entry_type=100, code_field="data.Details.AnalCode", code="RST1BRF",
             revenue_type="Food", net=5.79),
        # a payment, which only ever reaches eod
        _row_eod(4, entry_type=200, code_field="data.Details.PaymentCode", code="AMEX",
             revenue_type="None", net=-99.0, status=0),
    ])}
    eod, a_rev = api.fintrans(GROUP_EOD, SITE_EOD, YEAR_EOD)
    return eod, a_rev


def test_a_rev_keeps_only_the_room_night(frames):
    _, a_rev = frames
    assert set(a_rev.trans_id) == {1}


def test_eod_keeps_every_transaction(frames):
    """The reported concern: eod feeds the DOR line items, so narrowing a_rev must not touch it."""
    eod, _ = frames
    assert set(eod.trans_id) == {1, 2, 3, 4}


def test_eod_keeps_the_charge_a_rev_drops(frames):
    eod, _ = frames
    assert set(eod.loc[eod.trans_id == 2, "net"]) == {-83.33}


def test_eod_keeps_both_sections(frames):
    eod, _ = frames
    assert set(eod.section) == {"Sales", "PMS Payments"}


# ---- comp_sleepers ----
# Sleepers are counted per room-night, not per revenue row. A COMP room has no revenue
# line at all, so the old Accommodation filter kept its room but threw away its guests.

SITE_COMP, GROUP_COMP = "FSRIVER", "FSH"
YEAR_COMP = 2026
STAY_COMP, LEAVE_COMP = "2026-05-10", "2026-05-11"


def _pick_comp(entity, segment, revenue, guests=2, arrival=STAY_COMP, departure=LEAVE_COMP) -> dict:
    """One room pick. `revenue` is the RateLines Revenue list - empty for a comp room."""
    return {
        "time": f"{arrival}T10:00:00Z",
        "data.SiteId": SITE_COMP,
        "data.EntityId": entity,
        "data.Reference": f"BR-{entity}",
        "data.RoomPick.RoomBlockRef": "None",
        "data.RoomPick.BookingType": "Bedroom",
        "data.RoomPick.StatusCode": "OK",
        "data.RoomPick.MediaSource": "WEB",
        "data.RoomPick.CancellationDateUtc": "None",
        "data.RoomPick.RateLines": [{
            "From": arrival, "To": departure, "RatePlanCode": "RACK",
            "MarketSegment": segment, "Guests": {"Adults": guests},
            "Revenue": revenue,
        }],
    }


def _accom(amount):
    return [{"RevenueTypeLongDescription": "Accommodation", "AmountBeforeTax": amount}]


@pytest.fixture
def run(monkeypatch):
    """roompicks over a set of picks, with the clock pinned to the stay date."""
    monkeypatch.setattr(config, "as_of_date", datetime(2026, 5, 10))
    monkeypatch.setattr(config, "this_year", datetime(YEAR_COMP, 1, 1))

    def _go(picks):
        api = object.__new__(PMSTransform)
        api.cleaned_df = {
            f"{GROUP_COMP}_{SITE_COMP}_roompicks": pd.DataFrame(picks),
            f"{GROUP_COMP}_{SITE_COMP}_statuscodes": pd.DataFrame([{"data.Details.Code": "OK", "data.Details.StatusCodeId": 104}]),
        }
        anf_rmsold, a_sleepers, f_rev = api.roompicks(GROUP_COMP, SITE_COMP, empty_f_block(), YEAR_COMP)
        return anf_rmsold, a_sleepers, f_rev

    return _go


def _sleepers(a_sleepers) -> int:
    return int(a_sleepers["sleepers"].sum())


# --- the defect ---

def test_a_comp_room_contributes_its_guests(run):
    """The reported gap: 31 comp room-nights at FSRIVER carried 34 guests and lost them."""
    _, a_sleepers, _ = run([_pick_comp("E1", "COMP", [], guests=3)])

    assert _sleepers(a_sleepers) == 3


def test_a_comp_room_is_still_counted_as_a_room(run):
    """It always was. The room and its guests must now agree."""
    anf_rmsold, _, _ = run([_pick_comp("E1", "COMP", [], guests=3)])

    assert anf_rmsold["room_sold"].sum() == 1


# --- what must not change ---

def test_a_paid_room_still_counts_its_guests_once(run):
    _, a_sleepers, _ = run([_pick_comp("E1", "DIRECTNC", _accom(100.0), guests=2)])

    assert _sleepers(a_sleepers) == 2


def test_two_revenue_lines_on_one_night_do_not_double_the_guests(run):
    """Guests belong to the room-night. Summing per revenue row would count them twice."""
    two = _accom(60.0) + [{"RevenueTypeLongDescription": "Food", "AmountBeforeTax": 10.0}]
    _, a_sleepers, _ = run([_pick_comp("E1", "DIRECTNC", two, guests=2)])

    assert _sleepers(a_sleepers) == 2


def test_two_accommodation_lines_on_one_night_do_not_double_the_guests(run):
    _, a_sleepers, _ = run([_pick_comp("E1", "DIRECTNC", _accom(30.0) + _accom(30.0), guests=2)])

    assert _sleepers(a_sleepers) == 2


def test_a_food_only_room_night_still_contributes_its_guests(run):
    """Same shape as comp: no accommodation line, but the room is occupied."""
    food = [{"RevenueTypeLongDescription": "Food", "AmountBeforeTax": 10.0}]
    _, a_sleepers, _ = run([_pick_comp("E1", "OTAC", food, guests=2)])

    assert _sleepers(a_sleepers) == 2


def test_a_future_night_is_not_counted_as_an_actual(run):
    """a_sleepers is actuals only: stay_date == as_of. The pinned as_of is 2026-05-10."""
    _, a_sleepers, _ = run([_pick_comp("E1", "DIRECTNC", _accom(100.0),
                                  arrival="2026-06-01", departure="2026-06-02")])

    assert _sleepers(a_sleepers) == 0


def test_every_room_night_of_a_mixed_night_is_counted(run):
    """Comp plus paid on the same night: 3 + 2 + 1 guests across three rooms."""
    _, a_sleepers, _ = run([
        _pick_comp("E1", "COMP", [], guests=3),
        _pick_comp("E2", "DIRECTNC", _accom(100.0), guests=2),
        _pick_comp("E3", "HOUSEUSE", [], guests=1),
    ])

    assert _sleepers(a_sleepers) == 6


def test_forecast_revenue_is_untouched_by_the_sleepers_change(run):
    """f_rev still comes off Accommodation rows only - a comp room adds no revenue."""
    _, _, f_rev = run([_pick_comp("E1", "COMP", [], guests=3),
                       _pick_comp("E2", "DIRECTNC", _accom(100.0), guests=2)])

    assert f_rev["revenue_net"].sum() == 0.0, "no future nights exist in this fixture"


# ---- never_arrived ----
# the PMS drops a booking from the day's figures once its arrival has passed and it never
# reached a checked-in status. FSLAKE BQ83270 was cancelled with no event, and held a room for

SITE_NEVER, GROUP_NEVER = "FSRIVER", "FSH"
YEAR_NEVER = 2026
BOOKED = "2026-05-01"
ARRIVE, LEAVE_NEVER = "2026-05-10", "2026-05-11"
AFTER, BEFORE = datetime(2026, 5, 20), pd.Timestamp("2026-05-05")

# the PMS's ids with this site's labels. 103/104/2000/2100 mean the room was taken;
# the rest are pre-arrival. The labels are deliberately not the ones FSLAKE uses.
KNOWN = [(1, "CONF"), (3, "Guaranteed"), (9002, "GTENT"), (9003, "GPROV"), (9004, "GConf"),
         (103, "RES"), (104, "CHKO"), (2100, "OCC"), (2000, "ROS")]


def _pick_never(status) -> dict:
    return {
        "time": f"{BOOKED}T10:00:00Z",
        "data.SiteId": SITE_NEVER,
        "data.EntityId": "E1",
        "data.Reference": "BR1",
        "data.RoomPick.RoomBlockRef": "None",
        "data.RoomPick.BookingType": "Bedroom",
        "data.RoomPick.StatusCode": status,
        "data.RoomPick.MediaSource": "WEB",
        "data.RoomPick.CancellationDateUtc": "None",
        "data.RoomPick.RateLines": [{
            "From": ARRIVE, "To": LEAVE_NEVER, "RatePlanCode": "RACK",
            "MarketSegment": "DIRECT", "Guests": {"Adults": 2},
            "Revenue": [{"RevenueTypeLongDescription": "Accommodation",
                         "AmountBeforeTax": 100.0}],
        }],
    }


@pytest.fixture
def rooms_on(monkeypatch):
    """Rooms sold for the arrival night, as seen from one as_of snapshot."""
    monkeypatch.setattr(config, "as_of_date", AFTER)
    monkeypatch.setattr(config, "this_year", datetime(YEAR_NEVER, 1, 1))

    def _go(status, as_of):
        api = object.__new__(PMSTransform)
        api.cleaned_df = {
            f"{GROUP_NEVER}_{SITE_NEVER}_roompicks": pd.DataFrame([_pick_never(status)]),
            f"{GROUP_NEVER}_{SITE_NEVER}_statuscodes": pd.DataFrame(
                KNOWN, columns=["data.Details.StatusCodeId", "data.Details.Code"]),
        }
        anf_rmsold, _, _ = api.roompicks(GROUP_NEVER, SITE_NEVER, empty_f_block(), YEAR_NEVER)
        if anf_rmsold.empty:
            return 0
        anf_rmsold["as_of"] = pd.to_datetime(anf_rmsold["as_of"])
        anf_rmsold["stay_date"] = pd.to_datetime(anf_rmsold["stay_date"])
        night = anf_rmsold[(anf_rmsold["as_of"] == pd.Timestamp(as_of)) &
                           (anf_rmsold["stay_date"] == pd.Timestamp(ARRIVE))]
        return int(night["room_sold"].sum())

    return _go


# --- the defect ---

def test_a_booking_that_never_checked_in_is_dropped_once_arrival_has_passed(rooms_on):
    assert rooms_on("CONF", AFTER) == 0


# --- what the rule must not touch ---

def test_the_same_booking_still_counts_while_its_arrival_is_ahead(rooms_on):
    """Before arrival there is nothing odd about being Confirmed - the forecast needs it."""
    assert rooms_on("CONF", BEFORE) == 1


@pytest.mark.parametrize("status", ["RES", "CHKO", "OCC"])
def test_a_guest_who_arrived_is_still_counted(rooms_on, status):
    """RES is Resident, not reserved: the guest is in house."""
    assert rooms_on(status, AFTER) == 1


@pytest.mark.parametrize("status", ["Guaranteed", "GTENT", "GPROV", "GConf"])
def test_every_other_pre_arrival_status_is_dropped_too(rooms_on, status):
    """These labels read like confirmations but carry pre-arrival ids."""
    assert rooms_on(status, AFTER) == 0


def test_a_no_show_loses_its_later_rate_lines_too(monkeypatch):
    """Two one-night rate lines: judged line by line, the second line's start was still
    ahead, so the no-show's second night stayed on the books. The booking arrives once."""
    monkeypatch.setattr(config, "as_of_date", AFTER)
    monkeypatch.setattr(config, "this_year", datetime(YEAR_NEVER, 1, 1))
    pick = _pick_never("CONF")
    line = pick["data.RoomPick.RateLines"][0]
    pick["data.RoomPick.RateLines"] = [line, {**line, "From": LEAVE_NEVER, "To": "2026-05-12"}]
    api = object.__new__(PMSTransform)
    api.cleaned_df = {
        f"{GROUP_NEVER}_{SITE_NEVER}_roompicks": pd.DataFrame([pick]),
        f"{GROUP_NEVER}_{SITE_NEVER}_statuscodes": pd.DataFrame(
            KNOWN, columns=["data.Details.StatusCodeId", "data.Details.Code"]),
    }
    anf_rmsold, _, _ = api.roompicks(GROUP_NEVER, SITE_NEVER, empty_f_block(), YEAR_NEVER)
    anf_rmsold["as_of"] = pd.to_datetime(anf_rmsold["as_of"])
    anf_rmsold["stay_date"] = pd.to_datetime(anf_rmsold["stay_date"])
    as_of_arrival = anf_rmsold[anf_rmsold["as_of"] == pd.Timestamp(ARRIVE)]

    assert as_of_arrival.empty, "neither night counts once the arrival day closed without a check-in"
    assert len(anf_rmsold[anf_rmsold["as_of"] == pd.Timestamp("2026-05-09")]) == 2, "both count before arrival"
