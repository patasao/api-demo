"""The Daily Operations Report engine: row structure and the Today / MTD / YTD grid.

Rows mirror the workbook's DORDetail sheet, not ReportConfig!H - that column is only the
service-charge list and omits Taxes, Tips and Collections entirely.

Actuals come from the eod pivot (net for revenue, gross for Tips and Collections, tax for
the two VAT lines). Budget comes from monthly_budget by eod_segment, spread flat across the
month. A line with no budget row reads blank, so "no budget set" stays distinct from zero.
"""

from datetime import date
from typing import NamedTuple, Optional

import pandas as pd

from dashboard.core import periods

SECTION, AVAIL, EOD, TAX, SUM, RATIO, INPUT = "section", "avail", "eod", "tax", "sum", "ratio", "input"
KINDS = (SECTION, AVAIL, EOD, TAX, SUM, RATIO, INPUT)

ROOMS_MAJORS = ("Room Revenues", "Other Room Revenues", "Day Use Room")
# Ledger movements, not revenue. Their tax must stay out of the two VAT lines.
TAX_ROWS = ("Taxes & VAT (Rooms)", "Taxes & VAT (F&B & Others)",
            "Total Taxes & VAT", "Total Tax & VAT")

# Not revenue, so their tax never belongs on the two VAT lines.
NON_REVENUE_MAJORS = ("Collections", "Tips & Service Charge", "Spa Deposit")

# Budget sources
BG_NONE, BG_SEGMENT, BG_RNS, BG_ACCOM, BG_DERIVED = "none", "segment", "rns", "accom", "derived"

# Ledger reconciliation rows are movements, not budgeted lines. Without this they would
# inherit the revenue budget through their SUM members.
NO_BUDGET_ROWS = ("Total Collections", "Total Spa Deposit", "Changes in Posting Journal",
                  "Changes in Advance Deposit", "Changes in Guest Ledger", "Net Movement")

PERIODS = ("Today", "MTD", "YTD")
MEASURES = ("Actual", "%", "Budget", "Variance")


class Row(NamedTuple):
    label: str
    kind: str
    arg: str = ""
    measure: str = "net"
    budget: str = BG_NONE
    budget_key: str = ""
    plus: tuple = ()
    minus: tuple = ()
    over: tuple = ()
    pct_of: str = ""
    indent: int = 0


def _s(label):
    return Row(label, SECTION)


def _eod(label, *, measure="net", budget=BG_SEGMENT, indent=1):
    return Row(label, EOD, arg=label, measure=measure, budget=budget,
               budget_key=label, indent=indent)


def _total(label, plus, *, minus=(), budget=BG_NONE, budget_key="", indent=1):
    return Row(label, SUM, plus=tuple(plus), minus=tuple(minus), budget=budget,
               budget_key=budget_key or label, indent=indent)


def _ratio(label, plus, over, *, indent=1):
    return Row(label, RATIO, plus=tuple(plus), over=tuple(over), indent=indent)


OTHER_ROOM = ["Cancellation Charge", "Non-Arrival/No Show", "Misc. Room(s) Revenue",
              "Misc.H/Housekeeping", "Misc. Others"]
FOOD = ["Food (Breakfast)", "Food (Lunch)", "Food (Dinner)"]
BEVERAGE = ["Beverage (Breakfast)", "Beverage (Lunch)", "Beverage (Dinner)"]
OTHER_FB = ["Room Service & Minibar", "Other F&B Revenue", "Rebate F&B Revenue",
            "Room Hire", "Package Profit & Others", "F&B Discount & Allowance"]
PHONES = ["Local Call", "Domestic Call", "Overseas Call", "Long Distance Call"]
MISC = ["Laundry", "Limousine", "Car Park"]
BUSINESS = ["Facsimile (Copies/Scan/Fax)", "HSIA Pre-Paid Card / Telecom", "Computer Hire",
            "Internet Charge", "Postage/Shipping", "Courier Service", "Equipment Rental",
            "Secretarial Service", "Typing Service", "Other Business Centre Revenue"]
SPA = ["Massage & Treatment", "Spa Package", "Spa Membership", "Spa Course",
       "Spa Retail & Merchandise", "Day Use & Hotel Access", "Class/Instructor",
       "Spa Food", "Spa Beverage", "Other Spa Revenue"]
OTHER_INCOME = ["Shop Rental", "Guest Internet", "Internet Received", "Food Panda",
                "External Restaurant", "Rental", "Miscellaneous Others"]
SPA_DEPOSIT = ["Future Payment Deposit", "Gift Voucher Purchase",
               "Spa Deposit Redeemed", "Spa Gift Voucher Redeemed"]
COLLECTIONS = ["Cash", "Cash POS", "BACS", "Credit Card", "Direct Debit", "City Ledger",
               "Tele / Bank Transfer / Others", "Guest Advanced Paid Out/Barter"]

DEPARTMENT_TOTALS = ["Total Room Revenues", "Day Use Charge", "Total F&B Revenues",
                     "Total Telephone Revenues", "Total Misc Revenues",
                     "Total Business Centre Revenues", "Total Spa Revenues",
                     "Total Other Revenues"]
NON_ROOM_TOTALS = ["Total F&B Revenues", "Total Telephone Revenues", "Total Misc Revenues",
                   "Total Business Centre Revenues", "Total Spa Revenues",
                   "Total Other Revenues"]

# Lines whose budget feeds the room service-charge line, and the other one.
SVC_ROOM_LINES = ["Rooms Charge", "Rooms Charge Manual", "Extra Bed",
                  "Rebate Room Charge"] + OTHER_ROOM
SVC_OTHER_LINES = FOOD + BEVERAGE + OTHER_FB + PHONES + MISC + BUSINESS + SPA + OTHER_INCOME


def _rows() -> list:
    r = [
        _s("Room Statistics"),
        Row("Rooms Occupied", AVAIL, arg="room_sold", budget=BG_RNS,
            pct_of="Room Available", indent=1),
        Row("Complimentary", AVAIL, arg="comp", pct_of="Total rooms", indent=1),
        Row("House-use", AVAIL, arg="house_use", pct_of="Total rooms", indent=1),
        Row("Out of Order (OOO)", AVAIL, arg="ooo", pct_of="Total rooms", indent=1),
        Row("Total rooms", AVAIL, arg="total_stock", budget=BG_SEGMENT,
            budget_key="Room Available", indent=1),
        Row("No. Guests In-House", AVAIL, arg="sleepers", budget=BG_SEGMENT,
            budget_key="No. Guests In-House", indent=1),
        # Budgets derived from Total rooms, so these compute last and display earlier.
        Row("Vacant", AVAIL, arg="vacant", budget=BG_DERIVED, pct_of="Total rooms", indent=1),
        Row("Room Available", AVAIL, arg="rooms_available", budget=BG_DERIVED,
            pct_of="Total rooms", indent=1),

        _s("Room Revenues"),
        Row("Rooms Charge", EOD, arg="Rooms Charge", budget=BG_ACCOM, indent=1),
        _eod("Rooms Charge Manual"),
        _eod("Extra Bed"),
        _eod("Rebate Room Charge"),
        _total("Total Room Charge",
               ["Rooms Charge", "Rooms Charge Manual", "Extra Bed", "Rebate Room Charge"]),

        _s("Other Room Revenues"),
        *[_eod(x) for x in OTHER_ROOM],
        _total("Total Other Room Revenues", OTHER_ROOM),
        _eod("Room Less Discount & Allowance", budget=BG_NONE),
        _total("Total Room Revenues", ["Total Room Charge", "Total Other Room Revenues"],
               minus=["Room Less Discount & Allowance"], indent=0),

        _s("Day Use Rooms"),
        _eod("No. of Day Use Room", budget=BG_NONE),
        _eod("Day Use Charge"),
        _ratio("Avg. Day Use Rate", ["Day Use Charge"], ["No. of Day Use Room"]),

        _s("Food & Beverage Revenues"),
        *[_eod(x, budget=BG_NONE) for x in FOOD],
        _total("Total Food Revenues", FOOD, budget=BG_SEGMENT),
        *[_eod(x, budget=BG_NONE) for x in BEVERAGE],
        _total("Total Beverage Revenues", BEVERAGE, budget=BG_SEGMENT),
        *[_eod(x) for x in OTHER_FB],
        _total("Total Other F&B Revenues", OTHER_FB),
        _total("Total F&B Revenues",
               ["Total Food Revenues", "Total Beverage Revenues",
                "Total Other F&B Revenues"], indent=0),

        _s("Telephones"),
        *[_eod(x) for x in PHONES],
        _total("Total Telephone Revenues", PHONES, indent=0),

        _s("Miscellaneous Revenues"),
        *[_eod(x) for x in MISC],
        _total("Total Misc Revenues", MISC, indent=0),

        _s("Business Centre"),
        *[_eod(x) for x in BUSINESS],
        _total("Total Business Centre Revenues", BUSINESS, indent=0),

        _s("Spa Revenues"),
        *[_eod(x) for x in SPA],
        _total("Total Spa Revenues", SPA, indent=0),

        _s("Other Income"),
        *[_eod(x) for x in OTHER_INCOME],
        _total("Total Other Revenues", OTHER_INCOME, indent=0),

        _total("Sub Total Revenue", DEPARTMENT_TOTALS, indent=0),

        _s("Taxes, VAT & Service Charge"),
        Row("Taxes & VAT (Rooms)", TAX, arg="rooms", budget=BG_DERIVED, indent=1),
        Row("Taxes & VAT (F&B & Others)", TAX, arg="other", budget=BG_DERIVED, indent=1),
        _total("Total Taxes & VAT", ["Taxes & VAT (Rooms)", "Taxes & VAT (F&B & Others)"]),
        _eod("Credit Card Surcharge", measure="gross", budget=BG_NONE),

        _s("Tips & Service Charge"),
        _eod("Accrued Tips", measure="gross", budget=BG_NONE),
        Row("Service Charge (Rooms)", EOD, arg="Service Charge (Rooms)", measure="gross",
            budget=BG_DERIVED, indent=1),
        Row("Service Charge (Others)", EOD, arg="Service Charge (Others)", measure="gross",
            budget=BG_DERIVED, indent=1),
        _total("Total Tips & Service Charge",
               ["Accrued Tips", "Service Charge (Rooms)", "Service Charge (Others)"]),

        # Service charge is earned, tips are collected for staff, so only SVC joins it.
        _total("Grand Total Revenue (Inc. SVC & Tax)",
               ["Sub Total Revenue", "Total Taxes & VAT",
                "Service Charge (Rooms)", "Service Charge (Others)"], indent=0),

        _s("Collections (Gross)"),
        *[_eod(x, measure="gross", budget=BG_NONE) for x in COLLECTIONS],
        _total("Total Collections", COLLECTIONS, indent=0),

        _s("Spa Deposit (Gross)"),
        *[_eod(x, measure="gross", budget=BG_NONE) for x in SPA_DEPOSIT],
        _total("Total Spa Deposit", SPA_DEPOSIT, indent=0),

        _total("Changes in Posting Journal",
               ["Grand Total Revenue (Inc. SVC & Tax)", "Total Collections"], indent=0),
        Row("Changes in Advance Deposit", INPUT, indent=0),
        _total("Changes in Guest Ledger",
               ["Changes in Posting Journal", "Changes in Advance Deposit"], indent=0),
        _total("Net Movement", ["Changes in Guest Ledger"], minus=["Total Collections"], indent=0),
    ]
    return r


ROWS = _rows()

# The ARR ratios reference Total Room Revenues, so they are appended after it exists.
ARR_ROWS = [
    _ratio("ARR W/O Service Charge", ["Total Room Revenues"], ["Rooms Occupied"], indent=0),
    _ratio("ARR With Service Charge",
           ["Total Room Revenues", "Service Charge (Rooms)"], ["Rooms Occupied"], indent=0),
    _ratio("ARR Gross (With SVC & Tax)",
           ["Total Room Revenues", "Taxes & VAT (Rooms)", "Service Charge (Rooms)"],
           ["Rooms Occupied"], indent=0),
    _ratio("ARR With Day Use", ["Day Use Charge", "Total Room Revenues"],
           ["Rooms Occupied", "No. of Day Use Room"], indent=0),
]
ROWS = ROWS + ARR_ROWS

# ARR must compute after Total Room Revenues, but the workbook shows it right below the room
# statistics, so display order is kept separate from compute order.
_ARR_AFTER_STATS = ["ARR W/O Service Charge", "ARR With Service Charge"]
_ARR_AFTER_DAYUSE = ["ARR Gross (With SVC & Tax)", "ARR With Day Use"]
# label -> rows to place immediately after it
_AFTER = {"Complimentary": ["Vacant"], "House-use": ["Room Available"],
          "No. Guests In-House": _ARR_AFTER_STATS,
          "Avg. Day Use Rate": _ARR_AFTER_DAYUSE}


def _display_order() -> list:
    moved = {x for group in _AFTER.values() for x in group}
    order = []
    for row in ROWS:
        if row.label in moved:
            continue
        order.append(row.label)
        order.extend(_AFTER.get(row.label, []))
    return order


DISPLAY_ORDER = _display_order()

SUMMARY = [
    ("Total Room Charge", "Total Room Charge"),
    ("Other Room Revenue", "Total Other Room Revenues"),
    ("Total Room Revenue", "Total Room Revenues"),
    ("Food Revenues", "Total Food Revenues"),
    ("Beverage Revenues", "Total Beverage Revenues"),
    ("Other F&B Revenue", "Total Other F&B Revenues"),
    ("Total F&B Revenue", "Total F&B Revenues"),
    ("Telephone", "Total Telephone Revenues"),
    ("Laundry", "Laundry"),
    ("Limousine", "Limousine"),
    ("Car Park", "Car Park"),
    ("Business Centre", "Total Business Centre Revenues"),
    ("Total Spa Revenue", "Total Spa Revenues"),
    ("Other Income", "Total Other Revenues"),
    ("Sub Total Revenue", "Sub Total Revenue"),
    ("Total Tax & VAT", "Total Taxes & VAT"),
    ("Total Tips & Service Charge", "Total Tips & Service Charge"),
    ("Grand Total Revenue", "Grand Total Revenue (Inc. SVC & Tax)"),
    # Money taken rather than earned, so it follows the revenue total.
    ("Collections (Gross)", "Total Collections"),
    ("Spa Deposit (Gross)", "Total Spa Deposit"),
]


def _ranges(as_of: date, fy_start_month: int) -> dict:
    month_start, _ = periods.mtd_range(as_of)
    fiscal = periods.fiscal_year_start(as_of, fy_start_month)
    return {"Today": (as_of, as_of), "MTD": (month_start, as_of), "YTD": (fiscal, as_of)}


def _eod_slice(eod: pd.DataFrame, lo: date, hi: date) -> pd.DataFrame:
    if eod is None or eod.empty:
        return eod if eod is not None else pd.DataFrame()
    return eod[eod["stay_date"].between(pd.Timestamp(lo), pd.Timestamp(hi))]


def _avail_totals(av: pd.DataFrame, lo: date, hi: date) -> dict:
    cols = ["room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    if av is None or av.empty:
        base = {c: 0 for c in cols}
    else:
        part = av[av["stay_date"].between(pd.Timestamp(lo), pd.Timestamp(hi))]
        base = {c: (part[c].sum() if not part.empty else 0) for c in cols}
    base["ooo"] = base["dfs"] + base["roos"]
    base["rooms_available"] = base["total_stock"] - base["ooo"]
    base["vacant"] = (base["total_stock"] - base["room_sold"] - base["comp"]
                      - base["house_use"] - base["ooo"])
    return base


def _clean(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _sum_segment(part: pd.DataFrame, segment: str, measure: str) -> float:
    if part is None or part.empty:
        return 0.0
    hit = part[_clean(part["segment"]) == segment.strip()]
    return float(hit[measure].sum()) if not hit.empty else 0.0


def _sum_tax(part: pd.DataFrame, which: str) -> float:
    """Revenue tax only: the two VAT lines split rooms from everything else that is revenue."""
    if part is None or part.empty:
        return 0.0
    major = _clean(part["major_segment"])
    revenue = part[~major.isin(NON_REVENUE_MAJORS)]
    if revenue.empty:
        return 0.0
    is_room = _clean(revenue["major_segment"]).isin(ROOMS_MAJORS)
    hit = revenue[is_room] if which == "rooms" else revenue[~is_room]
    return float(hit["tax"].sum()) if not hit.empty else 0.0


def _budget_lookup(bud: pd.DataFrame, month: date, key: str) -> Optional[float]:
    """None when the line has no budget row at all - blank, not zero."""
    if bud is None or bud.empty:
        return None
    hit = bud[(bud["month"] == pd.Timestamp(periods.month_start(month)))
              & (bud["eod_segment"] == key)]
    if hit.empty:
        return None
    return float(hit["monthly_budget"].sum())


def _budget_field(bud: pd.DataFrame, month: date, field: str) -> Optional[float]:
    if bud is None or bud.empty:
        return None
    hit = bud[bud["month"] == pd.Timestamp(periods.month_start(month))]
    if hit.empty:
        return None
    return float(hit[field].sum())


def _prior_months(bud: pd.DataFrame, fiscal: date, month: date, key: str,
                  field: Optional[str] = None) -> float:
    if bud is None or bud.empty:
        return 0.0
    m = ((bud["month"] >= pd.Timestamp(fiscal))
         & (bud["month"] < pd.Timestamp(periods.month_start(month))))
    if field is None:
        m &= bud["eod_segment"] == key
        col = "monthly_budget"
    else:
        col = field
    hit = bud[m]
    return float(hit[col].sum()) if not hit.empty else 0.0


def build(eod: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame, as_of: date,
          fy_start_month: int, cfg, *, advance_deposit: Optional[dict] = None,
          missing_budget_as_zero: bool = False) -> pd.DataFrame:
    """The Today / MTD / YTD grid over the full DOR row structure.

    `missing_budget_as_zero` reports an absent budget line as 0 so a variance can still be
    computed, which is what the DOR tab wants. The engine keeps the distinction either way.
    """
    ranges = _ranges(as_of, fy_start_month)
    fiscal = periods.fiscal_year_start(as_of, fy_start_month)
    days = periods.days_in_month(as_of)
    elapsed = as_of.day
    deposits = advance_deposit or {}

    columns = pd.MultiIndex.from_tuples([(p, m) for p in PERIODS for m in MEASURES])
    grid = pd.DataFrame(index=DISPLAY_ORDER, columns=columns, dtype=float)

    actual = {p: {} for p in PERIODS}
    budget = {p: {} for p in PERIODS}

    for period in PERIODS:
        lo, hi = ranges[period]
        part = _eod_slice(eod, lo, hi)
        stats = _avail_totals(av, lo, hi)
        a, b = actual[period], budget[period]

        for row in ROWS:
            if row.kind == SECTION:
                continue
            a[row.label] = _actual_for(row, part, stats, deposits.get(period, 0.0), a,
                                       cfg.show_vat)
            b[row.label] = _budget_for(row, bud, as_of, fiscal, days, elapsed,
                                       period, cfg, b)

    for period in PERIODS:
        lo, hi = ranges[period]
        stats = _avail_totals(av, lo, hi)
        for row in ROWS:
            if row.kind == SECTION:
                grid.loc[row.label] = pd.NA
                continue
            act = actual[period][row.label]
            bg = budget[period][row.label]
            if bg is None and missing_budget_as_zero:
                bg = 0.0
            grid.loc[row.label, (period, "Actual")] = act
            grid.loc[row.label, (period, "Budget")] = bg if bg is not None else pd.NA
            grid.loc[row.label, (period, "Variance")] = (
                act - bg if bg is not None else pd.NA)
            if row.pct_of:
                denom = actual[period].get(row.pct_of, 0)
                grid.loc[row.label, (period, "%")] = act / denom if denom else 0
            else:
                grid.loc[row.label, (period, "%")] = pd.NA

    grid.attrs["sections"] = [r.label for r in ROWS if r.kind == SECTION]
    grid.attrs["indent"] = {r.label: r.indent for r in ROWS}
    return grid


def _actual_for(row: Row, part: pd.DataFrame, stats: dict, deposit: float, done: dict,
                show_vat: bool = True):
    if row.kind == AVAIL:
        return float(stats.get(row.arg, 0))
    if row.kind == EOD:
        return _sum_segment(part, row.arg, row.measure)
    if row.kind == TAX:
        # Switched off means not applicable, so the grand total must not carry it.
        return _sum_tax(part, row.arg) if show_vat else 0.0
    if row.kind == INPUT:
        return float(deposit or 0.0)
    if row.kind == SUM:
        return (sum(done.get(x, 0) for x in row.plus)
                - sum(done.get(x, 0) for x in row.minus))
    if row.kind == RATIO:
        num = sum(done.get(x, 0) for x in row.plus)
        den = sum(done.get(x, 0) for x in row.over)
        return num / den if den else 0.0
    return 0.0


def _budget_for(row: Row, bud, as_of, fiscal, days, elapsed, period, cfg, done: dict):
    if row.label in NO_BUDGET_ROWS or row.kind == INPUT:
        return None

    if row.kind == RATIO:
        # Workbook E14 = E37/E5: the budget ratio of the budget parts.
        num = [done.get(x) for x in row.plus]
        den = [done.get(x) for x in row.over]
        if all(v is None for v in num) or all(v is None for v in den):
            return None
        bottom = sum(v or 0 for v in den)
        return (sum(v or 0 for v in num) / bottom) if bottom else 0.0

    if row.kind == SUM and row.budget == BG_NONE:
        parts = [done.get(x) for x in row.plus] + [done.get(x) for x in row.minus]
        if all(p is None for p in parts):
            return None
        return (sum(done.get(x) or 0 for x in row.plus)
                - sum(done.get(x) or 0 for x in row.minus))

    if row.budget == BG_NONE:
        return None

    if row.budget == BG_DERIVED:
        return _derived_budget(row, cfg, done)

    monthly = _monthly_budget(row, bud, as_of)
    if monthly is None:
        return None
    daily = monthly / days
    if period == "Today":
        return daily
    if period == "MTD":
        return daily * elapsed
    prior = _prior_budget(row, bud, fiscal, as_of)
    return daily * elapsed + prior


def _monthly_budget(row: Row, bud, as_of):
    if row.budget == BG_RNS:
        return _budget_field(bud, as_of, "monthly_budget_rns")
    if row.budget == BG_ACCOM:
        value = _budget_field(bud, as_of, "monthly_budget_accom")
        return value
    return _budget_lookup(bud, as_of, row.budget_key or row.label)


def _prior_budget(row: Row, bud, fiscal, as_of) -> float:
    if row.budget == BG_RNS:
        return _prior_months(bud, fiscal, as_of, "", field="monthly_budget_rns")
    if row.budget == BG_ACCOM:
        return _prior_months(bud, fiscal, as_of, "", field="monthly_budget_accom")
    return _prior_months(bud, fiscal, as_of, row.budget_key or row.label)


def _derived_budget(row: Row, cfg, done: dict):
    """Tax lines are revenue budget x VAT; service charge is a sumproduct of the rates."""
    if row.label == "Taxes & VAT (Rooms)":
        base = done.get("Total Room Revenues")
        return (base or 0) * cfg.vat_accom
    if row.label == "Taxes & VAT (F&B & Others)":
        base = sum(done.get(x) or 0 for x in NON_ROOM_TOTALS)
        return base * cfg.vat_other
    if row.label == "Service Charge (Rooms)":
        return sum((done.get(x) or 0) * cfg.svc_rate_for(x) for x in SVC_ROOM_LINES)
    if row.label == "Service Charge (Others)":
        return sum((done.get(x) or 0) * cfg.svc_rate_for(x) for x in SVC_OTHER_LINES)
    if row.label == "Vacant":
        return (done.get("Total rooms") or 0) - (done.get("Rooms Occupied") or 0)
    if row.label == "Room Available":
        return (done.get("Rooms Occupied") or 0) + (done.get("Vacant") or 0)
    return None


DISPLAYED_SEGMENTS = {r.arg for r in ROWS if r.kind == EOD and r.arg}


def unaccounted(eod: pd.DataFrame, as_of: date, fy_start_month: int) -> list:
    """eod money landing in a segment no DOR row displays - the silent-loss guard."""
    if eod is None or eod.empty:
        return []
    fiscal = periods.fiscal_year_start(as_of, fy_start_month)
    part = _eod_slice(eod, fiscal, as_of)
    if part.empty:
        return []

    out = []
    labels = _clean(part["segment"]).replace({"": "(unmapped)"})
    grouped = part.groupby(labels, dropna=False)
    for segment, rows in grouped:
        if segment in DISPLAYED_SEGMENTS:
            continue
        net, gross, tax = rows["net"].sum(), rows["gross"].sum(), rows["tax"].sum()
        if abs(net) < 0.005 and abs(gross) < 0.005 and abs(tax) < 0.005:
            continue
        major = rows["major_segment"].dropna().unique()
        # Tax is displayed through the two VAT lines regardless of segment.
        if abs(net) < 0.005 and abs(gross) < 0.005:
            continue
        out.append({"segment": str(segment), "major_segment": ", ".join(map(str, major)),
                    "net": float(net), "gross": float(gross)})
    return sorted(out, key=lambda d: -abs(d["net"]))


def build_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """Department-level roll-up, every figure taken straight from the detail."""
    rows = [label for label, _ in SUMMARY]
    out = pd.DataFrame(index=rows, columns=grid.columns, dtype=float)
    for label, source in SUMMARY:
        if source in grid.index:
            out.loc[label] = grid.loc[source]
    return out
