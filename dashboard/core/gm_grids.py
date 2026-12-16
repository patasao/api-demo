"""The typed-in tables on the GM Email, as laid out in the UK master template.

Pure data: no Streamlit and no network, so the shapes and sums can be tested on their own.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import pandas as pd

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

TEXT = "text"
MONEY = "money"
DATE = "date"
DAYS = "days"
PCT = "pct"

BANDS = ((90, "90+ days"), (60, "61-90 days"), (30, "31-60 days"))
UNDER = "Under 30 days"
TOTAL = "Total"


@dataclass(frozen=True)
class Grid:
    """One section: its columns, how many lines it offers, and what is worked out."""

    key: str
    number: str
    title: str
    rows: int
    columns: tuple
    computed: tuple = ()
    totals: tuple = ()
    note: str = ""

    @property
    def names(self) -> list:
        return [name for name, _ in self.columns]

    @property
    def kinds(self) -> dict:
        return dict(self.columns)

    @property
    def entered(self) -> list:
        """The columns a person fills in; the rest are worked out from them."""
        return [n for n in self.names if n not in self.computed]


FRIDGE = Grid(
    key="fridge", number="5", title="Fridge Sales", rows=4,
    columns=(("Fridge / location", TEXT), ("Net sales this week", MONEY),
             ("Comments / actions", TEXT), ("Net sales last week", MONEY),
             ("Variance", MONEY), ("Variance %", PCT)),
    computed=("Variance", "Variance %"),
    totals=("Net sales this week", "Net sales last week", "Variance"),
)

JEWELLERY = Grid(
    key="jewellery", number="6", title="Jewellery Weekly Sales", rows=4,
    columns=(("Tenant / shop", TEXT), ("Net sales this week", MONEY),
             ("Comments / actions", TEXT), ("Net sales last week", MONEY),
             ("Variance", MONEY), ("Variance %", PCT)),
    computed=("Variance", "Variance %"),
    totals=("Net sales this week", "Net sales last week", "Variance"),
)

CHARGEBACKS = Grid(
    key="chargebacks", number="7", title="Chargebacks and Refunds", rows=8,
    columns=(("Date", DATE), ("Booking ref", TEXT), ("Reason", TEXT), ("Type", TEXT),
             ("Amount", MONEY), ("Status", TEXT), ("Action taken / next step", TEXT)),
    totals=("Amount",),
)

OUT_OF_ORDER = Grid(
    key="out_of_order", number="8", title="Out of Order Rooms", rows=7,
    columns=(("Room no.", TEXT), ("Date out of order", DATE),
             ("Description of issue", TEXT), ("Work required", TEXT),
             ("Contractor / who", TEXT), ("Estimated cost", MONEY), ("Status", TEXT),
             ("Expected back online", DATE), ("Days out of order", DAYS)),
    computed=("Days out of order",),
)

AGED = Grid(
    key="aged_debtors", number="9",
    title="Outstanding 30+ Days — NRAs and Aged Debtors", rows=10,
    columns=(("Account / company", TEXT), ("Type", TEXT), ("Invoice ref", TEXT),
             ("Invoice date", DATE), ("Amount outstanding", MONEY),
             ("Reason outstanding", TEXT), ("Action being taken", TEXT),
             ("Next action date", DATE), ("Days outstanding", DAYS),
             ("Ageing band", TEXT)),
    computed=("Days outstanding", "Ageing band"),
    totals=("Amount outstanding",),
    note="Days outstanding is counted back from the date of this report.",
)

GRIDS = [FRIDGE, JEWELLERY, CHARGEBACKS, OUT_OF_ORDER, AGED]
BY_KEY = {g.key: g for g in GRIDS}


def _blank_value(kind: str):
    return "" if kind in (TEXT,) else None


def blank(grid: Grid) -> pd.DataFrame:
    """An empty grid of the template's own size."""
    data = {name: [_blank_value(kind)] * grid.rows for name, kind in grid.columns}
    return pd.DataFrame(data, columns=grid.names)


def _num(value) -> Optional[float]:
    """A number, or None for anything blank or unreadable."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    try:
        return None if pd.isna(value) else float(value)
    except (TypeError, ValueError):
        return None


def _date(value) -> Optional[date]:
    """A date, or None. Day-first, because that is how the template is typed."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    # A stored date is ISO; a typed one is day-first. Reading ISO day-first turns
    # 2026-11-06 into 11 June, so the shape decides which rule applies.
    iso = bool(ISO_DATE.match(str(value).strip()))
    try:
        stamp = pd.to_datetime(str(value).strip(), dayfirst=not iso, errors="coerce")
    except (TypeError, ValueError):
        return None
    return None if pd.isna(stamp) else stamp.date()


def _band(days) -> str:
    if days is None or pd.isna(days):
        return ""
    for edge, label in BANDS:
        if days > edge:
            return label
    return UNDER


def _sales_variance(frame: pd.DataFrame) -> pd.DataFrame:
    """This week against last week, blank when neither side was filled in."""
    out = frame
    for i in out.index:
        this = _num(out.at[i, "Net sales this week"])
        last = _num(out.at[i, "Net sales last week"])
        if this is None and last is None:
            out.at[i, "Variance"] = None
            out.at[i, "Variance %"] = None
            continue
        out.at[i, "Variance"] = (this or 0.0) - (last or 0.0)
        # No last week means no base to measure against, so no percentage.
        out.at[i, "Variance %"] = (None if not last
                                   else ((this or 0.0) - last) / last)
    return out


def _out_of_order_days(frame: pd.DataFrame) -> pd.DataFrame:
    for i in frame.index:
        start = _date(frame.at[i, "Date out of order"])
        back = _date(frame.at[i, "Expected back online"])
        frame.at[i, "Days out of order"] = (None if start is None or back is None
                                            else (back - start).days)
    return frame


def _ageing(frame: pd.DataFrame, as_of: date) -> pd.DataFrame:
    for i in frame.index:
        invoiced = _date(frame.at[i, "Invoice date"])
        days = None if invoiced is None else (as_of - invoiced).days
        frame.at[i, "Days outstanding"] = days
        frame.at[i, "Ageing band"] = _band(days)
    return frame


def compute(grid: Grid, frame: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """The grid with its worked-out columns filled in. The entered cells are untouched."""
    out = normalise(grid, frame)
    if not grid.computed:
        return out
    if grid.key in (FRIDGE.key, JEWELLERY.key):
        return _sales_variance(out)
    if grid.key == OUT_OF_ORDER.key:
        return _out_of_order_days(out)
    if grid.key == AGED.key:
        return _ageing(out, as_of)
    return out


def normalise(grid: Grid, frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Every column present, in template order, and always the template's row count."""
    out = blank(grid) if frame is None or len(frame) == 0 else frame.copy()
    for name, kind in grid.columns:
        if name not in out.columns:
            out[name] = _blank_value(kind)
    out = out[grid.names]
    if len(out) < grid.rows:
        out = pd.concat([out, blank(grid).iloc[: grid.rows - len(out)]],
                        ignore_index=True)
    return out.reset_index(drop=True)


def with_total(grid: Grid, frame: pd.DataFrame) -> pd.DataFrame:
    """The grid with a Total line under it, for the grids the template totals."""
    out = frame.copy()
    out.index = [str(i + 1) for i in range(len(out))]
    if not grid.totals:
        return out
    row = {}
    for name in grid.names:
        if name in grid.totals:
            values = [_num(v) for v in frame[name]]
            row[name] = sum(v for v in values if v is not None)
        else:
            row[name] = ""
    out.loc[TOTAL] = pd.Series(row)
    return out


def is_empty(grid: Grid, frame: pd.DataFrame) -> bool:
    """True when nobody has typed anything, so the section can be left out."""
    if frame is None or frame.empty:
        return True
    for name in grid.entered:
        for value in frame[name]:
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            if str(value).strip():
                return False
    return True


def apply_edits(frame: pd.DataFrame, state) -> pd.DataFrame:
    """Fold a data editor's unsaved edits back into the grid they came from.

    The editor reports edits by row position, so a position it no longer has is dropped.
    """
    edits = (state or {}).get("edited_rows") if isinstance(state, dict) else None
    if not edits:
        return frame
    out = frame.copy()
    for position, changes in edits.items():
        try:
            row = int(position)
        except (TypeError, ValueError):
            continue
        if row not in out.index:
            continue
        for column, value in (changes or {}).items():
            if column in out.columns:
                out.at[row, column] = value
    return out


def to_json(frame: pd.DataFrame, grid: Optional[Grid] = None) -> str:
    """The entered cells only. A worked-out column would go stale the moment it is saved."""
    keep = grid.entered if grid else list(frame.columns)
    rows = []
    for _, line in frame.iterrows():
        row = {}
        for name in keep:
            value = line.get(name)
            if value is None or (isinstance(value, float) and pd.isna(value)):
                row[name] = ""
            elif isinstance(value, (datetime, date, pd.Timestamp)):
                row[name] = _date(value).isoformat()
            else:
                row[name] = value
        rows.append(row)
    return json.dumps(rows, default=str)


def from_json(text: str, grid: Grid) -> pd.DataFrame:
    """A saved grid, or a blank one when there is nothing readable to read."""
    if not text or not str(text).strip():
        return blank(grid)
    try:
        rows = json.loads(text)
    except (ValueError, TypeError):
        return blank(grid)
    if not isinstance(rows, list) or not rows:
        return blank(grid)
    out = normalise(grid, pd.DataFrame(rows))
    for name, kind in grid.columns:
        if kind in (MONEY, DAYS, PCT):
            out[name] = [_num(v) for v in out[name]]
        elif kind == DATE:
            out[name] = [_date(v) for v in out[name]]
    return out


def _show_money(value) -> str:
    number = _num(value)
    return "" if number is None else f"{number:,.2f}"


def _show_days(value) -> str:
    number = _num(value)
    return "" if number is None else f"{int(number):,}"


def _show_pct(value) -> str:
    number = _num(value)
    return "" if number is None else f"{number:.1%}"


def _show_date(value) -> str:
    when = _date(value)
    return "" if when is None else when.strftime("%d/%m/%Y")


SHOW = {MONEY: _show_money, DAYS: _show_days, PCT: _show_pct, DATE: _show_date}


def for_display(grid: Grid, frame: pd.DataFrame) -> pd.DataFrame:
    """The same grid as text, formatted the way the report reads it."""
    out = frame.copy()
    kinds = grid.kinds
    for name in out.columns:
        show = SHOW.get(kinds.get(name, TEXT))
        if show:
            out[name] = [show(v) for v in out[name]]
        else:
            out[name] = ["" if v is None or (isinstance(v, float) and pd.isna(v))
                         else str(v) for v in out[name]]
    return out
