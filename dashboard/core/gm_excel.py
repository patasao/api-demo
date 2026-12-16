"""The GM Email workbook: the template's GMEmail sheet, filled and handed over.

Only that one sheet travels. The template is built by scripts/build_gm_template.py.
"""

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd
from openpyxl.styles import PatternFill

TEMPLATE = Path(__file__).resolve().parent / "templates" / "gm_email_template.xlsx"
SHEET = "GMEmail"
TITLE_CELL = "B4"

# Section 1. Columns run MTD, OTB, Total, Budget, Variance, in the frame's own order.
OVERVIEW_COLUMNS = ("C", "D", "E", "F", "G")
OVERVIEW_ROWS = {"Rooms Revenue": 9, "Rooms Sold": 10, "ARR": 11,
                 "F&B Revenue": 13, "MOD Revenue": 14}
# The template totals and varies these rows itself, so those cells are left alone.
OVERVIEW_KEEP = {(13, "E"), (13, "G"), (14, "E"), (14, "G")}

# Section 2. Forecast and Budget only: the template works out the variance.
FORECAST_COLUMNS = ("C", "D")
FORECAST_ROWS = {"Rooms": 25, "F&B": 26, "MOD": 27, "Spa": 28}

# Section 3. The day label sits beside its two figures.
WEEK_LABEL_COLUMN = "B"
WEEK_COLUMNS = ("C", "D")
WEEK_FIRST_ROW = 39
# seven days and the week average
WEEK_ROW_COUNT = 8

# Section 4.
PICKUP_COLUMNS = ("C", "D")
PICKUP_FIRST_ROW = 56
PICKUP_ROW_COUNT = 7

# Notes to whoever works in the master workbook. This one is read only and downloaded.
INSTRUCTION_CELLS = ("B1", "B2")
# The template shades these as cells to type into. The dashboard fills them now.
UNSHADE_CELLS = ("D13", "D14")

# Section 9 counts ageing from today, which the template reads off another sheet.
AGEING_ROWS = range(113, 123)
AGEING_COLUMN = "J"
AGEING_SOURCE = "Pickup!$E$3"


class TemplateMissing(Exception):
    """The master template is not where the dashboard expects it."""


def _value(frame: pd.DataFrame, row, column):
    """One cell of a table, or None when the table has no such cell."""
    if row not in frame.index or column not in frame.columns:
        return None
    cell = frame.loc[row, column]
    return None if pd.isna(cell) else cell


def _column_name(frame: pd.DataFrame, index: int):
    """The frame column that belongs in this spreadsheet column, by position."""
    names = list(frame.columns)
    return names[index] if index < len(names) else None


def _write_block(ws, frame: pd.DataFrame, labels, columns, keep=()) -> None:
    """Fill a block of the sheet, blanking every cell the frame has nothing for.

    A cell left alone would keep the template's own formula, which reads a sheet
    that does not travel and so opens as #REF!.
    """
    for label, row in labels:
        for index, column in enumerate(columns):
            if (row, column) in keep:
                continue
            value = (None if label is None
                     else _value(frame, label, _column_name(frame, index)))
            ws[f"{column}{row}"] = value


def _rows_for(frame: pd.DataFrame, first: int, count: int) -> list:
    """(label, row) down a fixed block, with None where the frame has run out."""
    labels = list(frame.index)
    return [(labels[i] if i < len(labels) else None, first + i)
            for i in range(count)]


def _write_overview(ws, frame: pd.DataFrame) -> None:
    _write_block(ws, frame, OVERVIEW_ROWS.items(), OVERVIEW_COLUMNS, OVERVIEW_KEEP)


def _write_forecasts(ws, frame: pd.DataFrame) -> None:
    _write_block(ws, frame, FORECAST_ROWS.items(), FORECAST_COLUMNS)


def _write_week(ws, frame: pd.DataFrame) -> None:
    rows = _rows_for(frame, WEEK_FIRST_ROW, WEEK_ROW_COUNT)
    for label, row in rows:
        ws[f"{WEEK_LABEL_COLUMN}{row}"] = None if label is None else str(label)
    _write_block(ws, frame, rows, WEEK_COLUMNS)


def _write_pickup(ws, frame: pd.DataFrame) -> None:
    _write_block(ws, frame, _rows_for(frame, PICKUP_FIRST_ROW, PICKUP_ROW_COUNT),
                 PICKUP_COLUMNS)


def _fix_ageing(ws, as_of: date) -> None:
    """The ageing formulas counted from another sheet's date cell, which is now gone."""
    literal = f"DATE({as_of.year},{as_of.month},{as_of.day})"
    for row in AGEING_ROWS:
        cell = ws[f"{AGEING_COLUMN}{row}"]
        if isinstance(cell.value, str) and AGEING_SOURCE in cell.value:
            cell.value = cell.value.replace(AGEING_SOURCE, literal)


def _strip_workbook(book, ws) -> None:
    """Everything the template carried for the workbook it was part of, and we are not.

    A VBA code name makes Excel call an .xlsx macro-enabled; the names and the window
    position belong to sheets and a screen that are not here.
    """
    book.code_name = None
    ws.sheet_properties.codeName = None
    ws.sheet_state = "visible"
    for ref in INSTRUCTION_CELLS:
        ws[ref] = None
    for ref in UNSHADE_CELLS:
        ws[ref].fill = PatternFill(fill_type=None)
    for name in list(book.defined_names):
        del book.defined_names[name]
    for view in book.views:
        view.xWindow, view.yWindow = 0, 0
        view.activeTab = 0


def build_workbook(title: str, overview: pd.DataFrame, forecasts: pd.DataFrame,
                   week: pd.DataFrame, pickup: pd.DataFrame, as_of: date,
                   template: Optional[Path] = None) -> bytes:
    """A one-sheet .xlsx: sections 1-4 filled in, 5-10 left as the template has them."""
    source = Path(template) if template is not None else TEMPLATE
    if not source.exists():
        raise TemplateMissing(f"The report template could not be found at {source}.")

    book = openpyxl.load_workbook(source, keep_vba=False)
    for name in list(book.sheetnames):
        if name != SHEET:
            del book[name]
    ws = book[SHEET]
    _strip_workbook(book, ws)

    ws[TITLE_CELL] = title
    _write_overview(ws, overview)
    _write_forecasts(ws, forecasts)
    _write_week(ws, week)
    _write_pickup(ws, pickup)
    _fix_ageing(ws, as_of)

    out = BytesIO()
    book.save(out)
    return out.getvalue()
