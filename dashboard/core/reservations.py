"""The reservation report: new bookings, cancellations, group blocks, company production.

Pure rules, no Streamlit and no network, so every branch is testable.
"""

from datetime import date, timedelta
from typing import Optional

import pandas as pd
from dateutil.relativedelta import relativedelta

BOOKING = "booking"
BLOCK = "block"
CANCELLED = "CAN"
VALUE = "reservation value"

COLUMNS = ("record_type", "book_ref", "pick_id", "block_ref", "group_name",
           "created_date", "last_update", "booking_status", "block_status_name",
           "cancel_date", "cancel_ref", "arrival", "departure", "market_segment",
           "rate_plan",
           "source_name", "agent_name", "room_sold", "accom_revenue", "fnb_revenue",
           "mod_revenue")
# The names a file may use for a column, best first: the pipeline has renamed some.
ALIASES = {"source_name": ("source_name", "company_name"),
           "block_status_name": ("block_status_name", "block_status")}
DATE_COLUMNS = ("created_date", "last_update", "cancel_date", "arrival",
                "departure")
MONEY_COLUMNS = ("accom_revenue", "fnb_revenue", "mod_revenue")
SORT_KEY = "book_ref"
# The rooms under one booking came out in file order, so they read as a shuffle.
NEW_SORT = ["book_ref", "pick_id"]

# group_name says which rooms were added to a group, which the PMS lists as new too
NEW_COLUMNS = ["book_ref", "pick_id", "group_name", "created_date", "arrival", "departure",
               "market_segment", "rate_plan", "source_name", "room_sold", VALUE]
# No cancel_ref: the API gives one to blocks only, so on a booking it was always empty.
CANCEL_COLUMNS = ["book_ref", "pick_id", "group_name", "cancel_date", "arrival", "departure",
                  "market_segment", "rate_plan", "source_name", "room_sold", VALUE]
# One row per block and stay, so the picks taken from a block add up instead of
# filling the screen. No book_ref or pick_id: they are what the rolling up removes.
# No cancel_ref here either: when it is filled, cancel_date says the same thing.
GROUP_KEYS = ["record_type", "block_ref", "group_name",
              "booking_status", "block_status_name", "cancel_date",
              "arrival", "departure", "market_segment", "rate_plan"]
GROUP_SUMS = ["room_sold", *MONEY_COLUMNS]
# Rooms added on different days still share a row: it shows the first booked and latest change
GROUP_DATES = {"created_date": "min", "last_update": "max"}
GROUP_COLUMNS = [*GROUP_KEYS[:3], *GROUP_DATES, *GROUP_KEYS[3:], *GROUP_SUMS]

# room_sold counts rooms, so the screen shows it without a decimal point.
COLUMN_FORMATS = {"room_sold": "int"}

# What sits between the booking channel and the travel agent in a company name.
COMPANY_JOIN = "/"

METRICS = ("Room nights", "Accom revenue", "ARR")
MONTH_LABEL = "%b %Y"
TOTAL = "Total"
PLACEHOLDERS = ("", "nan", "none", "nat", "null")


def _text(value) -> str:
    """Trimmed text. A pandas placeholder for a missing cell reads as empty."""
    text = "" if value is None else str(value).strip()
    return "" if text.casefold() in PLACEHOLDERS else text


def _status(value) -> str:
    """A status as written. A number keeps plain digits, so 9004.0 never shows a point."""
    number = pd.to_numeric(value, errors="coerce")
    return _text(value) if pd.isna(number) else str(int(number))


def _blank() -> pd.DataFrame:
    return pd.DataFrame(columns=[*COLUMNS, VALUE])


def prepare(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Every column present, dates as dates, money as numbers, the value worked out.

    A missing file or column yields an empty table rather than an exception.
    """
    if df is None or len(df) == 0:
        return _blank()
    out = pd.DataFrame(index=df.index)
    for name in COLUMNS:
        source = next((c for c in ALIASES.get(name, (name,)) if c in df.columns), None)
        out[name] = df[source] if source else ""
    for name in DATE_COLUMNS:
        out[name] = pd.to_datetime(out[name], errors="coerce")
    for name in MONEY_COLUMNS:
        out[name] = pd.to_numeric(out[name], errors="coerce").fillna(0.0)
    # Rooms, so a decimal point on it reads as a mistake.
    out["room_sold"] = (pd.to_numeric(out["room_sold"], errors="coerce")
                        .fillna(0).round().astype(int))
    out["block_status_name"] = out["block_status_name"].map(_status)
    for name in ("record_type", "book_ref", "pick_id", "block_ref", "group_name",
                 "booking_status", "cancel_ref", "market_segment", "rate_plan",
                 "source_name", "agent_name"):
        out[name] = out[name].map(_text)
    out[VALUE] = out[MONEY_COLUMNS[0]] + out[MONEY_COLUMNS[1]] + out[MONEY_COLUMNS[2]]
    return out.reset_index(drop=True)


def _on_day(table: pd.DataFrame, column: str, day) -> pd.Series:
    """True where a timestamp falls on one calendar day, whatever the time."""
    return table[column].dt.date == day


def _booking(table: pd.DataFrame) -> pd.Series:
    """A room pick, in a group or not; a block's held rooms are not a booking."""
    return table["record_type"] == BOOKING


def new_on(df: Optional[pd.DataFrame], day: date) -> pd.DataFrame:
    """Rooms booked on one day, including rooms added to a group that day, as the PMS lists them."""
    table = prepare(df)
    if table.empty:
        return pd.DataFrame(columns=NEW_COLUMNS)
    kept = table[_booking(table)
                 & (table["booking_status"] != CANCELLED)
                 & _on_day(table, "created_date", day)]
    return kept.sort_values(NEW_SORT, ascending=True,
                            kind="stable")[NEW_COLUMNS].reset_index(drop=True)


def cancelled_on(df: Optional[pd.DataFrame], day: date) -> pd.DataFrame:
    """Rooms cancelled on one day, group rooms included."""
    table = prepare(df)
    if table.empty:
        return pd.DataFrame(columns=CANCEL_COLUMNS)
    kept = table[_booking(table)
                 & (table["booking_status"] == CANCELLED)
                 & _on_day(table, "cancel_date", day)]
    return kept.sort_values(SORT_KEY)[CANCEL_COLUMNS].reset_index(drop=True)


def _in_group(table: pd.DataFrame) -> pd.Series:
    return (table["group_name"] != "") | (table["block_ref"] != "")


def group_month(df: Optional[pd.DataFrame], month: date) -> pd.DataFrame:
    """Group blocks and the bookings taken from them, arriving in one month.

    Rooms sharing a block and a stay are rolled into one row. Cancelled rows stay:
    a group that fell away is the first thing this view is read for.
    """
    table = prepare(df)
    if table.empty:
        return pd.DataFrame(columns=GROUP_COLUMNS)
    arrives = ((table["arrival"].dt.year == month.year)
               & (table["arrival"].dt.month == month.month))
    kept = table[_in_group(table) & arrives]
    if kept.empty:
        return pd.DataFrame(columns=GROUP_COLUMNS)
    rolled = kept.groupby(GROUP_KEYS, dropna=False, as_index=False).agg(
        **{c: (c, "sum") for c in GROUP_SUMS}, **{c: (c, how) for c, how in GROUP_DATES.items()})
    return rolled.sort_values(["block_ref", "group_name", "arrival"],
                              kind="stable").reset_index(drop=True)[GROUP_COLUMNS]


BLOCK_STATUS_COL = "block_status_name"
BOOKING_STATUS_COL = "booking_status"


# An empty status is a real answer, so the picker names it instead of hiding it.
# The brackets keep it apart from any status a file could actually hold.
BLANK = "(blank)"


def _group_values(df: Optional[pd.DataFrame], column: str) -> list:
    """Every value that column takes on group business, for a picker above the table."""
    table = prepare(df)
    if table.empty:
        return []
    held = list(table[_in_group(table)][column])
    named = sorted({s for s in held if s})
    return named + [BLANK] if any(not s for s in held) else named


def _with_values(frame: Optional[pd.DataFrame], column: str, chosen) -> pd.DataFrame:
    """The rows holding any of the chosen values. Nothing chosen means all of them."""
    if frame is None or len(frame) == 0 or not chosen:
        return frame
    wanted = ["" if c == BLANK else c for c in chosen]
    return frame[frame[column].isin(wanted)].reset_index(drop=True)


def block_statuses(df: Optional[pd.DataFrame]) -> list:
    return _group_values(df, BLOCK_STATUS_COL)


def booking_statuses(df: Optional[pd.DataFrame]) -> list:
    return _group_values(df, BOOKING_STATUS_COL)


def with_statuses(frame: Optional[pd.DataFrame], statuses) -> pd.DataFrame:
    return _with_values(frame, BLOCK_STATUS_COL, statuses)


def with_booking_statuses(frame: Optional[pd.DataFrame], statuses) -> pd.DataFrame:
    return _with_values(frame, BOOKING_STATUS_COL, statuses)


def company_name(table: pd.DataFrame) -> pd.Series:
    """Who a booking counts under: the channel and the agent, joined when it has both.

    One name per booking, so nothing is counted twice when the PMS holds both.
    """
    source, agent = table["source_name"], table["agent_name"]
    joined = source.str.cat(agent, sep=COMPANY_JOIN)
    # The same name on both sides is one company, not two: "StayFinder", never "StayFinder/StayFinder".
    pair = (source != "") & (agent != "") & (source.str.casefold()
                                             != agent.str.casefold())
    return joined.where(pair, source.where(source != "", agent))


def group_count(frame: Optional[pd.DataFrame]) -> int:
    """How many distinct groups a group table holds, not how many rows.

    One block can show several rows: the block itself and each room picked from it.
    """
    if frame is None or len(frame) == 0:
        return 0
    keys = frame.apply(
        lambda row: _text(row.get("block_ref")) or _text(row.get("group_name")), axis=1)
    return int(keys[keys != ""].nunique())


def month_start(day: date) -> date:
    return date(day.year, day.month, 1)


def month_spans(arrival, departure) -> list:
    """(month start, nights) for every month a stay touches.

    A day-use room has no nights, so it lands whole on its arrival month.
    """
    first = month_start(arrival)
    if departure is None or arrival is None or (departure - arrival).days <= 0:
        return [(first, 0)]
    out = []
    cursor = arrival
    while cursor < departure:
        start = month_start(cursor)
        stop = min(start + relativedelta(months=1), departure)
        out.append((start, (stop - cursor).days))
        cursor = stop
    return out


def _as_date(value):
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp.date()


def nights_in_window(arrival, departure, lo: date, hi: date) -> int:
    """Stay nights falling between lo and hi, both days counted.

    A night is dated by the day it starts, so a stay runs arrival up to departure.
    """
    first, last = _as_date(arrival), _as_date(departure)
    if first is None or last is None:
        return 0
    start = max(first, lo)
    stop = min(last, hi + timedelta(days=1))
    return max(0, (stop - start).days)


def forward_revenue(df: Optional[pd.DataFrame], as_of: date, column: str) -> float:
    """Live bookings' revenue for nights still ahead, to the end of the as-of month.

    Each booking's amount is shared out evenly over its stay nights.
    """
    table = prepare(df)
    if table.empty:
        return 0.0
    live = table[(table["record_type"] == BOOKING)
                 & (table["booking_status"] != CANCELLED)]
    lo = as_of + timedelta(days=1)
    hi = month_start(as_of) + relativedelta(months=1) - timedelta(days=1)
    total = 0.0
    for _, row in live.iterrows():
        arrival, departure = _as_date(row["arrival"]), _as_date(row["departure"])
        if arrival is None or departure is None:
            continue
        nights = (departure - arrival).days
        ahead = nights_in_window(arrival, departure, lo, hi) if nights > 0 else 0
        if ahead:
            total += float(row[column]) * ahead / nights
    return total


def expand_months(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """One row per month a stay touches, with nights and money shared out by night."""
    table = prepare(df)
    rows = []
    for _, row in table.iterrows():
        arrival, departure = _as_date(row["arrival"]), _as_date(row["departure"])
        if arrival is None:
            continue
        spans = month_spans(arrival, departure)
        total = sum(nights for _, nights in spans)
        for month, nights in spans:
            share = (nights / total) if total else 1.0
            rows.append({
                "month": month,
                "source_name": row["source_name"],
                "room_sold": row["room_sold"] * share,
                "accom_revenue": row["accom_revenue"] * share,
            })
    return pd.DataFrame(rows, columns=["month", "source_name", "room_sold",
                                       "accom_revenue"])


def fiscal_months(fy_start_month: int, as_of: date) -> list:
    """The twelve months of the fiscal year holding `as_of`, in order."""
    year = as_of.year if as_of.month >= fy_start_month else as_of.year - 1
    start = date(year, fy_start_month, 1)
    return [start + relativedelta(months=i) for i in range(12)]


def _three_rows(nights: list, money: list) -> list:
    """The three metric rows for one source, each with its year total on the end."""
    year_n, year_m = sum(nights), sum(money)
    arr = [(money[i] / nights[i]) if nights[i] else 0.0 for i in range(len(nights))]
    return [[*nights, year_n], [*money, year_m],
            [*arr, (year_m / year_n) if year_n else 0.0]]


def company_months(df: Optional[pd.DataFrame], fy_start_month: int,
                   as_of: date) -> pd.DataFrame:
    """Room nights, accommodation revenue and ARR per booking source, by fiscal month.

    Live room picks only: a block's held rooms would double count the ones already taken.
    """
    months = fiscal_months(fy_start_month, as_of)
    labels = [m.strftime(MONTH_LABEL) for m in months] + [TOTAL]
    table = prepare(df)
    if table.empty:
        return pd.DataFrame(columns=labels)
    table = table.assign(source_name=company_name(table))
    # A booking with neither a channel nor an agent on it is nobody's production.
    live = table[(table["record_type"] == BOOKING)
                 & (table["booking_status"] != CANCELLED)
                 & (table["source_name"] != "")]
    spread = expand_months(live)
    spread = spread[spread["month"].isin(months)]
    if spread.empty:
        return pd.DataFrame(columns=labels)

    summed = spread.groupby(["source_name", "month"], as_index=False).sum()
    order = sorted(summed["source_name"].unique(), key=lambda name: name.casefold())
    rows, index = [], []
    # Summed from the rounded figures, so the total matches what the screen shows.
    all_nights, all_money = [0] * len(months), [0.0] * len(months)
    for company in order:
        mine = summed[summed["source_name"] == company].set_index("month")
        nights = [round(float(mine["room_sold"].get(m, 0.0))) for m in months]
        money = [float(mine["accom_revenue"].get(m, 0.0)) for m in months]
        for i in range(len(months)):
            all_nights[i] += nights[i]
            all_money[i] += money[i]
        for metric, values in zip(METRICS, _three_rows(nights, money)):
            index.append((company, metric))
            rows.append(values)
    for metric, values in zip(METRICS, _three_rows(all_nights, all_money)):
        index.append((TOTAL, metric))
        rows.append(values)
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=labels)


def night_rows(table: Optional[pd.DataFrame]) -> list:
    """The room-night rows of a company table, which count rooms rather than money."""
    if table is None or table.empty:
        return []
    return [label for label in table.index if label[1] == METRICS[0]]


def _shown_date(value) -> str:
    stamp = pd.to_datetime(value, errors="coerce")
    return "" if pd.isna(stamp) else stamp.strftime("%d/%m/%Y")


# Rooms and money add up across bookings. A date or a segment does not.
TOTAL_COLUMNS = ("room_sold", VALUE)


def with_total(frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    """A Total row at the bottom, filled only where a sum means something."""
    if frame is None or frame.empty:
        return frame
    row = {c: (frame[c].sum() if c in TOTAL_COLUMNS else "") for c in frame.columns}
    return pd.concat([frame, pd.DataFrame([row], index=[TOTAL])])


def for_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Dates written day-first, the way the rest of the report writes them."""
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    for name in DATE_COLUMNS:
        if name in out.columns:
            out[name] = out[name].map(_shown_date)
    return out
