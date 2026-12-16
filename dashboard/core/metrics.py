"""Aggregations over the loaded frames. Pure pandas, no Streamlit, no I/O.

Revenue arrives already multiplied by the service-charge factor (see data.frames),
so nothing here applies SVC.
"""

from datetime import date, timedelta
from typing import NamedTuple, Optional

import pandas as pd

from dashboard.core import periods


class Totals(NamedTuple):
    rooms: float
    revenue: float


class Movement(NamedTuple):
    cancellations: float
    pickup: float
    net: float
    cxl_pct: float


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d)


def _slice(af: pd.DataFrame, as_of, stay_from, stay_to,
           segment: Optional[str] = None, rate_plan: Optional[str] = None,
           segments: Optional[list] = None) -> pd.DataFrame:
    """`segments` keeps only the reporting segments, dropping COMP and HOUSEUSE."""
    if af.empty:
        return af
    m = (af["as_of"] == _ts(as_of)) & af["stay_date"].between(_ts(stay_from), _ts(stay_to))
    if segment is not None:
        m &= af["ms_dor"] == segment
    if segments is not None:
        m &= af["ms_dor"].isin(list(segments))
    if rate_plan is not None:
        m &= af["rate_plan"] == rate_plan
    return af[m]


def totals(af: pd.DataFrame, as_of, stay_from, stay_to, **kw) -> Totals:
    """Rooms sold and revenue on the books at `as_of` for stay dates in the range."""
    part = _slice(af, as_of, stay_from, stay_to, **kw)
    if part.empty:
        return Totals(0, 0)
    return Totals(part["room_sold"].sum(), part["revenue_net"].sum())


def pickup(af: pd.DataFrame, as_of, stay_from, stay_to, **kw) -> Totals:
    """Movement between `as_of` and the day before it."""
    now = totals(af, as_of, stay_from, stay_to, **kw)
    prev = totals(af, _as_date(as_of) - timedelta(days=1), stay_from, stay_to, **kw)
    return Totals(now.rooms - prev.rooms, now.revenue - prev.revenue)


def stly(af: pd.DataFrame, as_of, stay_from, stay_to, **kw) -> Totals:
    """Same time last year: as-of and both stay bounds shifted back a year."""
    return totals(
        af,
        periods.same_time_last_year(_as_date(as_of)),
        periods.same_time_last_year(_as_date(stay_from)),
        periods.same_time_last_year(_as_date(stay_to)),
        **kw,
    )


def _as_date(d) -> date:
    if isinstance(d, pd.Timestamp):
        return d.date()
    return d


def arr(revenue: float, rooms: float) -> float:
    return revenue / rooms if rooms else 0


def occupancy(rooms: float, available: float) -> float:
    return rooms / available if available else 0


def by_group(af: pd.DataFrame, as_of, stay_from, stay_to, *, by: str,
             index: Optional[list] = None) -> pd.DataFrame:
    """Rooms and revenue per `by` value. `index` forces row order and fills gaps with zero."""
    part = _slice(af, as_of, stay_from, stay_to)
    if part.empty:
        out = pd.DataFrame(columns=["rooms", "revenue"], dtype=float)
        out.index.name = by
    else:
        out = (part.groupby(by)[["room_sold", "revenue_net"]].sum()
               .rename(columns={"room_sold": "rooms", "revenue_net": "revenue"}))
    if index is not None:
        out = out.reindex(index).fillna(0)
        out.index.name = by
    return out


def daily(af: pd.DataFrame, as_of, stay_from, stay_to, **kw) -> pd.DataFrame:
    """One row per stay date in the range; dates with no bookings are zero, not missing."""
    part = _slice(af, as_of, stay_from, stay_to, **kw)
    idx = pd.date_range(_ts(stay_from), _ts(stay_to), freq="D")
    if part.empty:
        out = pd.DataFrame(0.0, index=idx, columns=["rooms", "revenue"])
    else:
        out = (part.groupby("stay_date")[["room_sold", "revenue_net"]].sum()
               .rename(columns={"room_sold": "rooms", "revenue_net": "revenue"})
               .reindex(idx).fillna(0))
    out.index = [d.date() for d in out.index]
    return out


def _avail_slice(av: pd.DataFrame, stay_from, stay_to) -> pd.DataFrame:
    if av.empty:
        return av
    return av[av["stay_date"].between(_ts(stay_from), _ts(stay_to))]


def avail_metric(av: pd.DataFrame, stay_from, stay_to, col: str) -> float:
    part = _avail_slice(av, stay_from, stay_to)
    return part[col].sum() if not part.empty else 0


def rooms_available(av: pd.DataFrame, stay_from, stay_to) -> float:
    """total_stock - dfs, the workbook's sellable-rooms figure."""
    part = _avail_slice(av, stay_from, stay_to)
    if part.empty:
        return 0
    return part["total_stock"].sum() - part["dfs"].sum()


def vacant(av: pd.DataFrame, stay_from, stay_to) -> float:
    """Schema definition: stock less sold, comp, house-use, dfs and roos."""
    part = _avail_slice(av, stay_from, stay_to)
    if part.empty:
        return 0
    return (part["total_stock"].sum() - part["room_sold"].sum() - part["comp"].sum()
            - part["house_use"].sum() - part["dfs"].sum() - part["roos"].sum())


def avail_daily(av: pd.DataFrame, stay_from, stay_to) -> pd.DataFrame:
    """Per-day availability counts plus derived rooms_available and vacant."""
    idx = pd.date_range(_ts(stay_from), _ts(stay_to), freq="D")
    cols = ["room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]
    part = _avail_slice(av, stay_from, stay_to)
    if part is None or part.empty:
        out = pd.DataFrame(0.0, index=idx, columns=cols)
    else:
        out = part.groupby("stay_date")[cols].sum().reindex(idx).fillna(0)
    out["rooms_available"] = out["total_stock"] - out["dfs"]
    out["vacant"] = (out["total_stock"] - out["room_sold"] - out["comp"]
                     - out["house_use"] - out["dfs"] - out["roos"])
    out.index = [d.date() for d in out.index]
    return out


def align_from_last_year(series: pd.Series, target_dates: list) -> pd.Series:
    """Re-key a last-year series onto this year's dates via same_time_last_year."""
    values = [series.get(periods.same_time_last_year(_as_date(d)), 0) for d in target_dates]
    return pd.Series(values, index=list(target_dates)).fillna(0)


def budget_month(bud: pd.DataFrame, month, field: str, *, segment: Optional[str] = None) -> float:
    if bud.empty:
        return 0
    m = bud["month"] == _ts(periods.month_start(_as_date(month)))
    if segment is not None:
        m &= bud["eod_segment"] == segment
    part = bud[m]
    return part[field].sum() if not part.empty else 0


def budget_range(bud: pd.DataFrame, month_from, month_to, field: str, *,
                 segment: Optional[str] = None) -> float:
    """Sum of whole-month budgets from one month start to another, both inclusive."""
    if bud.empty:
        return 0
    m = bud["month"].between(_ts(periods.month_start(_as_date(month_from))),
                             _ts(periods.month_start(_as_date(month_to))))
    if segment is not None:
        m &= bud["eod_segment"] == segment
    part = bud[m]
    return part[field].sum() if not part.empty else 0


def budget_daily(bud: pd.DataFrame, day, field: str, *, segment: Optional[str] = None) -> float:
    """The month's budget spread flat across its days, matching _daily_budget.csv."""
    return budget_month(bud, day, field, segment=segment) / periods.days_in_month(_as_date(day))


def budget_prorated(bud: pd.DataFrame, as_of, field: str, *, segment: Optional[str] = None) -> float:
    """Daily rate times days elapsed in the month, the workbook's MTD budget."""
    return budget_daily(bud, as_of, field, segment=segment) * _as_date(as_of).day


def movement(af: pd.DataFrame, as_of, stay_from, stay_to, *,
             segment: Optional[str] = None, measure: str = "revenue_net") -> Movement:
    """Split day-over-day change per stay date into cancellations (down) and pickup (up)."""
    now = _series(af, as_of, stay_from, stay_to, segment, measure)
    prev = _series(af, _as_date(as_of) - timedelta(days=1), stay_from, stay_to, segment, measure)
    diff = now.subtract(prev, fill_value=0)
    cxl = diff[diff < 0].sum()
    pick = diff[diff > 0].sum()
    net = cxl + pick
    if pick:
        pct = abs(cxl / pick)
    elif net:
        pct = abs(cxl / net)
    else:
        pct = 0
    return Movement(cxl, pick, net, pct)


def _series(af: pd.DataFrame, as_of, stay_from, stay_to, segment, measure) -> pd.Series:
    part = _slice(af, as_of, stay_from, stay_to, segment=segment)
    if part.empty:
        return pd.Series(dtype=float)
    return part.groupby("stay_date")[measure].sum()


def movement_by_stay_date(af: pd.DataFrame, as_of, stay_from, stay_to, *,
                          segment: Optional[str] = None,
                          measure: str = "revenue_net") -> pd.DataFrame:
    """Per-stay-date cancellation / pickup split, for the distribution block."""
    now = _series(af, as_of, stay_from, stay_to, segment, measure)
    prev = _series(af, _as_date(as_of) - timedelta(days=1), stay_from, stay_to, segment, measure)
    idx = pd.date_range(_ts(stay_from), _ts(stay_to), freq="D")
    diff = now.subtract(prev, fill_value=0).reindex(idx).fillna(0)
    out = pd.DataFrame({
        "cancellations": diff.clip(upper=0),
        "pickup": diff.clip(lower=0),
        "net": diff,
    })
    out.index = [d.date() for d in out.index]
    return out


def production_as_of(period_start, period_end, as_of):
    """Closed periods snapshot at their own end; the current and future ones use `as_of`."""
    pe, ao = _as_date(period_end), _as_date(as_of)
    return pe if pe < ao else ao


def is_partial_period(period_start, period_end, as_of) -> bool:
    """True when the as-of date falls inside the period, so the figure is part OTB.

    Inclusive of both ends: a period ending on the as-of date is still unsettled.
    """
    ps, pe, ao = _as_date(period_start), _as_date(period_end), _as_date(as_of)
    return ps <= ao <= pe
