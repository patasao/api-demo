"""Date arithmetic shared by every tab: fiscal boundaries, MTD/YTD, ST-LY, period keys."""

from calendar import monthrange
from datetime import date, timedelta

from dateutil.relativedelta import relativedelta

GRANULARITIES = ("weekly", "monthly", "yearly")


def fiscal_year_start(as_of: date, fy_start_month: int) -> date:
    """First day of the fiscal year containing `as_of`."""
    year = as_of.year if as_of.month >= fy_start_month else as_of.year - 1
    return date(year, fy_start_month, 1)


def last_fiscal_year_start(as_of: date, fy_start_month: int) -> date:
    this = fiscal_year_start(as_of, fy_start_month)
    return date(this.year - 1, this.month, 1)


def days_in_month(d: date) -> int:
    return monthrange(d.year, d.month)[1]


def month_bounds(d: date) -> tuple[date, date]:
    return date(d.year, d.month, 1), date(d.year, d.month, days_in_month(d))


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def month_end(d: date) -> date:
    return date(d.year, d.month, days_in_month(d))


def mtd_range(as_of: date) -> tuple[date, date]:
    return month_start(as_of), as_of


def ytd_range(as_of: date, fy_start_month: int) -> tuple[date, date]:
    return fiscal_year_start(as_of, fy_start_month), as_of


def same_time_last_year(d: date) -> date:
    """Excel's DATE(YEAR-1, MONTH, DAY): 29 Feb overflows to 1 Mar. Kept for parity."""
    try:
        return date(d.year - 1, d.month, d.day)
    except ValueError:
        return date(d.year - 1, d.month, days_in_month(date(d.year - 1, d.month, 1))) + timedelta(days=1)


def last_year_month(d: date) -> date:
    return date(d.year - 1, d.month, 1)


def month_options(this_month: date, n: int = 12) -> list[date]:
    start = month_start(this_month)
    return [start + relativedelta(months=i) for i in range(n)]


def as_of_options(this_month: date, as_of_date: date) -> list[date]:
    start = month_start(this_month)
    if as_of_date < start:
        return []
    return [start + timedelta(days=i) for i in range((as_of_date - start).days + 1)]


def period_start(d: date, granularity: str, fy_start_month: int = 1) -> date:
    """Bucket key for `d` at the given granularity."""
    if granularity == "monthly":
        return month_start(d)
    if granularity == "weekly":
        return d - timedelta(days=d.weekday())
    if granularity == "yearly":
        return fiscal_year_start(d, fy_start_month)
    raise ValueError(f"unknown granularity {granularity!r}, expected one of {GRANULARITIES}")


def period_end(start: date, granularity: str) -> date:
    if granularity == "monthly":
        return month_end(start)
    if granularity == "weekly":
        return start + timedelta(days=6)
    if granularity == "yearly":
        return start + relativedelta(years=1) - timedelta(days=1)
    raise ValueError(f"unknown granularity {granularity!r}, expected one of {GRANULARITIES}")


def period_range(start: date, end: date, granularity: str, fy_start_month: int = 1) -> list[date]:
    """Every period key from the bucket containing `start` to the one containing `end`."""
    step = {"weekly": relativedelta(weeks=1), "monthly": relativedelta(months=1),
            "yearly": relativedelta(years=1)}[granularity]
    cur, last = period_start(start, granularity, fy_start_month), period_start(end, granularity, fy_start_month)
    out = []
    while cur <= last:
        out.append(cur)
        cur += step
    return out
