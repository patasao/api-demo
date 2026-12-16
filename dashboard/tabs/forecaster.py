"""Forecaster tab: month-end projection driven by per-segment rooms-sold and ARR entries."""

from datetime import date, datetime
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.core import forecast, periods
from dashboard.data import inputs, loader
from dashboard.ui import filters, tables

TAB = "forecaster"
SECTION = "segment_forecast"
LEDGER_SECTION = "ledger_forecast"

# The month-end figures the ledger cannot forecast: it holds posted transactions only.
LEDGER_LINES = ["Food Revenue", "Beverage Revenue", "Other F&B Revenue", "Spa Revenue",
                "Laundry", "Limousine", "Car Park", "Miscellaneous/Others"]

FISCAL_MONTHS = 12
FISCAL_NOTE = "Forecast figures combine actual results with the remaining forecast."
PACE_MEASURES = (("revenue", "Room Revenue"), ("rooms", "Room Sold"), ("arr", "ARR"))
PACE_COLOURS = {"This Year": "#2F5D8A", "Last Year": "#D9D9D9", "Budget": "#F2E3C6"}
CHART_HEIGHT = 340

# One line above each measure block: rooms and occupancy, ARR, RevPAR, revenue.
OVERVIEW_BORDERS = ("Current Total Rooms Sold", "Forecasted ARR",
                    "Forecasted RevPAR", "Forecasted Room Revenue")

MONTH_COL = "Month/Year"

SEGMENT_TOP = (forecast.FORECAST, forecast.TOTAL)
SEGMENT_BOTTOM = (forecast.MTD, forecast.OTB)


def split_block(block: pd.DataFrame, groups) -> pd.DataFrame:
    """One part of the segment grid, keeping every row."""
    return block[[c for c in block.columns if c[0] in groups]]


def month_label(month: date) -> str:
    return month.strftime("%b-%Y")


def entry_key(month: date, segment: str, field: str) -> str:
    return f"{month:%Y-%m}|{segment}|{field}"


def load_entries(store: pd.DataFrame, as_of: date, segments: list,
                 month: date = None) -> dict:
    """One month's forecast, the as-of month by default. Entries saved before the month
    picker existed have no month in their key, so they read back onto the as-of month."""
    month = periods.month_start(month or as_of)
    legacy = periods.month_start(as_of) == month

    def value(seg: str, field: str) -> float:
        got = inputs.get_float(store, as_of, TAB, SECTION,
                               entry_key(month, seg, field), default=None)
        if got is None and legacy:
            got = inputs.get_float(store, as_of, TAB, SECTION, f"{seg}|{field}", default=0.0)
        return float(got or 0.0)

    return {seg: {"rooms": value(seg, "rooms"), "arr": value(seg, "arr")}
            for seg in segments}


def last_saved(store: pd.DataFrame, as_of: date, month: date) -> Optional[datetime]:
    """When this month's forecast was last written, from the store's own updated_at."""
    if store is None or store.empty:
        return None
    month = periods.month_start(month)
    prefix = f"{month:%Y-%m}|"
    key = store["key"].astype(str)
    mine = key.str.startswith(prefix)
    if periods.month_start(as_of) == month:
        # Entries saved before the month picker existed belong to the as-of month.
        mine |= ~key.str.contains(r"^\d{4}-\d{2}\|", regex=True)
    rows = store[(store["as_of"].astype(str) == str(as_of)) & (store["tab"] == TAB)
                 & (store["section"] == SECTION) & mine]
    # utc=True: rows written before the offset was recorded came from a UTC server.
    stamps = pd.to_datetime(rows["updated_at"], errors="coerce", utc=True).dropna()
    return stamps.max().to_pydatetime() if not stamps.empty else None


def stamp_text(when: Optional[datetime]) -> str:
    return f"Last saved {when:%d %b %Y %H:%M} UTC" if when else "Not saved yet"


def ledger_key(month: date, line: str) -> str:
    return f"{month:%Y-%m}|{line}"


def load_ledger(store: pd.DataFrame, as_of: date, month: date) -> dict:
    """One month-end forecast per F&B and minor-department line."""
    month = periods.month_start(month)
    return {line: float(inputs.get_float(store, as_of, TAB, LEDGER_SECTION,
                                         ledger_key(month, line), default=0.0) or 0.0)
            for line in LEDGER_LINES}


def load_entries_by_month(store: pd.DataFrame, as_of: date, segments: list,
                          start: date, months: int) -> dict:
    out = {}
    for month in periods.month_options(start, months):
        out[periods.month_start(month)] = load_entries(store, as_of, segments, month)
    return out


def month_column(choices: list, width=None) -> dict:
    """A dropdown aligned like the rest. SelectboxColumn takes no alignment argument in
    Streamlit 1.58, but the column config travels as plain JSON that carries one."""
    cfg = dict(st.column_config.SelectboxColumn(options=choices, required=True))
    cfg["alignment"] = "left"
    if width is not None:
        cfg["width"] = width
    return cfg


def _parse_month(label: str, fallback: date) -> date:
    try:
        return pd.to_datetime(label, format="%b-%Y").date().replace(day=1)
    except (ValueError, TypeError):
        return periods.month_start(fallback)


def _pace_chart(pace: pd.DataFrame, month: date, title: str) -> go.Figure:
    fig = go.Figure()
    for name, dash in (("This Year", "solid"), ("Last Year", "solid"), ("Budget", "dot")):
        fig.add_trace(go.Scatter(
            x=pace.index, y=pace[name], name=name, mode="lines",
            line=dict(color=PACE_COLOURS[name], width=2.5, dash=dash),
            connectgaps=False,
        ))
    fig.update_layout(
        width=CHART_HEIGHT, height=CHART_HEIGHT,
        # room under the axis title for the legend, without crushing the plot
        margin=dict(l=8, r=8, t=30, b=58),
        title=f"{title} pace — {month:%B %Y}",
        xaxis_title="Day of month",
        # From zero, so a rate hovering around 100 does not look like a cliff.
        yaxis=dict(title=title, rangemode="tozero"),
        legend=dict(orientation="h", y=-0.22, yanchor="top",
                    x=0.5, xanchor="center"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Calibri, sans-serif"),
    )
    return tables.fix_axes(fig)


PCT_ROWS = forecast.PERCENT_ROWS


def variance_rows(overview: pd.DataFrame) -> list:
    """Every row that is one figure less another reads with its sign and colour."""
    return [r for r in overview.index if "Variance" in str(r)]


def overview_formats(overview: pd.DataFrame) -> dict:
    """Percentages, counts and money share one column, so format per row."""
    out = {}
    for label in overview.index:
        out[label] = ("pct" if label in PCT_ROWS
                      else "int" if label in forecast.COUNT_ROWS else "money")
    return out


def render(bundle, sel) -> None:
    store = loader.load_inputs(bundle.site_id)

    tables.section("Forecast Overview",
                   ("Please enter the month-end forecast figures on the GMEmail tab.",))
    fiscal_start = periods.fiscal_year_start(sel.as_of, bundle.fy_start_month)

    left, right = st.columns(2)
    with left:
        month = filters.month_picker("fc_month", "Month/Year")
    with right:
        # An empty control of the same height, so the two tables start on one line.
        st.markdown("&nbsp;", unsafe_allow_html=True)

    entries = load_entries(store, sel.as_of, bundle.segments, month)
    by_month = load_entries_by_month(store, sel.as_of, bundle.segments,
                                     fiscal_start, FISCAL_MONTHS)

    with left:
        one = forecast.build_overview(bundle.actual_forecast, bundle.availability,
                                      bundle.monthly_budget, sel.as_of, bundle.segments,
                                      entries, bundle.cfg, month=month)
        st.markdown(f"**{month_label(month)}**")
        tables.show_html(one, formats={"Value": "money"},
                         row_formats=overview_formats(one), equal_cols=True,
                         total_rows=[], border_rows=OVERVIEW_BORDERS,
                         signed_rows=variance_rows(one))
    with right:
        many = forecast.build_overview_period(
            bundle.actual_forecast, bundle.availability, bundle.monthly_budget,
            sel.as_of, bundle.segments, by_month, FISCAL_MONTHS,
            start_month=fiscal_start)
        lo, hi = forecast.period_bounds(sel.as_of, FISCAL_MONTHS, fiscal_start)
        st.markdown(f"**Fiscal year — {lo:%b %Y} to {hi:%b %Y}**")
        st.caption(FISCAL_NOTE)
        tables.show_html(many, formats={"Value": "money"},
                         row_formats=overview_formats(many), equal_cols=True,
                         total_rows=[], border_rows=OVERVIEW_BORDERS,
                         signed_rows=variance_rows(many))

    st.divider()
    tables.section(f"Forecast by Market Segment — {month_label(month)}",
                   ("Please enter the month-end forecast figures on the GMEmail tab.",))
    block = forecast.build_segments(bundle.actual_forecast, bundle.monthly_budget,
                                    sel.as_of, bundle.segments, entries, month=month)
    money = {c: ("pct" if "Mix" in c[1] else "money") for c in block.columns}
    variance = [c for c in block.columns if c[1].startswith("∆")]
    for groups in (SEGMENT_TOP, SEGMENT_BOTTOM):
        part = split_block(block, groups)
        tables.show_html(part, formats=money, group_lines=True,
                         variance=[c for c in variance if c in part.columns])

    st.divider()
    tables.section(f"Pace — {month_label(month)}")
    for col, (measure, title) in zip(st.columns(len(PACE_MEASURES)), PACE_MEASURES):
        pace = forecast.build_pace(bundle.actual_forecast, bundle.monthly_budget,
                                   sel.as_of, month=month, measure=measure,
                                   segments=bundle.segments)
        with col:
            st.plotly_chart(_pace_chart(pace, month, title), width="content",
                            config=tables.PLOTLY_CONFIG)
