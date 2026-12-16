"""Pickup tab: booking pace for the selected month, by segment, by month and by fiscal year."""

from datetime import date, timedelta
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.core import metrics, periods
from dashboard.ui import filters, tables
from dashboard.ui.tables import html_escape

TAB = "pickup"

ONLINE_SEGMENTS = ("OTA", "CRO")
ONLINE_COLOURS = {"Online": "#F2E3C6", "Offline": "#E3EAF2"}
HEADLINE_COLUMNS = ["Room Revenue", "RNs", "Occ %", "ARR"]
MONTH_COLUMNS = ["OTB", "Pickup", "Budget", "Variance", "STLY", "Variance to STLY", "Total LY"]

BUDGET_FIELD = {"revenue": "monthly_budget_accom", "rooms": "monthly_budget_rns"}
MEASURE_KEY = {"revenue": "revenue", "rooms": "rooms"}


def _month_label(d: date) -> str:
    return d.strftime("%b-%Y")


def _pair(af, as_of, start, end, **kw):
    t = metrics.totals(af, as_of, start, end, **kw)
    return t.rooms, t.revenue


def _seg_pair(af, as_of, start, end, segments):
    """Segment-block total: the 10 reporting segments only."""
    got = metrics.by_group(af, as_of, start, end, by="ms_dor", index=list(segments))
    return got["rooms"].sum(), got["revenue"].sum()


def build_headline(af: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame,
                   as_of: date, month: date, segments: list) -> pd.DataFrame:
    start, end = periods.month_bounds(month)
    ly_start, ly_end = periods.last_year_month(month), periods.month_end(periods.last_year_month(month))
    stock = metrics.avail_metric(av, start, end, "total_stock")

    only = {"segments": list(segments)}
    otb_r, otb_rev = _pair(af, as_of, start, end, **only)
    prev_r, prev_rev = _pair(af, as_of - timedelta(days=1), start, end, **only)
    stly_r, stly_rev = _pair(af, periods.same_time_last_year(as_of), ly_start, ly_end, **only)
    lyt_r, lyt_rev = _pair(af, ly_end, ly_start, ly_end, **only)

    bud_rev = sum(metrics.budget_month(bud, month, "monthly_budget_accom", segment=s) for s in segments)
    bud_r = sum(metrics.budget_month(bud, month, "monthly_budget_rns", segment=s) for s in segments)

    pick_r, pick_rev = otb_r - prev_r, otb_rev - prev_rev

    rows = {
        "OTB Today": (otb_rev, otb_r, metrics.occupancy(otb_r, stock), metrics.arr(otb_rev, otb_r)),
        "Today's Pickup": (pick_rev, pick_r, metrics.occupancy(pick_r, stock),
                           metrics.arr(otb_rev, otb_r) - metrics.arr(prev_rev, prev_r)),
        "Budget": (bud_rev, bud_r, metrics.occupancy(bud_r, stock), metrics.arr(bud_rev, bud_r)),
        "STLY": (stly_rev, stly_r, metrics.occupancy(stly_r, stock), metrics.arr(stly_rev, stly_r)),
        f"{month.strftime('%b')} Total Last Year": (
            lyt_rev, lyt_r, metrics.occupancy(lyt_r, stock), metrics.arr(lyt_rev, lyt_r)),
    }

    out = pd.DataFrame(rows).T
    out.columns = HEADLINE_COLUMNS
    out.loc["Variance to Budget"] = out.loc["OTB Today"] - out.loc["Budget"]
    out.loc["Variance to STLY"] = out.loc["OTB Today"] - out.loc["STLY"]
    order = ["OTB Today", "Today's Pickup", "Budget", "Variance to Budget", "STLY",
             "Variance to STLY", f"{month.strftime('%b')} Total Last Year"]
    return out.loc[order]


def build_extras(af: pd.DataFrame, av: pd.DataFrame, bud: pd.DataFrame,
                 as_of: date, month: date, segments: list) -> dict:
    """Rooms available to sell, the minimum ARR needed, and budget-achieved percentages."""
    start, end = periods.month_bounds(month)
    stock = metrics.avail_metric(av, start, end, "total_stock")
    sellable = rooms_available(av, start, end)
    only = {"segments": list(segments)}
    otb_r, otb_rev = _pair(af, as_of, start, end, **only)
    bud_rev = sum(metrics.budget_month(bud, month, "monthly_budget_accom", segment=s) for s in segments)
    bud_r = sum(metrics.budget_month(bud, month, "monthly_budget_rns", segment=s) for s in segments)

    # Availability already records what is sold, blocked or given away per day, so the
    # rooms still to sell are read straight from the days that are left.
    lo = as_of + timedelta(days=1) if start <= as_of <= end else start
    to_sell = rooms_to_sell(av, lo, end)

    # Variance to Budget on the Pickup Overview is the same otb_rev - bud_rev.
    # to_sell can go negative when the days ahead are oversold, and a required rate
    # below zero means nothing - so anything at or under zero reads as a dash.
    gap = otb_rev - bud_rev
    min_arr = "-" if gap >= 0 or to_sell <= 0 else abs(gap) / to_sell
    rev_pct = otb_rev / bud_rev if bud_rev else 0
    room_pct = otb_r / bud_r if bud_r else 0

    return {
        "total_stock": stock,
        "rooms_available": to_sell,
        "min_arr": min_arr,
        "revenue_pct": rev_pct,
        "rooms_pct": room_pct,
        "revenue_shortfall": max(0.0, 1 - rev_pct) if rev_pct < 1 else 0,
        "rooms_shortfall": max(0.0, 1 - room_pct) if room_pct < 1 else 0,
    }


def _segment_columns(month: date) -> list[str]:
    return ["(%)", "Today", "Variance", "Budget", "Variance to Budget",
            "ST-LY", "Variance to ST-LY", f"{month.strftime('%b')} Total LY"]


def build_by_segment(af: pd.DataFrame, bud: pd.DataFrame, as_of: date, month: date,
                     segments: list, measure: str = "revenue") -> pd.DataFrame:
    start, end = periods.month_bounds(month)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    key = MEASURE_KEY[measure]

    now = metrics.by_group(af, as_of, start, end, by="ms_dor", index=segments)[key]
    prev = metrics.by_group(af, as_of - timedelta(days=1), start, end, by="ms_dor", index=segments)[key]
    stly = metrics.by_group(af, periods.same_time_last_year(as_of), ly_start, ly_end,
                            by="ms_dor", index=segments)[key]
    lyt = metrics.by_group(af, ly_end, ly_start, ly_end, by="ms_dor", index=segments)[key]
    budget = pd.Series(
        [metrics.budget_month(bud, month, BUDGET_FIELD[measure], segment=s) for s in segments],
        index=segments,
    )

    out = pd.DataFrame(index=list(segments), columns=_segment_columns(month), dtype=float)
    total = now.sum()
    out["(%)"] = (now / total) if total else 0
    out["Today"] = now
    out["Variance"] = now - prev
    out["Budget"] = budget
    out["Variance to Budget"] = now - budget
    out["ST-LY"] = stly
    out["Variance to ST-LY"] = now - stly
    out[out.columns[-1]] = lyt

    row = out.sum()
    row["(%)"] = 1.0 if total else 0
    out.loc["TOTAL"] = row
    return out


def build_arr_by_segment(af: pd.DataFrame, bud: pd.DataFrame, as_of: date, month: date,
                         segments: list) -> pd.DataFrame:
    """ARR derived from the revenue and rooms blocks, as the workbook does.

    There is no share column: a share of an average rate is not a meaningful figure.
    """
    rev = build_by_segment(af, bud, as_of, month, segments, measure="revenue")
    rms = build_by_segment(af, bud, as_of, month, segments, measure="rooms")
    cols = [c for c in _segment_columns(month) if c != "(%)"]
    out = pd.DataFrame(index=rev.index, columns=cols, dtype=float)

    def ratio(a, b):
        return pd.Series([metrics.arr(x, y) for x, y in zip(a, b)], index=rev.index)

    out["Today"] = ratio(rev["Today"], rms["Today"])
    out["Budget"] = ratio(rev["Budget"], rms["Budget"])
    out["ST-LY"] = ratio(rev["ST-LY"], rms["ST-LY"])
    out[cols[-1]] = ratio(rev[cols[-1]], rms[cols[-1]])
    yesterday = ratio(rev["Today"] - rev["Variance"], rms["Today"] - rms["Variance"])
    out["Variance"] = out["Today"] - yesterday
    out["Variance to Budget"] = out["Today"] - out["Budget"]
    out["Variance to ST-LY"] = out["Today"] - out["ST-LY"]
    return out


def build_twelve_months(af: pd.DataFrame, bud: pd.DataFrame, as_of: date, this_month: date,
                        measure: str = "revenue",
                        segments: Optional[list] = None) -> pd.DataFrame:
    """The reporting segments only: comp and house-use are not sellable business."""
    key = MEASURE_KEY[measure]
    out = pd.DataFrame(index=[_month_label(m) for m in periods.month_options(this_month)],
                       columns=MONTH_COLUMNS, dtype=float)

    for month in periods.month_options(this_month):
        start, end = periods.month_bounds(month)
        ly_start = periods.last_year_month(month)
        ly_end = periods.month_end(ly_start)
        label = _month_label(month)

        otb = getattr(metrics.totals(af, as_of, start, end, segments=segments), key)
        prev = getattr(metrics.totals(af, as_of - timedelta(days=1), start, end,
                                      segments=segments), key)
        stly = getattr(metrics.totals(af, periods.same_time_last_year(as_of),
                                      ly_start, ly_end, segments=segments), key)
        lyt = getattr(metrics.totals(af, ly_end, ly_start, ly_end,
                                     segments=segments), key)
        budget = metrics.budget_month(bud, month, BUDGET_FIELD[measure])

        out.loc[label] = [otb, otb - prev, budget, otb - budget, stly, otb - stly, lyt]
    return out


def build_online_offline(af: pd.DataFrame, as_of: date, this_month: date,
                         segments: Optional[list] = None) -> pd.DataFrame:
    cols = ["Online", "Online %", "Offline", "Offline %"]
    out = pd.DataFrame(index=[_month_label(m) for m in periods.month_options(this_month)],
                       columns=cols, dtype=float)

    # Online must be counted on the same basis as the total, or a channel the site does
    # not report would push the split past 100% and leave the other side negative.
    online_segments = [s for s in ONLINE_SEGMENTS
                       if segments is None or s in segments]

    for month in periods.month_options(this_month):
        start, end = periods.month_bounds(month)
        total = metrics.totals(af, as_of, start, end, segments=segments).revenue
        online = (metrics.totals(af, as_of, start, end,
                                 segments=online_segments).revenue
                  if online_segments else 0.0)
        offline = total - online
        out.loc[_month_label(month)] = [
            online, online / total if total else 0,
            offline, offline / total if total else 0,
        ]
    return out


YTD_COLUMNS = ["YTD", "Budget", "Variance"]


def ytd_budget(bud: pd.DataFrame, fiscal_start: date, as_of: date, field: str,
               segment: str) -> float:
    """Whole months up to last month, plus this month by days elapsed (workbook P160)."""
    this_month = periods.month_start(as_of)
    last_month = this_month - timedelta(days=1)
    whole = (metrics.budget_range(bud, fiscal_start, last_month, field, segment=segment)
             if fiscal_start <= last_month else 0.0)
    return whole + metrics.budget_prorated(bud, as_of, field, segment=segment)


def split_is_sound(on_pct: float, off_pct: float, empty: bool = False) -> bool:
    """A share outside 0-100%, or a pair that misses 100%, cannot be drawn honestly.
    A month with no revenue at all is empty rather than wrong."""
    for share in (on_pct, off_pct):
        if share is None or pd.isna(share) or share < 0 or share > 1:
            return False
    if empty and on_pct == 0 and off_pct == 0:
        return True
    return abs((on_pct + off_pct) - 1.0) <= 0.001


def online_rows(oo: pd.DataFrame) -> str:
    """One line per month: the online figure, the split, then the offline figure."""
    out = []
    for month in oo.index:
        on, off = oo.loc[month, "Online"], oo.loc[month, "Offline"]
        on_pct, off_pct = oo.loc[month, "Online %"], oo.loc[month, "Offline %"]
        if split_is_sound(on_pct, off_pct, empty=not (on or off)):
            bar = (f'<td class="split"><span style="width:{on_pct * 100:.2f}%;'
                   f'background:{ONLINE_COLOURS["Online"]}"></span>'
                   f'<span style="width:{off_pct * 100:.2f}%;'
                   f'background:{ONLINE_COLOURS["Offline"]}"></span></td>')
        else:
            bar = ('<td class="split err" title="The two shares do not add up to '
                   'the whole, so the split cannot be shown.">Error</td>')
        out.append(
            f'<tr><th>{html_escape(str(month))}</th>'
            f'<td class="num">{on:,.0f} ({on_pct:.1%})</td>'
            f'{bar}'
            f'<td class="num">{off:,.0f} ({off_pct:.1%})</td></tr>')
    return (tables.HTML_CSS + ONLINE_CSS + '<div class="dor-wrap">'
            '<table class="dor online"><thead><tr><th></th><th>Online</th>'
            '<th>Share</th><th>Offline</th></tr></thead><tbody>'
            + "".join(out) + "</tbody></table></div>")


ONLINE_CSS = """
<style>
  table.dor.online th { white-space:nowrap; width:1%; }
  table.dor.online td.num { white-space:nowrap; width:1%; }
  table.dor.online td.split { padding:3px 8px; }
  /* The two pale fills need an outline, or a small share vanishes into the page. */
  table.dor.online td.split { white-space:nowrap; }
  table.dor.online td.split span { display:inline-block; height:18px; line-height:18px;
        font-size:0.72rem; color:#1E2F45; text-align:center; overflow:hidden;
        vertical-align:middle; box-sizing:border-box;
        border:1px solid #1E2F45; }
  table.dor.online td.split span + span { border-left:none; }
  table.dor.online td.split.err { color:#C62828; font-weight:600; text-align:center; }
</style>
"""


def online_chart(oo: pd.DataFrame) -> go.Figure:
    """Share of room revenue by channel, one full-width bar per month.

    Every bar is the same length, so the eye compares the split rather than the size of
    the month; the label carries the money and the share together.
    """
    months = list(oo.index)
    fig = go.Figure()
    for name in ("Online", "Offline"):
        share = oo[f"{name} %"]
        fig.add_trace(go.Bar(
            y=months, x=share, name=name, orientation="h",
            marker=dict(color=ONLINE_COLOURS[name]),
            text=[f"{v:,.0f} ({p:.0%})" for v, p in zip(oo[name], share)],
            textposition="outside", cliponaxis=False,
            textfont=dict(family="Calibri, sans-serif", size=11, color="#1E2F45"),
            hovertemplate="%{y} · " + name + "<br>%{text}<extra></extra>"))
    fig.update_layout(
        barmode="stack", height=max(320, 26 * len(months) + 90),
        margin=dict(l=8, r=8, t=10, b=40),
        xaxis=dict(title="Room Revenue (%)", tickformat=".0%", range=[0, 1]),
        yaxis=dict(title=None, autorange="reversed"),
        legend=dict(orientation="h", y=-0.14, x=0.5, xanchor="center"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Calibri, sans-serif"))
    return fig


def build_fiscal_months(af: pd.DataFrame, as_of: date, fy_start_month: int, segments: list,
                        measure: str = "revenue", to_date: bool = False,
                        bud: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Segment x fiscal-month grid. Closed months snapshot at their own end.

    `to_date` caps the current month's stay range at the as-of date (the workbook's YTD
    block) and closes the grid with the year-to-date total, budget and variance.
    """
    key = MEASURE_KEY[measure]
    fiscal_start = periods.fiscal_year_start(as_of, fy_start_month)
    months = [fiscal_start + pd.DateOffset(months=i) for i in range(12)]
    months = [m.date() for m in months]
    labels = [_month_label(m) for m in months]

    out = pd.DataFrame(0.0, index=list(segments), columns=labels)
    for month, label in zip(months, labels):
        start, end = periods.month_bounds(month)
        snapshot = metrics.production_as_of(start, end, as_of)
        stay_end = min(end, as_of) if to_date and start <= as_of <= end else end
        if to_date and as_of < start:
            continue
        got = metrics.by_group(af, snapshot, start, stay_end, by="ms_dor", index=list(segments))
        out[label] = got[key].values

    if to_date and bud is not None:
        out["YTD"] = out[labels].sum(axis=1)
        out["Budget"] = [ytd_budget(bud, fiscal_start, as_of, BUDGET_FIELD[measure], s)
                         for s in segments]
        out["Variance"] = out["YTD"] - out["Budget"]

    out.loc["TOTAL"] = out.sum()
    return out


HEADLINE_SUBS = {"Today's Pickup", "Variance to Budget", "Variance to STLY"}


SEG_SHADE = {"ST-LY": "shade", "Variance to ST-LY": "shade"}
MONTH_SHADE = {"STLY": "shade", "Variance to STLY": "shade", "Total LY": "shade"}
MONTH_BORDERS = ["OTB", "Budget", "STLY"]
ONLINE_BORDERS = ["Online", "Offline"]
# The month-end forecast entered on GMEmail, by the group it belongs to.
FB_FORECAST_LINES = {"Food": "Food Revenue", "Beverage": "Beverage Revenue",
                     "Others": "Other F&B Revenue"}
SEG_VARIANCE = ["Variance", "Variance to Budget", "Variance to ST-LY"]


def segment_borders(cols: list) -> list:
    """One rule per reading group: share, today, budget, last year, last year's total."""
    return [c for c in ("(%)", "Today", "Budget", "ST-LY", cols[-1]) if c in cols]


def segment_shade(cols: list) -> dict:
    """Last year in grey. The budget columns are grouped by their border alone."""
    out = dict(SEG_SHADE)
    out[cols[-1]] = "shade"
    return out


CARD_NOTES = {
    "Total Stock": "Sum of rooms available for the month.",
    "Total Rooms Available": "Total Stock, less rooms taken out of service, rooms "
                             "held for maintenance, complimentary rooms and "
                             "house-use rooms.",
    "Total DFS": "Rooms recorded as definitely out of service for the month.",
    "Total ROOS": "Rooms recorded as out of order for the month.",
    "Total Complimentary Room": "Rooms given free of charge during the month.",
    "Total House Use Room": "Rooms occupied by the hotel for its own use during "
                            "the month.",
    "Rooms Available to Sell": "Total Rooms Available for the nights still to come, "
                               "less the rooms already booked for those nights.",
    "Minimum ARR Required": "The revenue still needed to reach budget, divided by "
                            "the rooms left to sell. A dash indicates that budget "
                            "has already been met.",
}

CAPACITY_FIELDS = (("Total DFS", "dfs"), ("Total ROOS", "roos"),
                   ("Total Complimentary Room", "comp"),
                   ("Total House Use Room", "house_use"))


def rooms_to_sell(av: pd.DataFrame, lo: date, hi: date) -> float:
    """Stock left over these days once sold, blocked and given-away rooms come out."""
    if hi < lo:
        return 0.0
    taken = ("room_sold", "comp", "house_use", "dfs", "roos")
    return (metrics.avail_metric(av, lo, hi, "total_stock")
            - sum(metrics.avail_metric(av, lo, hi, f) for f in taken))


def rooms_available(av: pd.DataFrame, lo: date, hi: date) -> float:
    """Stock that could actually be sold: what is left after every blocked room."""
    fields = ("dfs", "roos", "comp", "house_use")
    return (metrics.avail_metric(av, lo, hi, "total_stock")
            - sum(metrics.avail_metric(av, lo, hi, f) for f in fields))


def _card(label: str, value: float, sub: float) -> dict:
    return {"label": label, "value": value, "sub": sub, "note": CARD_NOTES[label]}


def stock_card(av: pd.DataFrame, month: date) -> list:
    """The month's whole room stock, before anything is taken out of it."""
    start, end = periods.month_bounds(month)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    return [_card("Total Stock",
                  metrics.avail_metric(av, start, end, "total_stock"),
                  metrics.avail_metric(av, ly_start, ly_end, "total_stock"))]


def capacity_cards(av: pd.DataFrame, month: date) -> list:
    """What the stock breaks down into, each a month total with last year beneath."""
    start, end = periods.month_bounds(month)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    out = [_card("Total Rooms Available", rooms_available(av, start, end),
                 rooms_available(av, ly_start, ly_end))]
    for label, field in CAPACITY_FIELDS:
        out.append(_card(label, metrics.avail_metric(av, start, end, field),
                         metrics.avail_metric(av, ly_start, ly_end, field)))
    return out


def _headline_formats() -> dict:
    return {"Room Revenue": "money", "RNs": "int", "Occ %": "pct",
            "ARR": "money"}


def _segment_formats(cols: list[str], measure: str) -> dict:
    kind = "money" if measure == "revenue" else "int"
    fmt = {c: kind for c in cols}
    fmt["(%)"] = "pct"
    return fmt


def render(bundle, sel) -> None:
    af, av, bud = bundle.actual_forecast, bundle.availability, bundle.monthly_budget
    segments = bundle.segments
    month = filters.month_picker("pick_month")
    label = month.strftime("%B %Y")

    tables.warn_unmapped("market segments", bundle.unmapped_segments)

    hl = build_headline(af, av, bud, sel.as_of, month, segments)
    ex = build_extras(af, av, bud, sel.as_of, month, segments)

    # --- how far the month has come against budget ---
    st.markdown(
        tables.HTML_CSS
        + '<div style="display:flex;gap:34px;justify-content:center;margin-bottom:10px">'
        + tables.donut(ex["revenue_pct"], "(%) Room Revenue Budget Achieved")
        + tables.donut(ex["rooms_pct"], "(%) Room Budget Achieved")
        + "</div>",
        unsafe_allow_html=True)

    tables.section(f"Pickup Overview — {label}")
    tables.show_html(hl, formats=_headline_formats(), sub_rows=HEADLINE_SUBS,
                     signed_rows=HEADLINE_SUBS, border_before=HEADLINE_COLUMNS,
                     equal_cols=True)

    one, rest = st.columns([1, 5])
    with one:
        tables.show_kpis(stock_card(av, month))
    with rest:
        tables.show_kpis(capacity_cards(av, month))

    left, right = st.columns(2)
    with left:
        tables.show_kpis([_card("Rooms Available to Sell", ex["rooms_available"], None)],
                         fmt=tables.INT)
    with right:
        tables.show_kpis([_card("Minimum ARR Required",
                                None if isinstance(ex["min_arr"], str)
                                else ex["min_arr"], None)], fmt=tables.MONEY)

    st.divider()
    for measure, title in (("revenue", "Room Revenue"), ("rooms", "Rooms Sold")):
        tables.section(f"{title} by Market Segment — {label}")
        block = build_by_segment(af, bud, sel.as_of, month, segments, measure=measure)
        cols = list(block.columns)
        tables.show_html(block, formats=_segment_formats(cols, measure),
                         variance=SEG_VARIANCE, border_before=segment_borders(cols),
                         shade_cols=segment_shade(cols), bar_cols=["(%)"],
                         equal_cols=True)
        if measure == "rooms":
            tables.footnote("Complimentary rooms and house-use rooms are excluded.")

    tables.section(f"ARR by Market Segment — {label}")
    arr_block = build_arr_by_segment(af, bud, sel.as_of, month, segments)
    arr_cols = list(arr_block.columns)
    tables.show_html(arr_block, formats={c: "money" for c in arr_cols},
                     variance=SEG_VARIANCE, border_before=segment_borders(arr_cols),
                     shade_cols=segment_shade(arr_cols), equal_cols=True)

    st.divider()
    for measure, title in (("revenue", "Room Revenue"), ("rooms", "Room Sold")):
        tables.section(f"{title} Overall 12 Months")
        grid = build_twelve_months(af, bud, sel.as_of, periods.month_start(sel.as_of),
                                   measure=measure, segments=segments)
        kind = "money" if measure == "revenue" else "int"
        tables.show_html(grid, formats={c: kind for c in grid.columns},
                         variance=["Pickup", "Variance", "Variance to STLY"],
                         border_before=MONTH_BORDERS, shade_cols=MONTH_SHADE,
                         equal_cols=True)

    tables.section("Room Revenue — Online vs Offline",
                   (f"Online covers the {', '.join(ONLINE_SEGMENTS)} segments.",))
    oo = build_online_offline(af, sel.as_of, periods.month_start(sel.as_of),
                              segments=segments)
    st.markdown(online_rows(oo), unsafe_allow_html=True)

    st.divider()
    for to_date, heading in ((False, "Actual + OTB"), (True, "YTD")):
        for measure, title in (("revenue", "Room Revenue"), ("rooms", "Room Sold")):
            tables.section(f"{heading} {title} by Segment")
            grid = build_fiscal_months(af, sel.as_of, bundle.fy_start_month, segments,
                                       measure=measure, to_date=to_date, bud=bud)
            kind = "money" if measure == "revenue" else "int"
            borders = [grid.columns[0]] + [c for c in YTD_COLUMNS if c in grid.columns][:1]
            tables.show_html(grid, formats={c: kind for c in grid.columns},
                             variance=["Variance"], border_before=borders, equal_cols=True)


def fb_forecast_otb(store: pd.DataFrame, as_of: date, month: date) -> dict:
    """The month-end forecast per F&B group, as entered on the GMEmail tab."""
    from dashboard.tabs import forecaster

    ledger = forecaster.load_ledger(store, as_of, month)
    return {group: float(ledger.get(line) or 0.0)
            for group, line in FB_FORECAST_LINES.items()}


def _stamp_text(when) -> str:
    return f"Last saved {when:%d %b %Y %H:%M} UTC" if when else "Not saved yet"
