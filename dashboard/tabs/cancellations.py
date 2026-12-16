"""Cancellations tab: how much business was booked versus fell away.

The workbook needs a LET + SEQUENCE + two SUMIFS per cell. Here it is one pivot of
(as_of x stay_date) and a diff along the as-of axis.
"""

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.core import periods
from dashboard.ui import filters, tables, theme

CXL, PICK, NET, PCT = "Cancellations", "Pickup", "Net Pickup", "CXL (%) of Pickup"
MEASURES = [CXL, PICK, NET, PCT]
TOTAL_MTD = "Total MTD"
MEASURE_COL = {"revenue": "revenue_net", "rooms": "room_sold"}

NOTES = ("Cancellations are shown as negative figures. Net Pickup is Pickup plus "
         "Cancellations.",)

def _diff_pivot(af: pd.DataFrame, as_ofs: list, stay_from: date, stay_to: date,
                column: str) -> pd.DataFrame:
    """Day-over-day change per (segment, stay_date), one column per as-of date."""
    baseline = as_ofs[0] - timedelta(days=1)
    wanted = [pd.Timestamp(d) for d in [baseline] + list(as_ofs)]
    empty = pd.DataFrame(columns=wanted[1:])

    if af is None or af.empty:
        return empty
    part = af[af["stay_date"].between(pd.Timestamp(stay_from), pd.Timestamp(stay_to))
              & af["as_of"].isin(wanted)]
    if part.empty:
        return empty

    pivot = part.pivot_table(index=["ms_dor", "stay_date"], columns="as_of",
                             values=column, aggfunc="sum")
    pivot = pivot.reindex(columns=wanted).fillna(0)
    return pivot.diff(axis=1).iloc[:, 1:]


def _index(segments: list) -> pd.MultiIndex:
    rows = [(s, m) for s in list(segments) + ["TOTAL"] for m in MEASURES]
    return pd.MultiIndex.from_tuples(rows)


def _fill(out: pd.DataFrame, cxl: pd.DataFrame, pick: pd.DataFrame,
          segments: list, columns: list) -> None:
    listed = list(segments)
    for seg in listed + ["TOTAL"]:
        if seg == "TOTAL":
            # SUMIF over the listed segment rows, so unlisted ones (COMP, HOUSEUSE) drop out.
            c = _only(cxl, listed).sum() if not cxl.empty else None
            p = _only(pick, listed).sum() if not pick.empty else None
        else:
            c = cxl.loc[seg].sum() if (not cxl.empty and seg in cxl.index.get_level_values(0)) else None
            p = pick.loc[seg].sum() if (not pick.empty and seg in pick.index.get_level_values(0)) else None

        for col in columns:
            key = pd.Timestamp(col) if isinstance(col, date) else col
            cv = float(c.get(key, 0)) if c is not None else 0.0
            pv = float(p.get(key, 0)) if p is not None else 0.0
            out.loc[(seg, CXL), col] = cv
            out.loc[(seg, PICK), col] = pv
            out.loc[(seg, NET), col] = cv + pv
            out.loc[(seg, PCT), col] = _pct(cv, pv)


def _only(frame: pd.DataFrame, segments: list) -> pd.DataFrame:
    keep = frame.index.get_level_values(0).isin(segments)
    return frame[keep]


def _pct(cxl: float, pick: float) -> float:
    if pick:
        return abs(cxl / pick)
    net = cxl + pick
    return abs(cxl / net) if net else 0


def build_daily_grid(af: pd.DataFrame, as_of: date, month: date, segments: list,
                     measure: str = "revenue") -> pd.DataFrame:
    """Movement per as-of day of the as-of month, for stay dates in the selected month."""
    a_start, a_end = periods.month_bounds(as_of)
    as_ofs = [a_start + timedelta(days=i) for i in range((a_end - a_start).days + 1)]
    stay_from, stay_to = periods.month_bounds(month)

    live = [d for d in as_ofs if d <= as_of]
    diff = _diff_pivot(af, live, stay_from, stay_to, MEASURE_COL[measure]) if live \
        else pd.DataFrame()
    cxl = diff.clip(upper=0) if not diff.empty else diff
    pick = diff.clip(lower=0) if not diff.empty else diff

    out = pd.DataFrame(0.0, index=_index(segments), columns=as_ofs + [TOTAL_MTD])
    _fill(out, cxl, pick, segments, as_ofs)

    for seg in list(segments) + ["TOTAL"]:
        c = out.loc[(seg, CXL), as_ofs].sum()
        p = out.loc[(seg, PICK), as_ofs].sum()
        out.loc[(seg, CXL), TOTAL_MTD] = c
        out.loc[(seg, PICK), TOTAL_MTD] = p
        out.loc[(seg, NET), TOTAL_MTD] = c + p
        out.loc[(seg, PCT), TOTAL_MTD] = _pct(c, p)
    return out


def build_distribution(af: pd.DataFrame, cxl_as_of: date, month: date, segments: list,
                       measure: str = "revenue") -> pd.DataFrame:
    """Movement on one as-of date, spread across the stay dates it affected."""
    stay_from, stay_to = periods.month_bounds(month)
    days = [stay_from + timedelta(days=i) for i in range((stay_to - stay_from).days + 1)]
    diff = _diff_pivot(af, [cxl_as_of], stay_from, stay_to, MEASURE_COL[measure])

    out = pd.DataFrame(0.0, index=_index(segments), columns=days)
    if diff.empty:
        return out

    listed = list(segments)
    flat = diff.iloc[:, 0]
    for seg in listed + ["TOTAL"]:
        part = flat[flat.index.get_level_values(0).isin(listed)] if seg == "TOTAL" else (
            flat.loc[seg] if seg in flat.index.get_level_values(0) else None)
        if part is None:
            continue
        by_stay = part.groupby(level=-1).sum() if seg == "TOTAL" else part.groupby(level=0).sum()
        for day in days:
            v = float(by_stay.get(pd.Timestamp(day), 0))
            cv, pv = min(v, 0.0), max(v, 0.0)
            out.loc[(seg, CXL), day] = cv
            out.loc[(seg, PICK), day] = pv
            out.loc[(seg, NET), day] = v
            out.loc[(seg, PCT), day] = _pct(cv, pv)
    return out


GLANCE = [(CXL, "Cancellations"), (PICK, "Pickup"),
          (NET, "Net Pickup"), (PCT, "CXL (%) of Pickup")]


def glance_frame(grid: pd.DataFrame, movement: str, segments: list) -> pd.Series:
    """The month-to-date total per segment for one movement."""
    rows = [s for s in segments if (s, movement) in grid.index]
    return pd.Series([grid.loc[(s, movement), TOTAL_MTD] for s in rows], index=rows)


def _glance_chart(values: pd.Series, title: str, pct: bool, money: bool) -> go.Figure:
    """One bar per segment. Blue above zero, red below, so a loss reads at a glance."""
    # The share of pickup that cancelled is never good news, so it is always red.
    colours = (["#C62828"] * len(values) if pct
               else [theme.BRAND_PRIMARY if v >= 0 else "#C62828" for v in values])
    text = ([f"{v:.0%}" for v in values] if pct
            else [f"{v:,.0f}" for v in values])
    fig = go.Figure(go.Bar(
        x=list(values.index), y=list(values), marker_color=colours,
        text=text, textposition="outside",
        textfont=dict(family="Calibri, sans-serif", size=10),
        hovertemplate="%{x}<br>%{text}<extra></extra>"))
    fig.update_layout(
        title=title, height=300, margin=dict(l=8, r=8, t=36, b=70),
        xaxis=dict(title=None, tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(title=("%" if pct else ("Room Revenue" if money else "Rooms")),
                   tickformat=".0%" if pct else ",.0f", zeroline=True,
                   zerolinecolor="#B8C4D2"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Calibri, sans-serif"))
    return tables.fix_axes(fig)


def _formats(cols, measure: str) -> dict:
    return {c: ("money" if measure == "revenue" else "int") for c in cols}


def row_formats(grid: pd.DataFrame) -> dict:
    """The share row is a proportion of the pickup, so it reads as a percentage."""
    return {label: "pct0" for label in grid.index if label[1] == PCT}


def signed_rows(grid: pd.DataFrame) -> set:
    """Movement rows carry their sign and their colour; the share row does not."""
    return {label for label in grid.index if label[1] in (CXL, PICK, NET)}


def render(bundle, sel) -> None:
    month = filters.month_picker("cxl_month")
    label = month.strftime("%B %Y")
    tables.warn_unmapped("market segments", bundle.unmapped_segments)

    measure = st.radio("Measure", ["revenue", "rooms"], horizontal=True,
                       format_func=lambda m: "Room Revenue" if m == "revenue" else "Rooms Sold",
                       key="cxl_measure")

    grid = build_daily_grid(bundle.actual_forecast, sel.as_of, month,
                            bundle.segments, measure=measure)

    st.markdown(f"##### At a glance — Stay date within {label}")
    money = measure == "revenue"
    for row in range(2):
        for col, (movement, title) in zip(st.columns(2), GLANCE[row * 2:row * 2 + 2]):
            with col:
                st.plotly_chart(
                    _glance_chart(glance_frame(grid, movement, bundle.segments),
                                  title, movement == PCT, money),
                    width="stretch", config=tables.PLOTLY_CONFIG)

    st.divider()
    tables.section(f"Daily Cancellations & Pickup — Stay date within {label}", NOTES)
    tables.show_html(grid, formats=_formats(grid.columns, measure),
                     row_formats=row_formats(grid), signed_rows=signed_rows(grid),
                     group_lines=True, freeze_cols=2)

    st.divider()

    a_start, a_end = periods.month_bounds(sel.as_of)
    as_ofs = [a_start + timedelta(days=i) for i in range((min(a_end, sel.as_of) - a_start).days + 1)]
    tables.section(f"Pickup & Cancellation Distribution — {label}")
    picked = st.selectbox("As of date", as_ofs, index=len(as_ofs) - 1,
                          format_func=lambda d: d.strftime("%d %b %Y"), key="cxl_dist_as_of")
    dist = build_distribution(bundle.actual_forecast, picked, month,
                              bundle.segments, measure=measure)
    tables.show_html(dist, formats=_formats(dist.columns, measure),
                     row_formats=row_formats(dist), signed_rows=signed_rows(dist),
                     group_lines=True, freeze_cols=2)
