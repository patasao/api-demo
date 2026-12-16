"""Market Segments tab: OTB revenue, rooms sold and ARR by day of week, this year vs ST-LY."""

from datetime import date

import pandas as pd
import streamlit as st

import plotly.graph_objects as go

from dashboard.core import metrics, periods
from dashboard.ui import filters, tables, theme

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TOTAL = "Segment Total"
TY, LY = "This Year", "ST-LY"

NOTES = ("Complimentary rooms and house-use rooms are excluded.",)


LY_TOTAL = "LY Total"

def _columns() -> pd.MultiIndex:
    pairs = ([(d, s) for d in WEEKDAYS for s in (TY, LY)]
             + [(TOTAL, TY), (TOTAL, LY), (TOTAL, LY_TOTAL)])
    return pd.MultiIndex.from_tuples(pairs)


def _weekday_pivot(af: pd.DataFrame, as_of: date, start: date, end: date,
                   segments: list, key: str) -> pd.DataFrame:
    """Segment x weekday sums for one as-of snapshot."""
    out = pd.DataFrame(0.0, index=list(segments), columns=WEEKDAYS)
    if af is None or af.empty:
        return out
    part = af[(af["as_of"] == pd.Timestamp(as_of))
              & af["stay_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if part.empty:
        return out
    part = part.assign(weekday=part["stay_date"].dt.dayofweek)
    grouped = part.groupby(["ms_dor", "weekday"])[key].sum()
    for (seg, wd), value in grouped.items():
        if seg in out.index:
            out.loc[seg, WEEKDAYS[wd]] += value
    return out


def build_block(af: pd.DataFrame, as_of: date, month: date, segments: list,
                measure: str = "revenue") -> pd.DataFrame:
    """One of the three blocks. `measure` is revenue, rooms or arr."""
    start, end = periods.month_bounds(month)
    ly_start = periods.last_year_month(month)
    ly_end = periods.month_end(ly_start)
    ly_as_of = periods.same_time_last_year(as_of)

    ty_rev = _weekday_pivot(af, as_of, start, end, segments, "revenue_net")
    ty_rms = _weekday_pivot(af, as_of, start, end, segments, "room_sold")
    ly_rev = _weekday_pivot(af, ly_as_of, ly_start, ly_end, segments, "revenue_net")
    ly_rms = _weekday_pivot(af, ly_as_of, ly_start, ly_end, segments, "room_sold")
    # Last year's month as it finally closed, not where it stood a year ago today.
    full_rev = _weekday_pivot(af, ly_end, ly_start, ly_end, segments, "revenue_net")
    full_rms = _weekday_pivot(af, ly_end, ly_start, ly_end, segments, "room_sold")

    if measure == "revenue":
        ty, ly = ty_rev, ly_rev
    elif measure == "rooms":
        ty, ly = ty_rms, ly_rms
    else:
        ty, ly = _ratio_frame(ty_rev, ty_rms), _ratio_frame(ly_rev, ly_rms)

    second = "YoY Variance" if measure == "arr" else "Mix (%)"
    index = pd.MultiIndex.from_tuples(
        [(s, r) for s in segments for r in ("Value", second)]
        + [("Weekday Total", "Value"), ("Weekday Total", second)]
    )
    out = pd.DataFrame(index=index, columns=_columns(), dtype=float)

    if measure == "arr":
        ty_tot = _ratio_row(ty_rev.sum(), ty_rms.sum())
        ly_tot = _ratio_row(ly_rev.sum(), ly_rms.sum())
    else:
        ty_tot, ly_tot = ty.sum(), ly.sum()

    for seg in segments:
        for day in WEEKDAYS:
            out.loc[(seg, "Value"), (day, TY)] = ty.loc[seg, day]
            out.loc[(seg, "Value"), (day, LY)] = ly.loc[seg, day]
        out.loc[(seg, "Value"), (TOTAL, TY)] = _row_total(ty, ty_rev, ty_rms, seg, measure)
        out.loc[(seg, "Value"), (TOTAL, LY)] = _row_total(ly, ly_rev, ly_rms, seg, measure)
        out.loc[(seg, "Value"), (TOTAL, LY_TOTAL)] = _row_total(
            _ratio_frame(full_rev, full_rms) if measure == "arr"
            else (full_rev if measure == "revenue" else full_rms),
            full_rev, full_rms, seg, measure)

    for day in WEEKDAYS:
        out.loc[("Weekday Total", "Value"), (day, TY)] = ty_tot[day]
        out.loc[("Weekday Total", "Value"), (day, LY)] = ly_tot[day]
    out.loc[("Weekday Total", "Value"), (TOTAL, TY)] = _grand(ty_rev, ty_rms, measure)
    out.loc[("Weekday Total", "Value"), (TOTAL, LY)] = _grand(ly_rev, ly_rms, measure)
    out.loc[("Weekday Total", "Value"), (TOTAL, LY_TOTAL)] = _grand(full_rev, full_rms,
                                                                    measure)

    _fill_second_row(out, segments, second, measure)
    return out


def _ratio_frame(rev: pd.DataFrame, rms: pd.DataFrame) -> pd.DataFrame:
    return (rev / rms.where(rms != 0)).fillna(0)


def _ratio_row(rev: pd.Series, rms: pd.Series) -> pd.Series:
    return (rev / rms.where(rms != 0)).fillna(0)


def _row_total(frame, rev, rms, seg, measure):
    if measure == "arr":
        return metrics.arr(rev.loc[seg].sum(), rms.loc[seg].sum())
    return frame.loc[seg].sum()


def _grand(rev, rms, measure):
    if measure == "arr":
        return metrics.arr(rev.values.sum(), rms.values.sum())
    return (rev if measure == "revenue" else rms).values.sum()


def _fill_second_row(out: pd.DataFrame, segments: list, second: str, measure: str) -> None:
    total_row = out.loc[("Weekday Total", "Value")]
    for seg in segments:
        value = out.loc[(seg, "Value")]
        if measure == "arr":
            for day in WEEKDAYS + [TOTAL]:
                out.loc[(seg, second), (day, TY)] = value[(day, TY)] - value[(day, LY)]
                out.loc[(seg, second), (day, LY)] = float("nan")
            out.loc[(seg, second), (TOTAL, LY_TOTAL)] = float("nan")
        else:
            for day in WEEKDAYS + [TOTAL]:
                for side in (TY, LY):
                    denom = total_row[(day, side)]
                    out.loc[(seg, second), (day, side)] = value[(day, side)] / denom if denom else 0
            whole = total_row[(TOTAL, LY_TOTAL)]
            out.loc[(seg, second), (TOTAL, LY_TOTAL)] = (
                value[(TOTAL, LY_TOTAL)] / whole if whole else 0)

    if measure == "arr":
        for day in WEEKDAYS + [TOTAL]:
            out.loc[("Weekday Total", second), (day, TY)] = (
                total_row[(day, TY)] - total_row[(day, LY)])
            out.loc[("Weekday Total", second), (day, LY)] = float("nan")
        return

    for side in (TY, LY):
        grand = total_row[(TOTAL, side)]
        for day in WEEKDAYS + [TOTAL]:
            out.loc[("Weekday Total", second), (day, side)] = (
                total_row[(day, side)] / grand if grand else 0)
    # The total is the whole of itself, so its own share is 100% - shown, not blank.
    out.loc[("Weekday Total", second), (TOTAL, LY_TOTAL)] = (
        1.0 if total_row[(TOTAL, LY_TOTAL)] else 0)


HEATMAPS = (("revenue", "Room Revenue"), ("rooms", "Room Sold"), ("arr", "ARR"))

SCALE_NOTE = (
    '<div style="text-align:center;font-family:Calibri,sans-serif;font-size:0.74rem;'
    'color:#5A6678;margin-top:-6px">'
    '<span style="display:inline-flex;align-items:center;gap:6px">'
    'Quietest day'
    '<span style="display:inline-block;width:78px;height:11px;border:1px solid #B8C4D2;'
    'background:linear-gradient(to right,#FFFFFF,#2F5D8A)"></span>'
    'Busiest day</span><br>'
    'Each market segment is shaded against its own week, so a small segment still shows '
    'its best day. Hover a cell for the figure.</div>')


def heatmap_frame(block: pd.DataFrame, measure: str) -> pd.DataFrame:
    """This year's value per segment and weekday, pulled out of a finished block."""
    rows = [i[0] for i in block.index if i[1] == "Value" and i[0] != "Weekday Total"]
    out = pd.DataFrame(
        [[block.loc[(seg, "Value"), (day, TY)] for day in WEEKDAYS] for seg in rows],
        index=rows, columns=[d[:3] for d in WEEKDAYS])
    return out


def stack_index(block: pd.DataFrame) -> pd.DataFrame:
    """Fold the segment and category columns into one, the segment naming its own rows."""
    rows, index, headers = [], [], []
    blank = {c: float("nan") for c in block.columns}
    for segment in dict.fromkeys(i[0] for i in block.index):
        headers.append(segment)
        rows.append(blank)
        index.append(segment)
        for category in [i[1] for i in block.index if i[0] == segment]:
            rows.append(block.loc[(segment, category)].to_dict())
            index.append(f"- {category}")
    out = pd.DataFrame(rows, index=index, columns=block.columns)
    out.attrs["headers"] = headers
    return out


def _formats(block: pd.DataFrame, measure: str) -> dict:
    kind = {"revenue": "money", "rooms": "int", "arr": "money"}[measure]
    return {c: kind for c in block.columns}


def row_formats(block: pd.DataFrame, measure: str) -> dict:
    """The mix row is a share of its weekday, so it reads as a percentage."""
    if measure == "arr":
        return {}
    return {label: "pct0" for label in block.index if label[1] == "Mix (%)"}


def signed_rows(block: pd.DataFrame, measure: str) -> set:
    """A year-on-year move carries its sign and its colour."""
    if measure != "arr":
        return set()
    return {label for label in block.index if label[1] == "YoY Variance"}


def scale_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Colour each segment against its own week, not against the biggest segment.

    Shared shading would leave every small segment a flat pale row; per-segment shading
    answers the question actually being asked - which day is this segment's best.
    """
    out = frame.astype(float)
    span = out.max(axis=1) - out.min(axis=1)
    scaled = out.sub(out.min(axis=1), axis=0).div(span.where(span != 0), axis=0)
    return scaled.fillna(0.0)


def _heat_chart(frame: pd.DataFrame, title: str, money: bool) -> go.Figure:
    """A small, label-free grid: it is for spotting the hot corner, not for reading off."""
    fig = go.Figure(go.Heatmap(
        z=scale_rows(frame).values, x=list(frame.columns), y=list(frame.index),
        customdata=frame.values,
        colorscale=[[0, "#FFFFFF"], [1, theme.BRAND_PRIMARY]],
        zmin=0, zmax=1, showscale=False,
        hovertemplate="%{y} · %{x}<br>%{customdata:,.2f}<extra></extra>" if money
        else "%{y} · %{x}<br>%{customdata:,.0f}<extra></extra>"))
    fig.update_layout(
        title=title, height=300, margin=dict(l=6, r=6, t=34, b=6),
        font=dict(family="Calibri, sans-serif", size=11),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(side="top", tickfont=dict(size=10)),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)))
    return tables.fix_axes(fig)


def render(bundle, sel) -> None:
    month = filters.month_picker("ms_month")
    label = month.strftime("%B %Y")
    tables.warn_unmapped("market segments", bundle.unmapped_segments)

    st.markdown(f"##### At a glance — {label}")
    columns = st.columns(len(HEATMAPS))
    for i, (col, (measure, title)) in enumerate(zip(columns, HEATMAPS)):
        block = build_block(bundle.actual_forecast, sel.as_of, month,
                            bundle.segments, measure=measure)
        with col:
            st.plotly_chart(_heat_chart(heatmap_frame(block, measure), title,
                                        measure != "rooms"), width="stretch",
                            config=tables.PLOTLY_CONFIG)
            # Under the middle chart, so the note sits in the centre of the row.
            if i == 1:
                st.markdown(SCALE_NOTE, unsafe_allow_html=True)
    st.divider()

    for measure, title in (("revenue", "OTB Room Revenue"), ("rooms", "OTB Rooms Sold"),
                           ("arr", "OTB ARR")):
        tables.section(f"{title} — {label}", NOTES if measure == "rooms" else None)
        block = build_block(bundle.actual_forecast, sel.as_of, month,
                            bundle.segments, measure=measure)
        shown = stack_index(block)
        stacked_formats = {f"- {k[1]}": v
                           for k, v in row_formats(block, measure).items()}
        tables.show_html(shown, formats=_formats(shown, measure),
                         row_formats=stacked_formats,
                         signed_rows=[f"- {i[1]}" for i in signed_rows(block, measure)],
                         section_rows=shown.attrs["headers"])
        st.divider()
