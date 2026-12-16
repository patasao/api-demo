"""Rendering helpers: number formats, variance colouring, section headings.

Absent values are held as NaN and shown as "-", matching the workbook's blank-vs-zero
distinction. Zero stays zero.
"""

from datetime import date, datetime
from html import escape as html_escape
from typing import Iterable, Mapping, Optional

import pandas as pd
import streamlit as st

MONEY = "{:,.2f}"
INT = "{:,.0f}"
PCT = "{:.1%}"
PCT0 = "{:.0%}"
PCT2 = "{:.2%}"

# Brand palette: positive in brand blue, negative in the dark red the
# previous dashboard used. Both stay inside the house colours.
UP = "color: #2F5D8A"
DOWN = "color: #C62828"

FORMATS = {"money": MONEY, "int": INT, "pct": PCT, "pct0": PCT0, "pct2": PCT2,
           "arr": MONEY}


def signed(value, fmt: str = MONEY) -> str:
    """A variance reads better with its sign shown. Zero stays unsigned."""
    if value is None or pd.isna(value):
        return "-"
    text = fmt.format(value)
    return f"+{text}" if value > 0 else text


def _signed_formatter(fmt: str):
    return lambda v: signed(v, fmt)


def section(title: str, notes: Optional[Iterable[str]] = None, level: int = 3) -> None:
    st.markdown(f"{'#' * level} {title}")
    for note in notes or ():
        st.caption(note)


def _variance_colour(v):
    if pd.isna(v) or v == 0:
        return ""
    return UP if v > 0 else DOWN


def _col_label(v):
    if isinstance(v, tuple):
        return tuple(_col_label(x) for x in v)
    if isinstance(v, (datetime, pd.Timestamp)):
        return v.strftime("%d %b")
    if isinstance(v, date):
        return v.strftime("%d %b")
    return str(v)


ROW_DATE_FORMAT = "%a %d %b %y"


def _row_label(v):
    if isinstance(v, tuple):
        return tuple(_row_label(x) for x in v)
    if isinstance(v, (datetime, pd.Timestamp, date)):
        return v.strftime(ROW_DATE_FORMAT)
    return str(v)


def _relabel(df: pd.DataFrame, formats: Optional[Mapping], variance: Iterable):
    """Arrow needs uniform label types; dates read better formatted anyway."""
    out = df.copy()
    col_map = {c: _col_label(c) for c in df.columns}
    if isinstance(df.columns, pd.MultiIndex):
        out.columns = pd.MultiIndex.from_tuples([col_map[c] for c in df.columns])
    else:
        out.columns = [col_map[c] for c in df.columns]
    if isinstance(df.index, pd.MultiIndex):
        out.index = pd.MultiIndex.from_tuples([_row_label(i) for i in df.index])
    else:
        out.index = [_row_label(i) for i in df.index]

    fmt = {col_map[k]: v for k, v in (formats or {}).items() if k in col_map}
    var = [col_map[c] for c in variance if c in col_map]
    return out, fmt, var


def styled(df: pd.DataFrame, formats: Optional[Mapping] = None,
           variance: Iterable = (), default: str = "money",
           int_rows: Iterable = ()):
    """A Styler with per-column number formats and signed colouring on variance columns.

    `int_rows` overrides those rows to a whole-number format, for grids that mix counts
    and money in one column.
    """
    df, formats, variance = _relabel(df, formats, variance)

    fmt = {}
    for col in df.columns:
        kind = formats.get(col, default)
        if kind is None:
            continue
        fmt[col] = FORMATS.get(kind, kind)

    variance = [c for c in variance if c in df.columns]
    for col in variance:
        fmt[col] = _signed_formatter(fmt.get(col, MONEY))

    sty = df.style.format(fmt, na_rep="-")
    rows = [r for r in int_rows if r in df.index]
    if rows:
        plain = [c for c in df.columns if c not in variance]
        if plain:
            sty = sty.format(INT, na_rep="-", subset=pd.IndexSlice[rows, plain])
        if variance:
            sty = sty.format(_signed_formatter(INT), na_rep="-",
                             subset=pd.IndexSlice[rows, variance])
    if variance:
        sty = sty.map(_variance_colour, subset=variance)
    return sty


def show(df: pd.DataFrame, formats: Optional[Mapping] = None, variance: Iterable = (),
         default: str = "money", height: Optional[int] = None,
         width: str = "stretch", int_rows: Iterable = ()) -> None:
    if df is None or df.empty:
        st.info("There is no data for the selection you have made.")
        return
    kwargs = {"width": width}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(styled(df, formats, variance, default, int_rows), **kwargs)


def kpi_grid(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Build a labelled metric block: rows carry a 'label' plus one entry per column."""
    out = pd.DataFrame(rows).set_index("label")
    out.index.name = None
    return out[columns]


def fmt_money(v) -> str:
    return "-" if pd.isna(v) else MONEY.format(v)


def fmt_int(v) -> str:
    return "-" if pd.isna(v) else INT.format(v)


def fmt_pct(v) -> str:
    return "-" if pd.isna(v) else PCT.format(v)


def footnote(*lines: str) -> None:
    """A note that belongs under its table rather than under the heading."""
    for line in lines:
        if line:
            st.caption(line)


def warn_unmapped(kind: str, names: list[str]) -> None:
    """Surface mapping gaps instead of letting them show up as silent zeroes."""
    if not names:
        return
    shown = ", ".join(names[:12]) + (" ..." if len(names) > 12 else "")
    st.warning(
        f"{len(names)} {kind} in the data have not been mapped, so they will not "
        f"appear in the tables that list each {kind} individually. The totals do "
        f"still include them. The unmapped entries are: {shown}"
    )


# A chart that answers the scroll wheel steals it from the page, and the hover menu
# only offers zoom, pan and download. Both are switched off everywhere.
PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False,
                 "staticPlot": False}


def fix_axes(fig):
    """Keep the hover labels, drop the zoom, the pan and the drag-to-select."""
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(dragmode=False)
    return fig


HTML_CSS = """
<style>
  /* Each header row is held to a known height so the second row can pin exactly beneath
     the first. Guessing the height clipped the text whenever a label changed it. */
  :root { --dor-hdr: 30px; }
  /* No overflow here: it would create a scroll box and trap the sticky header inside
     it, and it would also give the page a second scrollbar. */
  .dor-wrap { width:100%; }
  /* ...except where a table is too wide to read: then it scrolls sideways on its own
     and the row labels stay pinned, so a column is never orphaned from its name. */
  .dor-wrap.slide { overflow-x:auto; }
  .dor-wrap.slide table.dor { width:auto; min-width:100%; }
  table.dor th.fz0 { left:0; min-width:150px; }
  table.dor th.fz1 { left:150px; min-width:130px; }
  table.dor th.fz, table.dor td.fz { position:sticky; z-index:4;
              background:#FFFFFF; box-shadow:1px 0 0 #e6ebf2; }
  table.dor thead th.fz { z-index:6; background:#2F5D8A !important; }
  table.dor tbody tr.tot th.fz, table.dor tbody tr.key th.fz { background:#E3EAF2; }
  table.dor tbody tr.sect th.fz { background:#2F5D8A !important; }
  /* The outline repeats the frame. Below 100% zoom a collapsed 2px border rounds to the
     same width as the pale 1px grid and loses the tie, so the frame turns grey. */
  table.dor { width:100%; border-collapse:collapse; font-family:Calibri,sans-serif;
              font-size:0.86rem; table-layout:auto; border:1px solid #1E2F45;
              outline:1px solid #1E2F45; outline-offset:-1px; }
  /* Today / MTD / YTD are boxed by a brand navy divider at each group boundary. The
     shadow is the same line again, drawn where zoom cannot round it away. */
  table.dor th.gl, table.dor td.gl { border-left:1px solid #1E2F45 !important;
              box-shadow:inset 1px 0 0 0 #1E2F45; }
  table.dor thead th.grp { border-bottom:1px solid #1E2F45; }
  table.dor td.mix { vertical-align:middle; padding:4px 6px; }
  .mixwrap { display:flex; align-items:stretch; gap:4px; justify-content:center; }
  .mixbar { position:relative; width:30px; border:1px solid #B8C4D2; border-radius:2px;
            overflow:hidden; }
  .mixbar span { display:block; width:100%; position:relative; }
  /* the value sits inside its band when the band is tall enough to hold it */
  .mixbar span b { position:absolute; inset:0; display:flex; align-items:center;
            justify-content:center; font-size:0.62rem; font-weight:600;
            font-family:Calibri,sans-serif; }
  .donut { display:flex; flex-direction:column; align-items:center;
           font-family:Calibri,sans-serif; }
  .donut span { font-size:0.76rem; color:#1E2F45; margin-top:4px; text-align:center; }
  .kpirow { display:flex; gap:14px; flex-wrap:wrap; margin:4px 0 16px; }
  .kpi { flex:1 1 190px; background:#E3EAF2; border-left:4px solid #2F5D8A;
         border-radius:4px; padding:10px 14px; font-family:Calibri,sans-serif; }
  .kpi span { display:block; font-size:0.76rem; color:#1E2F45; }
  /* the note rides on the title attribute, so it works without any script */
  .kpi i.info { font-style:normal; font-size:0.68rem; font-weight:700; cursor:help;
                margin-left:5px; color:#5A6678; border:1px solid #B8C4D2;
                border-radius:50%; padding:0 4px; }
  .kpi strong { display:block; font-family:Candara,sans-serif; font-size:1.7rem;
                line-height:1.25; color:#2F5D8A; }
  .kpi small { display:block; font-size:0.73rem; color:#5A6678; }
  .kpi small em { font-style:normal; margin-left:7px; font-weight:600; }
  .mixlegend { display:flex; flex-wrap:wrap; gap:0.9rem; align-items:center;
               justify-content:center; font-family:Calibri,sans-serif;
               font-size:0.74rem; color:#1E2F45; margin:6px 0 2px; }
  .mixnote { text-align:center; font-family:Calibri,sans-serif; font-size:0.72rem;
             color:#5A6678; margin:0 0 12px; }
  .mixlegend span { display:inline-flex; align-items:center; gap:5px; }
  /* pale swatches need an outline or they vanish against the page */
  .mixlegend i { width:13px; height:13px; display:inline-block; border-radius:2px;
                 border:1px solid #B8C4D2; }
  .mixlegend b { font-size:0.85rem; line-height:1; }
  .mixbud { position:relative; width:52px; font-family:Calibri,sans-serif; }
  /* `bottom` alone, then nudge down by half the text height to centre it on that point.
     Setting `top` as well would stretch the box and pin the label to the top. */
  .mixbud b { position:absolute; left:0; transform:translateY(50%); white-space:nowrap;
              font-size:0.64rem; font-weight:700; color:#1E2F45; }
  table.dor thead th { background:#2F5D8A !important; color:#FFFFFF !important;
              font-family:Candara,sans-serif; text-align:center !important;
              height:var(--dor-hdr); box-sizing:border-box; vertical-align:middle;
              line-height:1.15; white-space:nowrap; padding:2px 8px;
              border:1px solid #24496d; position:sticky; z-index:3; }
  /* stop below Streamlit's fixed toolbar, not at the very top where it would hide */
  table.dor thead tr:first-child th { top:var(--dor-top, 0px); }
  /* a second header row pins directly beneath the first */
  table.dor thead tr:nth-child(2) th {
      top:calc(var(--dor-top, 0px) + var(--dor-hdr)); z-index:2; }
  table.dor tbody td { text-align:center; padding:4px 8px; border:1px solid #e6ebf2;
              white-space:nowrap; }
  /* long free text has to wrap, or one message pushes the table off the page */
  table.dor.wrap tbody td, table.dor.wrap tbody th { white-space:normal;
              word-break:break-word; text-align:left; }
  table.dor tbody th { text-align:left; padding:4px 10px; border:1px solid #e6ebf2;
              font-weight:normal; white-space:nowrap; }
  /* Last-year comparison columns are shaded so they read apart from this year's
     figures. Declared before the row rules so a highlighted row still wins. */
  table.dor tbody td.shade { background:#F1F3F6; }
  table.dor tbody tr.gtop th, table.dor tbody tr.gtop td {
              border-top:1px solid #1E2F45 !important;
              box-shadow:inset 0 1px 0 0 #1E2F45; }
  /* a cell on both lines needs both, and a frozen cell keeps its own right-hand edge */
  table.dor tbody tr.gtop td.gl { box-shadow:inset 1px 0 0 0 #1E2F45,
              inset 0 1px 0 0 #1E2F45; }
  table.dor tbody tr.gtop th.fz { box-shadow:inset 0 1px 0 0 #1E2F45,
              1px 0 0 #e6ebf2; }
  /* a sub row sits under its parent and should not compete with it */
  table.dor tbody tr.sub th { padding-left:22px; font-size:0.78rem; color:#6B7686; }
  table.dor tbody tr.sub td { font-size:0.78rem; color:#6B7686; }
  /* proportion drawn behind the number, so the column reads as a small chart */
  table.dor td.bar { background-repeat:no-repeat; background-position:left center; }
  table.dor tr.sect th, table.dor tr.sect td { background:#2F5D8A !important;
              color:#FFFFFF !important; font-family:Candara,sans-serif; font-weight:600;
              /* the pale grid line would read as a white outline on the dark row */
              border-color:#2F5D8A !important; }
  /* ...but the Today / MTD / YTD divider must still run through these rows. */
  table.dor tr.sect th.gl, table.dor tr.sect td.gl {
              border-left-color:#1E2F45 !important; }
  table.dor tr.tot th, table.dor tr.tot td { background:#E3EAF2; font-weight:600; }
  /* The four headline rows share the totals colour but carry a brand blue marker. */
  table.dor tr.key th, table.dor tr.key td { background:#E3EAF2; font-weight:700; }
  table.dor tr.key th { border-left:4px solid #2F5D8A; }
  table.dor tbody tr:not(.sect):not(.tot):not(.key):hover td { background:#F3F6FA; }
  .neg { color:#C62828; }
  .pos { color:#2F5D8A; }
  /* Zeros are dimmed rather than hidden: a real 0 still has to be readable. */
  .zero { color:#C6D0DC; }
</style>
"""


# Pinned columns need a left offset each; these widths are what the labels need.
FROZEN_LEFT = ("0", "150px")


def _frozen(level: int, freeze_cols: int) -> str:
    """The class that pins one index column, or nothing when it is not pinned."""
    if level >= freeze_cols or level >= len(FROZEN_LEFT):
        return ""
    return f"fz fz{level}"


def _bar_style(value, peak: float) -> str:
    """A pale block behind the number, as wide as its share of the largest value."""
    if not peak or value is None or pd.isna(value) or value <= 0:
        return ""
    pct = min(100.0, 100.0 * float(value) / float(peak))
    return (f' style="background-image:linear-gradient(to right,#F2E3C6 {pct:.2f}%,'
            f'transparent {pct:.2f}%)"')


def _cell(value, kind: str, variance: bool) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return "&nbsp;"
    if isinstance(value, str):
        return html_escape(value)
    fmt = FORMATS.get(kind, MONEY)
    if value == 0:
        return f'<span class="zero">{fmt.format(value)}</span>'
    if variance:
        return f'<span class="{"pos" if value > 0 else "neg"}">{signed(value, fmt)}</span>'
    return fmt.format(value)


MIX_COLOURS = [("Rooms Occupied", "#2F5D8A"), ("Complimentary", "#E3EAF2"),
               ("House-use", "#E3EAF2"), ("Out of Order (OOO)", "#BFBFBF"),
               ("Vacant", "#F2E3C6")]


def occupancy_bar(shares: Mapping, budget_occupancy=None, height: int = 150) -> str:
    """Stacked room mix with 0% at the bottom and a budget-occupancy arrow beside it.

    Bands are drawn bottom-up so the bar reads like a chart axis: Rooms Occupied grows
    from the floor. Each band carries its own percentage, so there is no separate scale.
    """
    parts = []
    for label, colour in MIX_COLOURS:
        pct = max(0.0, float(shares.get(label, 0) or 0))
        if pct <= 0:
            continue
        # a band under ~9% cannot hold its own number legibly
        text = (f"<b style=\"color:{_band_text(colour)}\">{pct * 100:.0f}%</b>"
                if pct >= 0.09 else "")
        parts.append(f'<span style="height:{pct * 100:.4f}%;background:{colour}" '
                     f'title="{html_escape(label)} {pct:.1%}">{text}</span>')
    # bottom-up: the first band listed should sit at the floor
    parts.reverse()

    bar = f'<div class="mixbar" style="height:{height}px">{"".join(parts)}</div>'

    arrow = ""
    if budget_occupancy is not None and budget_occupancy > 0:
        bottom = min(1.0, float(budget_occupancy)) * 100
        arrow = (f'<div class="mixbud" style="height:{height}px">'
                 f'<b style="bottom:{bottom:.4f}%" '
                 f'title="Budget occupancy {budget_occupancy:.1%}">'
                 f'&#9664;{budget_occupancy:.0%}</b></div>')

    return f'<div class="mixwrap">{bar}{arrow}</div>'


def donut(pct: float, label: str, size: int = 148) -> str:
    """Ring showing progress to budget. Over 100% keeps filling to a full ring."""
    value = max(0.0, min(1.0, float(pct or 0)))
    colour = BRAND_BLUE
    deg = value * 360
    ring = (f'background:conic-gradient({colour} 0deg {deg:.2f}deg,'
            f'#E3EAF2 {deg:.2f}deg 360deg)')
    return (f'<div class="donut">'
            f'<div style="width:{size}px;height:{size}px;border-radius:50%;{ring};'
            f'display:flex;align-items:center;justify-content:center">'
            f'<div style="width:{size - 42}px;height:{size - 42}px;border-radius:50%;'
            f'background:#FFFFFF;display:flex;align-items:center;justify-content:center;'
            f'font-family:Candara,sans-serif;font-size:1.45rem;color:{colour};'
            f'font-weight:600">{pct:.0%}</div></div>'
            f'<span>{html_escape(label)}</span></div>')


BRAND_BLUE = "#2F5D8A"


def kpi_cards(cards: Iterable[Mapping], fmt: str = INT) -> str:
    """Headline figures: a large current value with last year beneath it.

    Each card takes {label, value, sub}. `sub` is last year's figure; the difference is
    shown beside it so the card answers "how does that compare" without a second glance.
    """
    out = []
    for card in cards:
        value, sub = card.get("value"), card.get("sub")
        card_fmt = card.get("fmt") or fmt
        big = "-" if value is None or pd.isna(value) else card_fmt.format(value)
        line = ""
        if sub is not None and not pd.isna(sub):
            diff = (value or 0) - sub
            css = "pos" if diff > 0 else "neg" if diff < 0 else "zero"
            line = (f'<small>LY {card_fmt.format(sub)}'
                    f'<em class="{css}">{signed(diff, card_fmt)}</em></small>')
        note = card.get("note")
        tip = (f'<i class="info" title="{html_escape(str(note))}">i</i>') if note else ""
        out.append(f'<div class="kpi"><span>{html_escape(str(card.get("label", "")))}'
                   f'{tip}</span><strong>{big}</strong>{line}</div>')
    return HTML_CSS + f'<div class="kpirow">{"".join(out)}</div>'


def show_kpis(cards: Iterable[Mapping], fmt: str = INT) -> None:
    st.markdown(kpi_cards(cards, fmt), unsafe_allow_html=True)


def mix_legend(budget_label: str = "Budget occupancy", note: str = "") -> str:
    """Key for the occupancy bar, in the same bottom-to-top order the bands are drawn."""
    items = "".join(
        f'<span><i style="background:{colour}"></i>{html_escape(label)}</span>'
        for label, colour in MIX_COLOURS)
    items += (f'<span><b style="color:#1E2F45">&#9664;</b>'
              f'{html_escape(budget_label)}</span>')
    out = HTML_CSS + f'<div class="mixlegend">{items}</div>'
    if note:
        out += f'<div class="mixnote">{html_escape(note)}</div>'
    return out


def _band_text(colour: str) -> str:
    """Dark bands need light text and vice versa."""
    return "#FFFFFF" if colour.upper() in ("#2F5D8A", "#1E2F45") else "#1E2F45"


SHADE_MARKERS = ("ST-LY", "STLY", "YOY")


def _is_shaded(col) -> bool:
    """Last-year comparison columns, whatever level the label sits on."""
    parts = col if isinstance(col, tuple) else (col,)
    text = " ".join(str(p) for p in parts).upper()
    return any(marker in text for marker in SHADE_MARKERS)


def _is_total(label) -> bool:
    """Row labels that should carry the totals highlight."""
    parts = label if isinstance(label, tuple) else (label,)
    for part in parts:
        text = str(part).strip().upper()
        if text.startswith(("TOTAL", "SUB TOTAL", "GRAND TOTAL")) or text == "NET MOVEMENT":
            return True
    return False


def _runs(values: list) -> list:
    """(start index, length) for each run of equal consecutive values."""
    out = []
    for i, v in enumerate(values):
        if out and values[out[-1][0]] == v and i == out[-1][0] + out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([i, 1])
    return out


def html_table(df: pd.DataFrame, formats: Optional[Mapping] = None, *,
               default: str = "money", variance: Iterable = (),
               section_rows: Iterable = (), total_rows: Optional[Iterable] = None,
               key_rows: Iterable = (), row_formats: Optional[Mapping] = None,
               int_rows: Iterable = (), bars: Optional[Mapping] = None,
               bar_label: str = "Mix", shade_cols: Optional[Iterable] = None,
               border_before: Optional[Iterable] = None, sub_rows: Iterable = (),
               signed_rows: Iterable = (), bar_cols: Iterable = (),
               equal_cols: bool = False, group_lines: bool = False,
               border_rows: Iterable = (), wrap: bool = False,
               freeze_cols: int = 0) -> str:
    """A plain HTML table: centred, full height, no inner scrollbar, rows highlightable.

    `total_rows` defaults to any row whose label starts with Total / Sub Total /
    Grand Total, so every table highlights its totals without being told to.
    """
    sections, keys = set(section_rows), set(key_rows)
    variance = set(variance)
    row_formats = dict(row_formats or {})
    for label in int_rows:
        row_formats.setdefault(label, "int")
    totals = set(total_rows) if total_rows is not None else {
        lb for lb in df.index if _is_total(lb)}
    # a mapping picks the colour per column; a plain list means grey
    if isinstance(shade_cols, Mapping):
        shaded = dict(shade_cols)
    elif shade_cols is not None:
        shaded = {c: "shade" for c in shade_cols}
    else:
        shaded = {c: "shade" for c in df.columns if _is_shaded(c)}
    subs = set(sub_rows)
    signed_only = set(signed_rows)
    opens_group = set(border_rows)
    bar_columns = [c for c in bar_cols if c in df.columns]
    peaks = {c: max((v for v in df[c] if pd.notna(v)), default=0) for c in bar_columns}
    # By position, not by label: a repeated index label makes df.loc return a Series,
    # and a Series cannot be formatted as a cell.
    column_values = [df.iloc[:, i].tolist() for i in range(df.shape[1])]

    cols = list(df.columns)
    multi_index = isinstance(df.index, pd.MultiIndex)
    levels = df.index.nlevels if multi_index else 1

    if isinstance(df.columns, pd.MultiIndex):
        groups = [c[0] for c in cols]
        runs = _runs(groups)
        starts = ({i for i, c in enumerate(cols) if c in set(border_before)}
                  if border_before is not None else {i for i, _ in runs})
        extra = 1 if bars else 0
        pad = "".join(
            f'<th class="{_frozen(i, freeze_cols)}"></th>' for i in range(levels))
        head = "<tr>" + pad + "".join(
            f'<th class="grp gl" colspan="{size + extra}">'
            f'{html_escape(str(_col_label(groups[i])))}</th>' for i, size in runs) + "</tr>"
        second = []
        for i, c in enumerate(cols):
            second.append(f'<th class="{"gl" if i in starts else ""}">'
                          f'{html_escape(str(_col_label(c[1])))}</th>')
            if bars and (i + 1 == len(cols) or groups[i + 1] != groups[i]):
                second.append(f"<th>{html_escape(bar_label)}</th>")
        head += "<tr>" + pad + "".join(second) + "</tr>"
    else:
        groups = []
        starts = ({i for i, c in enumerate(cols) if c in set(border_before)}
                  if border_before is not None else set())
        head = "<tr>" + "".join(
            f'<th class="{_frozen(i, freeze_cols)}"></th>' for i in range(levels)) + "".join(
            f'<th class="{"gl" if i in starts else ""}">'
            f"{html_escape(str(_col_label(c)))}</th>" for i, c in enumerate(cols)) + "</tr>"

    # a first-level label spanning several rows is written once
    spans = {}
    if multi_index and levels > 1:
        firsts = [lb[0] for lb in df.index]
        for start, size in _runs(firsts):
            spans[start] = size

    body = []
    for pos, label in enumerate(df.index):
        css = "sect" if label in sections else "key" if label in keys else               "tot" if label in totals else ""
        if label in subs:
            css = (css + " sub").strip()
        if (group_lines and pos in spans) or label in opens_group:
            css = (css + " gtop").strip()
        heads = []
        if multi_index and levels > 1:
            if pos in spans:
                heads.append(f'<th rowspan="{spans[pos]}" '
                             f'class="{_frozen(0, freeze_cols)}">'
                             f'{html_escape(str(_row_label(label[0])))}</th>')
            heads.append(f'<th class="{_frozen(1, freeze_cols)}">'
                         f'{html_escape(" / ".join(str(_row_label(x)) for x in label[1:]))}'
                         f'</th>')
        else:
            heads.append(f'<th class="{_frozen(0, freeze_cols)}">'
                         f'{html_escape(str(_row_label(label)))}</th>')

        cells = []
        for i, col in enumerate(cols):
            kind = row_formats.get(label) or (formats or {}).get(col, default)
            classes = ("gl " if i in starts else "") + shaded.get(col, "")
            value = column_values[i][pos]
            style = ""
            if col in peaks:
                classes = (classes + " bar").strip()
                style = _bar_style(value, peaks[col])
            signed = col in variance or label in signed_only
            cells.append(f'<td class="{classes.strip()}"{style}>'
                         f'{_cell(value, kind, signed)}</td>')
            if bars and groups and (i + 1 == len(cols) or groups[i + 1] != groups[i]):
                if pos == 0:
                    cells.append(f'<td class="mix" rowspan="{len(df.index)}">'
                                 f'{bars.get(groups[i], "")}</td>')
        body.append(f'<tr class="{css}">' + "".join(heads) + "".join(cells) + "</tr>")

    group = ""
    if equal_cols:
        share = f"calc(99% / {len(cols)})"
        group = ("<colgroup>" + '<col style="width:1%">' * levels
                 + f'<col style="width:{share}">' * len(cols) + "</colgroup>")

    css_class = "dor wrap" if wrap else "dor"
    wrapper = "dor-wrap slide" if freeze_cols else "dor-wrap"
    return (HTML_CSS + f'<div class="{wrapper}"><table class="{css_class}">'
            + group + '<thead>' + head
            + "</thead><tbody>" + "".join(body) + "</tbody></table></div>")


def _collapse_span(labels: list) -> list:
    """Repeated group labels render once; the rest blank."""
    out, prev = [], object()
    for x in labels:
        out.append("" if x == prev else x)
        prev = x
    return out


def show_html(df: pd.DataFrame, **kwargs) -> None:
    if df is None or df.empty:
        st.info("There is no data for the selection you have made.")
        return
    st.markdown(html_table(df, **kwargs), unsafe_allow_html=True)
