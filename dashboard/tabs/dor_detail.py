"""DOR Detail tab: the full Today / MTD / YTD operating report, plus its summary roll-up.

Layout follows the review notes: room statistics and ARR sit in the summary, the detail
carries the revenue hierarchy only, no percentage columns, missing budgets read 0 so a
variance always computes, and the tables render full height rather than scrolling.
"""

from datetime import date

import pandas as pd
import streamlit as st

from dashboard.core import dor
from dashboard.data import inputs, loader
from dashboard.ui import tables

TAB = "dor_detail"
SECTION_DEPOSIT = "advance_deposit"

STAT_ROWS = ["Rooms Occupied", "Complimentary", "Vacant", "House-use", "Room Available",
             "Out of Order (OOO)", "Total rooms", "No. Guests In-House"]
ARR_ROWS = ["ARR W/O Service Charge", "ARR With Service Charge"]
COUNT_ROWS = set(STAT_ROWS) | {"No. of Day Use Room"}

# Highlighted in the summary.
SUMMARY_KEY_ROWS = ["Total Room Revenue", "Total F&B Revenue", "Sub Total Revenue",
                    "Grand Total Revenue"]

MEASURES = ["Actual", "Budget", "Variance"]


def _drop_percent(df: pd.DataFrame) -> pd.DataFrame:
    """No percentage columns on the money tables."""
    return df[[c for c in df.columns if c[1] in MEASURES]]


def _variance_cols() -> list:
    return [(p, "Variance") for p in dor.PERIODS]


MIX_ROWS = ["Rooms Occupied", "Complimentary", "House-use", "Out of Order (OOO)", "Vacant"]


def _stats_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Room statistics, without the percentage columns - the mix bar shows that."""
    return grid.loc[[r for r in STAT_ROWS if r in grid.index], _drop_percent(grid).columns]


ROW_PX = 27   # one stat row: 17px line + 4px padding top and bottom + border


def _mix_bars(grid: pd.DataFrame, rows: int = len(STAT_ROWS)) -> dict:
    """One stacked bar per period, tall enough to span Rooms Occupied to Guests In-House."""
    height = max(120, rows * ROW_PX)
    bars = {}
    for period in dor.PERIODS:
        # The bands are a mix of the rooms that could be sold, so they are divided by
        # their own sum - Room Available in real data - not by Total rooms.
        total = sum(grid.loc[r, (period, "Actual")] or 0
                    for r in MIX_ROWS if r in grid.index)
        if not total:
            bars[period] = ""
            continue
        shares = {r: (grid.loc[r, (period, "Actual")] or 0) / total
                  for r in MIX_ROWS if r in grid.index}
        budget_rooms = grid.loc["Rooms Occupied", (period, "Budget")]
        budget_total = sum(grid.loc[r, (period, "Budget")] or 0
                           for r in MIX_ROWS if r in grid.index)
        budget_occ = (budget_rooms / budget_total) if budget_total else None
        bars[period] = tables.occupancy_bar(shares, budget_occ, height=height)
    return bars


def _detail_table(grid: pd.DataFrame) -> pd.DataFrame:
    """The revenue hierarchy: statistics and ARR live in the summary instead."""
    drop = set(STAT_ROWS) | set(ARR_ROWS) | {"ARR Gross (With SVC & Tax)",
                                             "ARR With Day Use", "Avg. Day Use Rate",
                                             "Room Statistics"}
    keep = [r for r in grid.index if r not in drop]
    return _drop_percent(grid.loc[keep])


def drop_tax_rows(frame: pd.DataFrame, show_vat: bool) -> pd.DataFrame:
    """With VAT switched off the tax lines are not zero, they are not applicable."""
    if show_vat:
        return frame
    return frame.loc[[r for r in frame.index if r not in dor.TAX_ROWS]]


def deposit_saved(store: pd.DataFrame, as_of: date):
    """When the advance deposit figures were last written."""
    if store is None or store.empty:
        return None
    rows = store[(store["as_of"].astype(str) == str(as_of)) & (store["tab"] == TAB)
                 & (store["section"] == SECTION_DEPOSIT)]
    stamps = pd.to_datetime(rows["updated_at"], errors="coerce", utc=True).dropna()
    return stamps.max().to_pydatetime() if not stamps.empty else None


def _total_rows(index) -> list:
    return [r for r in index if str(r).startswith("Total") or str(r).startswith("Sub Total")
            or str(r).startswith("Grand Total") or str(r) == "Net Movement"]


def _deposit_values(store: pd.DataFrame, as_of: date) -> dict:
    return {p: inputs.get_float(store, as_of, TAB, SECTION_DEPOSIT, p, default=0.0)
            for p in dor.PERIODS}


def _deposit_editor(store: pd.DataFrame, site_id: str, as_of: date, current: dict) -> None:
    """Sits at the bottom of the page; the figure it feeds is shown in the detail above."""
    with st.expander("Changes in Advance Deposit (manual entry)", expanded=False):
        st.caption("The property management system does not supply this line, so it "
                   "is entered by hand. Figures are saved for each hotel and each "
                   "date, and they feed into Changes in Guest Ledger above.")
        cols = st.columns(4)
        entered = {}
        for col, period in zip(cols, dor.PERIODS):
            entered[period] = col.number_input(
                period, value=float(current[period]), step=100.0, format="%.2f",
                key=f"dor_deposit_{period}")
        if cols[3].button("Save", key="dor_deposit_save", width="stretch"):
            updated = store
            for period, value in entered.items():
                updated = inputs.upsert(updated, as_of, TAB, SECTION_DEPOSIT, period, value)
            with st.spinner("Saving..."):
                error = loader.save_inputs(site_id, updated)
            if error:
                st.error(f"Could not save: {error}")
            else:
                # Rerun so the figure the detail table shows is the one just written.
                st.session_state["dor_deposit_saved"] = True
                st.rerun()
        when = deposit_saved(store, as_of)
        st.caption(f"Last saved {when:%d %b %Y %H:%M} UTC" if when else "Not saved yet")
        if st.session_state.pop("dor_deposit_saved", False):
            st.success("Saved.")


def render(bundle, sel) -> None:
    tables.section(
        f"Daily Operations Report — {sel.as_of:%d %B %Y}",
        ("Actual, Budget and Variance figures for today, for the month to date and "
         "for the financial year to date.",),
    )

    if bundle.eod is None or bundle.eod.empty:
        st.info("There is no end-of-day data for this hotel.")
        return

    tables.warn_unmapped("EOD codes", bundle.unmapped_eod_codes)

    store = loader.load_inputs(bundle.site_id)
    deposits = _deposit_values(store, sel.as_of)

    grid = dor.build(bundle.eod, bundle.availability, bundle.monthly_budget,
                     sel.as_of, bundle.fy_start_month, bundle.cfg,
                     advance_deposit=deposits, missing_budget_as_zero=True)

    stray = dor.unaccounted(bundle.eod, sel.as_of, bundle.fy_start_month)
    if stray:
        total = sum(abs(s["net"]) for s in stray)
        with st.expander(f"{len(stray)} end-of-day segment(s) holding {total:,.2f} net "
                         f"do not appear on any line of this report", expanded=False):
            st.caption("These amounts are posted to segments for which the report has "
                       "no matching line, so they are not counted in the totals. To "
                       "correct this, either add a line to the report or reassign the "
                       "segment code.")
            st.dataframe(pd.DataFrame(stray), width="stretch")

    # ---- Summary: room statistics, ARR, then the department roll-up ----
    st.markdown("##### DOR Summary")

    stats = _stats_table(grid)
    stat_formats = {c: "int" for c in stats.columns}
    tables.show_html(stats, formats=stat_formats, variance=_variance_cols(),
                     total_rows=["Total rooms"], bars=_mix_bars(grid))
    st.markdown(tables.mix_legend(note="Hover a band for its exact share."),
                unsafe_allow_html=True)

    arr = _drop_percent(grid.loc[[r for r in ARR_ROWS if r in grid.index]])
    tables.show_html(arr, default="money", variance=_variance_cols())

    summary = drop_tax_rows(_drop_percent(dor.build_summary(grid)),
                            bundle.cfg.show_vat)
    # total_rows=[] switches off the automatic "starts with Total" highlight, so only
    # the four headline rows stand out. The detail table below keeps its own.
    tables.show_html(summary, default="money", variance=_variance_cols(),
                     key_rows=SUMMARY_KEY_ROWS, total_rows=[])

    # ---- Detail: the revenue hierarchy ----
    st.markdown("##### Detail")
    detail = drop_tax_rows(_detail_table(grid), bundle.cfg.show_vat)
    sections = [s for s in grid.attrs.get("sections", []) if s in detail.index]
    counts = [r for r in COUNT_ROWS if r in detail.index]
    tables.show_html(
        detail, default="money", variance=_variance_cols(),
        section_rows=sections, total_rows=_total_rows(detail.index),
        row_formats={r: "int" for r in counts},
    )

    # ---- Manual entry, last on the page ----
    st.divider()
    _deposit_editor(store, bundle.site_id, sel.as_of, deposits)
