"""Builds dashboard/core/templates/gm_email_template.xlsx, the GM Email download's layout.
Run: python scripts/build_gm_template.py. The cell positions match dashboard/core/gm_excel.py."""

from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.workbook.defined_name import DefinedName

OUT = Path(__file__).resolve().parents[1] / "dashboard" / "core" / "templates" / "gm_email_template.xlsx"

NAVY = "1E2F45"
BLUE = "2F5D8A"
INPUT = PatternFill("solid", fgColor="DCE9F7")
HEAD = PatternFill("solid", fgColor=BLUE)
THIN = Side(style="thin", color="B8C4D2")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def heading(ws, ref, text):
    ws[ref] = text
    ws[ref].font = Font(bold=True, size=13, color=NAVY)


def header_row(ws, row, labels, first="B"):
    start = ord(first)
    for i, label in enumerate(labels):
        cell = ws[f"{chr(start + i)}{row}"]
        cell.value = label
        cell.fill = HEAD
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BOX


def box(ws, rows, cols):
    for r in rows:
        for c in cols:
            ws[f"{c}{r}"].border = BOX


def commentary(ws, row):
    ws[f"B{row}"] = "Commentary:"
    ws[f"B{row}"].font = Font(italic=True, color=BLUE)


def build() -> None:
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "GMEmail"
    book.create_sheet("GMWeekly")
    book.create_sheet("Pickup")
    # Both are master-workbook leftovers that gm_excel strips; kept so the strip is exercised.
    book.code_name = "ThisWorkbook"
    ws.sheet_properties.codeName = "Sheet1"
    book.defined_names["ReportDate"] = DefinedName("ReportDate", attr_text="Pickup!$E$3")

    ws.column_dimensions["A"].width = 3
    ws.column_dimensions["B"].width = 30
    for col in "CDEFGHIJK":
        ws.column_dimensions[col].width = 18

    ws["B1"] = "*Edit the shaded cells only, so the report numbers stay intact.*"
    ws["B2"] = "*Forecasts are typed on the Forecaster and GMWeekly tabs.*"
    ws["B4"] = '="GM\'s Weekly Report for Week Ending "&TEXT(Pickup!E3,"d mmmm yyyy")'
    ws["B4"].font = Font(bold=True, size=16, color=NAVY)

    heading(ws, "B6", "1. Top Line Overview")
    header_row(ws, 8, ["-", "MTD", "OTB", "Total", "Budget", "Variance"])
    for row, label, src in ((9, "RMs Revenue", 7), (10, "RMs Sold", 8), (11, "ARR", 9)):
        ws[f"B{row}"] = label
        for col, ref in zip("CDEFG", "EFGHI"):
            ws[f"{col}{row}"] = f"=GMWeekly!{ref}{src}"
    header_row(ws, 12, ["-", "MTD", "OTB", "Total", "Budget", "Variance"])
    for row, label, src in ((13, "F&B Revenue", 14), (14, "MOD Revenue", 20)):
        ws[f"B{row}"] = label
        ws[f"C{row}"] = f"=GMWeekly!E{src}"
        ws[f"D{row}"].fill = INPUT
        ws[f"E{row}"] = f"=SUM(C{row}:D{row})"
        ws[f"F{row}"] = f"=GMWeekly!H{src}"
        ws[f"G{row}"] = f"=IFERROR(E{row}-F{row},0)"
    ws["B15"] = "Total Revenues"
    for col in "CDEF":
        ws[f"{col}15"] = f"=SUM({col}9,{col}13,{col}14)"
    ws["G15"] = "=IFERROR(E15-F15,0)"
    ws["B15"].font = Font(bold=True)
    box(ws, range(9, 16), "BCDEFG")
    commentary(ws, 17)

    heading(ws, "B22", "2. Month-End Forecasts")
    header_row(ws, 24, ["Department", "Forecast", "Budget", "Variance"])
    for row, label in ((25, "Rooms"), (26, "F&B"), (27, "MOD"), (28, "SPA")):
        ws[f"B{row}"] = label
        ws[f"C{row}"] = f"=GMWeekly!P{row + 3}"
        ws[f"D{row}"] = f"=GMWeekly!Q{row + 3}"
        ws[f"E{row}"] = f"=C{row}-D{row}"
    ws["B29"] = "Total"
    for col in "CDE":
        ws[f"{col}29"] = f"=SUM({col}25:{col}28)"
    box(ws, range(25, 30), "BCDE")
    commentary(ws, 31)

    heading(ws, "B36", "3. This Week's Performance")
    header_row(ws, 38, ["Date", "Occupancy (%)", "ARR"])
    for i, col in enumerate("DFHJLNP"):
        ws[f"B{39 + i}"] = f"=GMWeekly!${col}$84"
        ws[f"C{39 + i}"] = f"=GMWeekly!{col}97"
        ws[f"D{39 + i}"] = f"=GMWeekly!{chr(ord(col) + 1)}97"
    ws["B46"] = "Week Average"
    ws["C46"], ws["D46"] = "=GMWeekly!R97", "=GMWeekly!S97"
    box(ws, range(39, 47), "BCD")
    commentary(ws, 48)

    heading(ws, "B53", "4. Pickup & Cancellations")
    header_row(ws, 55, ["-", "Rooms Revenue", "Rooms Sold"])
    labels = ["This Week Pickup", "This Week CXLs", "Net Pickup", "MTD Pickup", "MTD CXLs",
              "MTD Net Pickup", "MTD CXL (%)"]
    for i, label in enumerate(labels):
        ws[f"B{56 + i}"] = label
        ws[f"C{56 + i}"] = f"=GMWeekly!D{114 + i}"
        ws[f"D{56 + i}"] = f"=GMWeekly!E{114 + i}"
    box(ws, range(56, 63), "BCD")
    commentary(ws, 64)

    for start, title, first in ((69, "5. Minibar Sales", "Minibar / location"),
                                (78, "6. Retail Outlet Sales", "Outlet / shop")):
        heading(ws, f"B{start}", title)
        header_row(ws, start + 2, [first, "Net sales this week", "Comments / actions",
                                   "Net sales last week", "Variance", "Variance %"])
        rows = range(start + 3, start + 7)
        for r in rows:
            ws[f"F{r}"] = f'=IF(AND(C{r}="",E{r}=""),"",C{r}-E{r})'
            ws[f"G{r}"] = f'=IF(OR(E{r}="",E{r}=0),"",(C{r}-E{r})/E{r})'
        total = start + 7
        ws[f"B{total}"] = "Total"
        for col in "CEF":
            ws[f"{col}{total}"] = f"=SUM({col}{rows.start}:{col}{rows.stop - 1})"
        box(ws, range(rows.start, total + 1), "BCDEFG")

    heading(ws, "B87", "7. Chargebacks and Refunds")
    header_row(ws, 89, ["Date\n(dd/mm/yyyy)", "Booking ref", "Reason", "Type", "Amount",
                        "Status", "Action taken / next step"])
    ws["B98"], ws["F98"] = "Total", "=SUM(F90:F97)"
    box(ws, range(90, 99), "BCDEFGH")

    heading(ws, "B100", "8. Out of Order Rooms")
    header_row(ws, 102, ["Room no.", "Date out of order\n(dd/mm/yyyy)", "Description of issue",
                         "Work required", "Contractor / who", "Estimated cost", "Status",
                         "Expected back online\n(dd/mm/yyyy)", "Days out"])
    for r in range(103, 109):
        ws[f"J{r}"] = f'=IF(C{r}="","",I{r}-C{r})'
    box(ws, range(103, 109), "BCDEFGHIJ")

    heading(ws, "B110", "9. Outstanding 30+ Days - NRAs and Aged Debtors")
    header_row(ws, 112, ["Account / company", "Type", "Invoice ref", "Invoice date",
                         "Amount outstanding", "Reason outstanding", "Action being taken",
                         "Next action date\n(dd/mm/yyyy)", "Days", "Ageing"])
    for r in range(113, 123):
        ws[f"J{r}"] = f'=IF(E{r}="","",Pickup!$E$3-E{r})'
        ws[f"K{r}"] = (f'=IF(J{r}="","",IF(J{r}>90,"90+ days",IF(J{r}>60,"61-90 days",'
                       f'IF(J{r}>30,"31-60 days","Under 30 days"))))')
    ws["B123"], ws["F123"] = "Total", "=SUM(F113:F122)"
    box(ws, range(113, 124), "BCDEFGHIJK")

    heading(ws, "B125", "10. Other Issues & AOB")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    book.save(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    build()
