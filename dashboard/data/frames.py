"""Shape raw CSV reads into the frames the tabs expect.

Service charge is applied here, once, so no tab can forget it: revenue_net carries
SVCforRev and monthly_budget_accom carries SVCforBG.
"""

import pandas as pd

AF_COLUMNS = ["as_of", "stay_date", "ms_dor", "rate_plan", "room_sold", "revenue_net"]
AVAIL_COUNTS = ["room_sold", "comp", "house_use", "dfs", "roos", "total_stock", "sleepers"]


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO first (how to_csv writes them), day-first second (how the schema doc shows them)."""
    if s.dtype.kind == "M":
        return s
    if len(s) == 0:
        return pd.to_datetime(s, errors="coerce")
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if iso.notna().any():
        return iso
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0)


def _for_site(df: pd.DataFrame, site_id: str) -> pd.DataFrame:
    if df is None or df.empty or "site_id" not in df:
        return df if df is not None else pd.DataFrame()
    return df[df["site_id"] == site_id]


def _segment_map(market_segment: pd.DataFrame, site_id: str) -> dict:
    if market_segment is None or market_segment.empty:
        return {}
    part = market_segment[market_segment["site_id"] == site_id]
    return {str(r["code"]): str(r["ms_dor"]) for _, r in part.iterrows()
            if not pd.isna(r["ms_dor"]) and str(r["ms_dor"]).strip()}


def prepare_actual_forecast(raw: pd.DataFrame, market_segment: pd.DataFrame,
                            site_id: str, svc_for_rev: float = 1.0) -> pd.DataFrame:
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return pd.DataFrame(columns=AF_COLUMNS)

    out = part.copy()
    out["as_of"] = parse_dates(out["as_of"])
    out["stay_date"] = parse_dates(out["stay_date"])
    mapping = _segment_map(market_segment, site_id)
    codes = out["market_segment"].astype(str)
    out["ms_dor"] = codes.map(mapping).fillna(codes)
    out["rate_plan"] = out["rate_plan"].astype(str)
    out["room_sold"] = _numeric(out["room_sold"])
    out["revenue_net"] = _numeric(out["revenue_net"]) * svc_for_rev
    return out[AF_COLUMNS].sort_values(["as_of", "stay_date"]).reset_index(drop=True)


def unmapped_market_segments(raw: pd.DataFrame, market_segment: pd.DataFrame,
                             site_id: str) -> list[str]:
    """Codes present in the data with no ms_dor mapping - surfaced in the UI, not swallowed."""
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return []
    mapping = _segment_map(market_segment, site_id)
    codes = part["market_segment"].astype(str).unique()
    return sorted(c for c in codes if c not in mapping)


def prepare_availability(raw: pd.DataFrame, site_id: str) -> pd.DataFrame:
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return pd.DataFrame(columns=["stay_date"] + AVAIL_COUNTS)

    out = part.copy()
    out["stay_date"] = parse_dates(out["stay_date"])
    for col in AVAIL_COUNTS:
        out[col] = _numeric(out[col]) if col in out else 0
    return out[["stay_date"] + AVAIL_COUNTS].sort_values("stay_date").reset_index(drop=True)


def prepare_monthly_budget(raw: pd.DataFrame, site_id: str, svc_for_bg: float = 1.0) -> pd.DataFrame:
    # eod_segment is joined against other files; a trailing space there
    # silently drops the row.
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return pd.DataFrame(columns=["month", "eod_segment", "monthly_budget_accom",
                                     "monthly_budget_rns", "monthly_budget"])

    out = part.copy()
    out["month"] = parse_dates(out["month"]).dt.to_period("M").dt.to_timestamp()
    out["eod_segment"] = out["eod_segment"].astype(str).str.strip()
    out["monthly_budget_accom"] = _numeric(out["monthly_budget_accom"]) * svc_for_bg
    out["monthly_budget_rns"] = _numeric(out["monthly_budget_rns"])
    out["monthly_budget"] = _numeric(out["monthly_budget"])
    keep = ["month", "eod_segment", "monthly_budget_accom", "monthly_budget_rns", "monthly_budget"]
    if "description" in out:
        keep.append("description")
    if "sheet" in out:
        keep.append("sheet")
    return out[keep].reset_index(drop=True)


def prepare_daily_budget(raw: pd.DataFrame, site_id: str, svc_for_bg: float = 1.0) -> pd.DataFrame:
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return pd.DataFrame(columns=["stay_date", "eod_segment", "daily_budget_accom",
                                     "daily_budget_rns", "daily_budget"])

    out = part.copy()
    out["stay_date"] = parse_dates(out["stay_date"])
    out["eod_segment"] = out["eod_segment"].astype(str).str.strip()
    out["daily_budget_accom"] = _numeric(out["daily_budget_accom"]) * svc_for_bg
    out["daily_budget_rns"] = _numeric(out["daily_budget_rns"])
    out["daily_budget"] = _numeric(out["daily_budget"])
    cols = ["stay_date", "eod_segment", "daily_budget_accom", "daily_budget_rns", "daily_budget"]
    return out[cols].reset_index(drop=True)


def prepare_eod(raw: pd.DataFrame, eod_segment: pd.DataFrame, site_id: str) -> pd.DataFrame:
    """eod joined to its segment config; `segment` is the DOR line label."""
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return pd.DataFrame(columns=["stay_date", "code", "major_segment", "segment",
                                     "net", "tax", "gross"])

    out = part.copy()
    out["stay_date"] = parse_dates(out["stay_date"])
    out["code"] = out["code"].astype(str).str.strip()
    for col in ("net", "tax", "gross"):
        out[col] = _numeric(out[col]) if col in out else 0

    seg = pd.DataFrame(columns=["code", "major_segment", "segment"])
    if eod_segment is not None and not eod_segment.empty:
        s = eod_segment[eod_segment["site_id"] == site_id]
        seg = s[["code", "major_segment", "segment"]].copy()
        seg["code"] = seg["code"].astype(str).str.strip()
        # The config carries stray spaces (e.g. "Miscellaneous Others "), which would
        # otherwise silently fail to match a DOR row.
        for col in ("major_segment", "segment"):
            seg[col] = seg[col].astype(str).str.strip().replace({"": None, "nan": None})
    out = out.merge(seg, on="code", how="left")
    return out[["stay_date", "code", "major_segment", "segment", "net", "tax", "gross"]]


def unmapped_eod_codes(raw: pd.DataFrame, eod_segment: pd.DataFrame, site_id: str) -> list[str]:
    part = _for_site(raw, site_id)
    if part is None or part.empty:
        return []
    known = set()
    if eod_segment is not None and not eod_segment.empty:
        known = set(eod_segment[eod_segment["site_id"] == site_id]["code"].astype(str))
    return sorted(set(part["code"].astype(str)) - known)


def apply_svc(df: pd.DataFrame, factor: float, column: str = "revenue_net") -> pd.DataFrame:
    """Scale a money column by a service-charge multiplier. A factor of 1 copies nothing."""
    if df is None or df.empty or factor == 1.0:
        return df
    out = df.copy()
    out[column] = out[column] * factor
    return out
