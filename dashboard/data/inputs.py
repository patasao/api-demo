"""User-entered forecasts, in one shared CSV with a site_id column, keyed by
(site_id, as_of, tab, section, key). A tab sees one hotel's rows, without site_id."""

from datetime import date, datetime, timezone
from io import BytesIO
from typing import Optional

import pandas as pd

COLUMNS = ["as_of", "tab", "section", "key", "value", "updated_at"]
KEY = ["as_of", "tab", "section", "key"]
SITE = "site_id"
ALL_COLUMNS = [SITE, *COLUMNS]

DIR = "demo_data/dashboard_input"
ALL_FILE = "all_inputs.csv"
LEGACY_SUFFIX = "_inputs.csv"


def file_name(site_id: str) -> str:
    """The old one-file-per-hotel name, read until the shared file exists."""
    return f"{site_id}{LEGACY_SUFFIX}"


def legacy_site(name: str) -> Optional[str]:
    """The hotel an old per-hotel file belongs to, or None for any other file."""
    if name == ALL_FILE or not name.endswith(LEGACY_SUFFIX):
        return None
    return name[: -len(LEGACY_SUFFIX)] or None


def normalise_all(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in ALL_COLUMNS})
    out = df.copy()
    for c in ALL_COLUMNS:
        out[c] = out[c].fillna("").astype(str) if c in out else ""
    return out[ALL_COLUMNS].reset_index(drop=True)


def site_rows(all_df: pd.DataFrame, site_id: str) -> pd.DataFrame:
    """One hotel's rows, shaped the way the tabs read them."""
    out = normalise_all(all_df)
    return normalise(out[out[SITE] == str(site_id)].drop(columns=SITE))


def merge_site(all_df: pd.DataFrame, site_id: str, entered: pd.DataFrame) -> pd.DataFrame:
    """Apply one hotel's rows to the shared file; other hotels' rows are never touched.
    Per key the later updated_at wins, and a tie keeps the row that was saved first."""
    current = normalise_all(all_df)
    new = normalise(entered).assign(**{SITE: str(site_id)})[ALL_COLUMNS]
    both = pd.concat([current, new], ignore_index=True)
    stamp = pd.to_datetime(both["updated_at"], errors="coerce", utc=True)
    both["_t"] = stamp.fillna(pd.Timestamp.min.tz_localize("UTC"))
    both["_new"] = [0] * len(current) + [1] * len(new)
    # Oldest first, and on a tie the saved row last, so keep='last' picks the winner
    order = both.sort_values(["_t", "_new"], ascending=[True, False], kind="stable")
    winners = order.drop_duplicates([SITE, *KEY], keep="last").index
    return both.loc[sorted(winners), ALL_COLUMNS].reset_index(drop=True)


def all_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return normalise_all(df).to_csv(index=False).encode("utf-8")


def all_from_csv_bytes(data: Optional[bytes]) -> pd.DataFrame:
    if not data:
        return normalise_all(None)
    try:
        return normalise_all(pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False))
    except Exception:
        # Raised, not emptied: writing an empty read back would wipe every hotel's figures
        raise ValueError(f"{ALL_FILE} could not be read as a CSV file. Nothing has "
                         "been saved.")


def normalise(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})
    out = df.copy()
    for c in COLUMNS:
        if c not in out:
            out[c] = ""
    for c in COLUMNS:
        out[c] = out[c].fillna("").astype(str)
    return out[COLUMNS]


def _as_of_str(as_of) -> str:
    if isinstance(as_of, (datetime, pd.Timestamp)):
        return as_of.date().isoformat()
    if isinstance(as_of, date):
        return as_of.isoformat()
    return str(as_of)


def upsert(df: pd.DataFrame, as_of, tab: str, section: str, key: str, value,
           now: Optional[datetime] = None) -> pd.DataFrame:
    """Replace the row for this key if present, else append it."""
    out = normalise(df)
    # UTC, with the offset written out: the app runs on a cloud server whose
    # clock is not the reader's, so a bare local time cannot be read back.
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    row = {
        "as_of": _as_of_str(as_of), "tab": str(tab), "section": str(section),
        "key": str(key), "value": "" if value is None else str(value), "updated_at": stamp,
    }
    mask = (
        (out["as_of"] == row["as_of"]) & (out["tab"] == row["tab"])
        & (out["section"] == row["section"]) & (out["key"] == row["key"])
    )
    if mask.any():
        for c, v in row.items():
            out.loc[mask, c] = v
        return out
    return pd.concat([out, pd.DataFrame([row])], ignore_index=True)


def get(df: pd.DataFrame, as_of, tab: str, section: str, key: str, default="") -> str:
    out = normalise(df)
    if out.empty:
        return default
    mask = (
        (out["as_of"] == _as_of_str(as_of)) & (out["tab"] == str(tab))
        & (out["section"] == str(section)) & (out["key"] == str(key))
    )
    hit = out[mask]
    return hit["value"].iloc[0] if not hit.empty else default


def get_float(df: pd.DataFrame, as_of, tab: str, section: str, key: str,
              default: float = 0.0) -> float:
    raw = get(df, as_of, tab, section, key, default=None)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(str(raw).replace(",", ""))
    except ValueError:
        return default


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return normalise(df).to_csv(index=False).encode("utf-8")


def from_csv_bytes(data: bytes) -> pd.DataFrame:
    if not data:
        return normalise(None)
    try:
        return normalise(pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False))
    except Exception:
        # A corrupt or non-CSV blob must not take the dashboard down.
        return normalise(None)
