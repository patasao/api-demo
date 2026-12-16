"""Who signed in and when, so an account nobody asked you to remove can still be found.

One shared file beside ETL_status.csv, one row per person. The access CSV is only ever
read, so a sign-in can never damage the file that grants access. Pure rules here; the
file reads and writes live in data/loader.py.
"""

from datetime import datetime, timezone
from typing import Optional, Sequence

import pandas as pd

from dashboard.core import access

COLUMNS = ["email", "first_seen", "last_seen", "sign_ins", "status", "hotels"]
REVIEW_COLUMNS = ["Email", "Hotels", "Role", "Last sign-in", "Days since", "Sign-ins", "Status"]

FILE_NAME = "web_app_sign_in.csv"
ALLOWED, BLOCKED = "allowed", "blocked"
ALL_HOTELS = "All"
DORMANT_DAYS = 90

NEVER = "Never"
NEVER_SIGNED_IN = "Never signed in"
DORMANT = "Dormant"
ACTIVE = "Active"
NO_ACCESS = "No access"


def now_utc() -> datetime:
    """Everyone's stamp is UTC, so a London and a Bangkok sign-in sort correctly."""
    return datetime.now(timezone.utc)


def blank() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def normalise(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The exact columns as strings, whatever the file happens to carry."""
    if df is None or len(df) == 0:
        return blank()
    by_name = {str(c).strip().casefold(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for name in COLUMNS:
        source = by_name.get(name)
        out[name] = "" if source is None else df[source]
    out["email"] = out["email"].map(access.normalise_email)
    for name in COLUMNS[1:]:
        out[name] = out[name].map(lambda v: "" if v is None or pd.isna(v) else str(v).strip())
    return out.reset_index(drop=True)


def _count(value) -> int:
    try:
        return max(0, int(str(value).strip()))
    except (TypeError, ValueError):
        return 0


def merge(existing: Optional[pd.DataFrame], email, *, allowed: bool, hotels,
          when: Optional[datetime] = None) -> Optional[pd.DataFrame]:
    """The whole log with this person's row folded in, or None when there is nothing to
    write. Everyone else's rows are carried through untouched."""
    who = access.normalise_email(email)
    if not who:
        return None
    stamp = (when or now_utc()).isoformat(timespec="seconds")
    table = normalise(existing)
    mine = table[table["email"] == who]
    others = table[table["email"] != who]

    # Two sessions writing at once can leave a duplicate; fold any it finds into one.
    seen = sum(_count(v) for v in mine["sign_ins"]) + 1
    first = min((v for v in mine["first_seen"] if v), default=stamp)
    row = pd.DataFrame([{
        "email": who,
        "first_seen": first,
        "last_seen": stamp,
        "sign_ins": str(seen),
        "status": ALLOWED if allowed else BLOCKED,
        "hotels": str(hotels),
    }], columns=COLUMNS)
    return pd.concat([others, row], ignore_index=True)[COLUMNS]


def days_since(value, *, now: Optional[datetime] = None) -> Optional[int]:
    """Whole days since a stored stamp, or None when it is missing or unreadable."""
    if value is None or str(value).strip() == "":
        return None
    moment = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(moment):
        return None
    reference = pd.Timestamp(now or now_utc())
    if reference.tzinfo is None:
        reference = reference.tz_localize("UTC")
    return max(0, int((reference - moment).days))


def _status(has_access: bool, gap: Optional[int]) -> str:
    if not has_access:
        return NO_ACCESS
    if gap is None:
        return NEVER_SIGNED_IN
    return DORMANT if gap >= DORMANT_DAYS else ACTIVE


def review(log: Optional[pd.DataFrame], access_table: Optional[pd.DataFrame],
           known_sites: Sequence[str], *, now: Optional[datetime] = None) -> pd.DataFrame:
    """One row per person: everyone on the access list, plus anyone who has tried.

    Hotels and role are read live from the access list, never from the log, so the table
    shows what someone can see today rather than what they could see last time.
    """
    seen = normalise(log).drop_duplicates("email", keep="last").set_index("email")
    granted = access.normalise(access_table)

    rows = []
    for email in dict.fromkeys([*granted["email"], *seen.index]):
        if not email:
            continue
        who = access.principal(granted, email, known_sites)
        last = str(seen.loc[email, "last_seen"]) if email in seen.index else ""
        gap = days_since(last, now=now)
        rows.append({
            "Email": email,
            "Hotels": ALL_HOTELS if who.is_all else str(len(who.site_ids)),
            "Role": "Admin" if who.is_admin else ("Viewer" if who.has_access else "-"),
            "Last sign-in": last[:10] if last else NEVER,
            "Days since": gap,
            "Sign-ins": _count(seen.loc[email, "sign_ins"]) if email in seen.index else 0,
            "Status": _status(who.has_access, gap),
        })

    out = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    if out.empty:
        return out
    # Longest absence first: the rows worth acting on rise to the top.
    order = pd.to_numeric(out["Days since"], errors="coerce").fillna(10 ** 6)
    return out.assign(_o=order).sort_values("_o", ascending=False).drop(columns="_o") \
              .reset_index(drop=True)
