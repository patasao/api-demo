"""Who may see which hotels, from web_app_site_access.csv.

Pure rules, no Streamlit and no network, so every branch is testable.
"""

import re
from typing import NamedTuple, Optional, Sequence

import pandas as pd

ALL_SITES = "ALL"
ADMIN = "admin"
ADMIN_ROLE = "Admin"
VIEWER = "Viewer"
ROLES = (ADMIN_ROLE, VIEWER)
COLUMNS = ("email", "site_id", "role")
PLACEHOLDERS = ("", "nan", "none", "nat", "null")

GUEST_MARK = "#ext#"

# Headers are typed by hand in Excel, so punctuation and case are squeezed out first
# and the usual other names for each column are accepted.
ALIASES = {
    "e_mail": "email", "mail": "email", "email_address": "email",
    "user_email": "email", "address": "email",
    "site": "site_id", "siteid": "site_id", "site_code": "site_id",
    "sites": "site_id", "hotel": "site_id", "hotel_id": "site_id",
    "hotel_code": "site_id", "property": "site_id",
    "roles": "role", "access": "role", "access_level": "role",
}


def column_key(name) -> str:
    """A header reduced to letters and digits, so `Site ID` and `site-id` agree."""
    squeezed = re.sub(r"[^a-z0-9]+", "_", str(name).strip().casefold()).strip("_")
    return ALIASES.get(squeezed, squeezed)


def _text(value) -> str:
    """Trimmed text. Pandas placeholders for a missing cell come back as an empty string."""
    text = "" if value is None else str(value).strip()
    return "" if text.casefold() in PLACEHOLDERS else text


def normalise_email(value) -> str:
    """Lower-cased and trimmed. A guest's #EXT# tenant alias is turned back into the real
    address, so the CSV holds what people actually type rather than identity-provider bookkeeping."""
    text = _text(value).casefold()
    if GUEST_MARK not in text:
        return text
    local = text.split(GUEST_MARK, 1)[0]
    name, sep, domain = local.rpartition("_")
    return f"{name}@{domain}" if sep and name and domain else text


def normalise(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Three tidy string columns. A missing file or column yields an empty table, never
    an exception, so the caller's "no rows means no access" rule does the blocking."""
    blank = pd.DataFrame(columns=list(COLUMNS))
    if df is None or len(df) == 0:
        return blank
    by_name = {column_key(c): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for name in COLUMNS:
        source = by_name.get(name)
        out[name] = "" if source is None else df[source]
    out["email"] = out["email"].map(normalise_email)
    out["site_id"] = out["site_id"].map(lambda v: _text(v).upper())
    out["role"] = out["role"].map(_text)
    kept = out[out["email"] != ""]
    return kept.reset_index(drop=True) if len(kept) else blank


class Principal(NamedTuple):
    """One signed-in person, after the CSV has had its say."""

    email: str
    site_ids: tuple
    is_admin: bool
    is_all: bool

    @property
    def has_access(self) -> bool:
        return bool(self.site_ids)


def rows_for(df: Optional[pd.DataFrame], email) -> pd.DataFrame:
    """Every row belonging to one address, matched on the normalised form."""
    table = normalise(df)
    wanted = normalise_email(email)
    if not wanted or table.empty:
        return table.iloc[0:0]
    return table[table["email"] == wanted]


def principal(df: Optional[pd.DataFrame], email, known_sites: Sequence[str]) -> Principal:
    """Site access and role are read independently: Admin unlocks the Admin tab and says
    nothing about hotels, and ALL grants every hotel and says nothing about the role."""
    wanted = normalise_email(email)
    mine = rows_for(df, email)
    is_admin = any(r.casefold() == ADMIN for r in mine["role"])
    picked = {s for s in mine["site_id"] if s}
    if ALL_SITES in picked:
        return Principal(wanted, tuple(known_sites), is_admin, True)
    chosen = tuple(s for s in known_sites if str(s).upper() in picked)
    return Principal(wanted, chosen, is_admin, False)


def _tidy_role(value) -> str:
    """Admin or Viewer, however it was typed. Anything blank is a plain Viewer."""
    text = _text(value).casefold()
    for role in ROLES:
        if text == role.casefold():
            return role
    return VIEWER if not text else _text(value)


def problems(df: Optional[pd.DataFrame], known_sites: Sequence[str]) -> list:
    """Everything wrong with an edited access list, in plain words.

    An empty list is itself a problem: saving one would lock out everybody, including
    whoever pressed save.
    """
    table = normalise(df)
    if table.empty:
        return ["The list is empty. Saving it would remove access for everyone, "
                "including you."]
    known = {str(s).upper() for s in known_sites} | {ALL_SITES}
    found = []
    seen = set()
    for _, row in table.iterrows():
        email, site, role = row["email"], row["site_id"], row["role"]
        if "@" not in email:
            found.append(f"'{email}' is not a valid email address.")
            continue
        if not site:
            found.append(f"{email} has no hotel. Please use ALL, or a valid "
                         "hotel code.")
        elif site not in known:
            found.append(f"'{site}' is not recognised as a hotel by this report. "
                         "Please use ALL, or a hotel code from the list.")
        if role and _tidy_role(role) not in ROLES:
            found.append(f"'{role}' is not a valid role. Please use Admin or "
                         "Viewer.")
        pair = (email, site)
        if pair in seen:
            found.append(f"{email} appears twice for {site or 'no hotel'}.")
        seen.add(pair)
    if not any(_tidy_role(r) == "Admin" for r in table["role"]):
        found.append("No one would be left with the Admin role, so this change "
                     "could not be reversed.")
    return found


def for_upload(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The three columns the file holds, tidied and in a steady order.

    Any other column is dropped, including the `source_file` one the reader adds.
    """
    table = normalise(df)
    if table.empty:
        return pd.DataFrame(columns=list(COLUMNS))
    out = table.copy()
    out["role"] = out["role"].map(_tidy_role)
    out = out[out["email"] != ""]
    out = out.drop_duplicates(subset=["email", "site_id"])
    return out.sort_values(["email", "site_id"]).reset_index(drop=True)[list(COLUMNS)]


def to_csv_bytes(df: Optional[pd.DataFrame]) -> bytes:
    """The file as it is written back to disk."""
    return for_upload(df).to_csv(index=False).encode("utf-8")


def _pairs(df) -> dict:
    out = for_upload(df)
    return {(r["email"], r["site_id"]): r["role"] for _, r in out.iterrows()}


def change_summary(before, after) -> str:
    """What saving would do, counted by row. Empty when nothing would change."""
    was, now = _pairs(before), _pairs(after)
    added = len(set(now) - set(was))
    removed = len(set(was) - set(now))
    changed = sum(1 for k in set(was) & set(now) if was[k] != now[k])
    parts = [f"{n} {word}" for n, word in
             ((added, "added"), (removed, "removed"), (changed, "role changed"))
             if n]
    return ", ".join(parts)


def people(df: Optional[pd.DataFrame]) -> list:
    """Every address on the list, once each, in order. The picker is built from this."""
    return list(dict.fromkeys(for_upload(df)["email"]))


def admins(df: Optional[pd.DataFrame]) -> list:
    """Every address holding the Admin role, once each. These are the people who can
    grant access, so a blocked visitor is shown all of them, not just one."""
    table = for_upload(df)
    held = [row["email"] for _, row in table.iterrows()
            if _tidy_role(row["role"]) == ADMIN_ROLE]
    return list(dict.fromkeys(held))


def role_index(value) -> int:
    """Where a role sits in ROLES. Anything unrecognised reads as Viewer, never raises."""
    role = _tidy_role(value)
    return ROLES.index(role) if role in ROLES else ROLES.index(VIEWER)


def _as_sites(value) -> list:
    """One hotel or several, as a list of site codes. A bare string counts as one."""
    values = [value] if isinstance(value, str) else list(value or ())
    return list(dict.fromkeys(_text(v).upper() for v in values if _text(v)))


def hotels_for(df: Optional[pd.DataFrame], email) -> list:
    """Every hotel one person holds. ALL is a hotel of its own here."""
    table = for_upload(df)
    return list(table[table["email"] == normalise_email(email)]["site_id"])


def role_for(df: Optional[pd.DataFrame], email) -> str:
    """One person's role. Admin on any row is Admin everywhere, which is how
    `principal` already reads it, so the editor has to agree."""
    table = for_upload(df)
    mine = table[table["email"] == normalise_email(email)]
    return ADMIN_ROLE if any(_tidy_role(r) == ADMIN_ROLE for r in mine["role"]) \
        else VIEWER


def set_person(df: Optional[pd.DataFrame], email, site_ids, role) -> pd.DataFrame:
    """One person's rows replaced by exactly these hotels at this role.

    Everybody else is copied through untouched, and no hotels at all removes the person.
    """
    table = for_upload(df)
    wanted = normalise_email(email)
    others = table[table["email"] != wanted]
    rows = [{"email": wanted, "site_id": site, "role": _tidy_role(role)}
            for site in _as_sites(site_ids)]
    fresh = pd.DataFrame(rows, columns=list(COLUMNS))
    return for_upload(pd.concat([others, fresh], ignore_index=True))


def add_row(df: Optional[pd.DataFrame], email, site_ids, role) -> pd.DataFrame:
    """The list with one row per hotel added. A pair already on it keeps the role it has."""
    table = for_upload(df)
    rows = [{"email": normalise_email(email), "site_id": site, "role": _tidy_role(role)}
            for site in _as_sites(site_ids)]
    if not rows:
        return table
    fresh = pd.DataFrame(rows, columns=list(COLUMNS))
    return for_upload(pd.concat([table, fresh], ignore_index=True))


def add_problems(df: Optional[pd.DataFrame], email, site_ids, role,
                 known_sites: Sequence[str]) -> list:
    """Why a new person cannot be added, in plain words. Empty when they can."""
    wanted = normalise_email(email)
    sites = _as_sites(site_ids)
    known = {str(s).upper() for s in known_sites} | {ALL_SITES}
    found = []
    if "@" not in wanted:
        found.append(f"'{_text(email)}' is not a valid email address.")
    if not sites:
        found.append("Please select at least one hotel, or ALL for every hotel.")
    for site in sites:
        if site not in known:
            found.append(f"'{site}' is not recognised as a hotel by this report. "
                         "Please use ALL, or a hotel code from the list.")
    if _tidy_role(role) not in ROLES:
        found.append(f"'{_text(role)}' is not a valid role. Please use Admin or "
                     "Viewer.")
    return found


def already_there(df: Optional[pd.DataFrame], email) -> str:
    """One line about an address that is already on the list, naming its hotels and role.

    Empty when the address is new. Changing somebody belongs in the editor, not here.
    """
    wanted = normalise_email(email)
    held = hotels_for(df, wanted) if wanted else []
    if not held:
        return ""
    return (f"{wanted} already has access to {', '.join(held)} with the "
            f"{role_for(df, wanted)} role. Please use the section above to change "
            "it.")
