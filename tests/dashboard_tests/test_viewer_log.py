"""The sign-in log beside ETL_status.csv, and the Admin access review.

One shared file, one row per person. The access CSV is never written, so a sign-in can
never damage the thing that grants access.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd

from dashboard.core import viewer_log as vl

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=timezone.utc)


def _access(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["email", "site_id", "role"])


def _log(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=vl.COLUMNS)


def _row(email, days_ago, sign_ins=3, status=vl.ALLOWED, hotels="2"):
    seen = (NOW - timedelta(days=days_ago)).isoformat(timespec="seconds")
    first = (NOW - timedelta(days=days_ago + 30)).isoformat(timespec="seconds")
    return [email, first, seen, str(sign_ins), status, hotels]


# ---- normalise ----

def test_a_missing_log_comes_back_empty_with_the_right_columns():
    for value in (None, pd.DataFrame()):
        out = vl.normalise(value)
        assert out.empty
        assert list(out.columns) == vl.COLUMNS


def test_a_missing_column_is_filled_in_rather_than_raising():
    out = vl.normalise(pd.DataFrame([{"email": "a@b.com"}]))
    assert out.loc[0, "sign_ins"] == ""


def test_header_spelling_is_forgiven():
    out = vl.normalise(pd.DataFrame([{" Email ": "A@B.com", "Last_Seen": "2026-01-01"}]))
    assert out.loc[0, "email"] == "a@b.com"
    assert out.loc[0, "last_seen"] == "2026-01-01"


# ---- merge ----

def test_a_first_sign_in_starts_the_file():
    out = vl.merge(None, "a@b.com", allowed=True, hotels=2, when=NOW)
    assert len(out) == 1
    assert out.loc[0, "email"] == "a@b.com"
    assert out.loc[0, "sign_ins"] == "1"
    assert out.loc[0, "first_seen"] == out.loc[0, "last_seen"]


def test_a_later_sign_in_moves_last_seen_but_keeps_first_seen():
    first = vl.merge(None, "a@b.com", allowed=True, hotels=2, when=NOW - timedelta(days=5))
    second = vl.merge(first, "a@b.com", allowed=True, hotels=2, when=NOW)
    assert second.loc[0, "first_seen"] == first.loc[0, "first_seen"]
    assert second.loc[0, "last_seen"] == NOW.isoformat(timespec="seconds")
    assert second.loc[0, "sign_ins"] == "2"


def test_one_person_never_gets_a_second_row():
    out = vl.merge(_log([_row("a@b.com", 10)]), "a@b.com", allowed=True, hotels=2, when=NOW)
    assert len(out) == 1


def test_nobody_elses_row_is_touched():
    existing = _log([_row("other@b.com", 4, sign_ins=9), _row("a@b.com", 10)])
    out = vl.merge(existing, "a@b.com", allowed=True, hotels=2, when=NOW).set_index("email")
    assert out.loc["other@b.com", "sign_ins"] == "9"
    assert out.loc["a@b.com", "sign_ins"] == "4"


def test_a_new_person_is_appended_to_the_others():
    existing = _log([_row("other@b.com", 4)])
    out = vl.merge(existing, "new@b.com", allowed=True, hotels=1, when=NOW)
    assert set(out["email"]) == {"other@b.com", "new@b.com"}


def test_the_address_is_stored_normalised():
    out = vl.merge(None, "  A@B.COM ", allowed=True, hotels=1, when=NOW)
    assert out.loc[0, "email"] == "a@b.com"


def test_a_guest_alias_is_stored_as_the_real_address():
    alias = "bob_outlook.com#EXT#@contoso.onmicrosoft.com"
    out = vl.merge(None, alias, allowed=True, hotels=1, when=NOW)
    assert out.loc[0, "email"] == "bob@outlook.com"


def test_a_guest_alias_updates_the_row_written_under_the_real_address():
    existing = _log([_row("bob@outlook.com", 3, sign_ins=7)])
    alias = "bob_outlook.com#EXT#@contoso.onmicrosoft.com"
    out = vl.merge(existing, alias, allowed=True, hotels=1, when=NOW)
    assert len(out) == 1
    assert out.loc[0, "sign_ins"] == "8"


def test_a_blocked_attempt_is_recorded():
    """Someone with no access still leaves a trace, which is the point of logging them."""
    out = vl.merge(None, "stranger@b.com", allowed=False, hotels=0, when=NOW)
    assert out.loc[0, "status"] == vl.BLOCKED


def test_being_let_in_later_clears_the_blocked_mark():
    blocked = vl.merge(None, "a@b.com", allowed=False, hotels=0, when=NOW - timedelta(days=1))
    out = vl.merge(blocked, "a@b.com", allowed=True, hotels=3, when=NOW)
    assert out.loc[0, "status"] == vl.ALLOWED


def test_every_hotel_is_stored_as_a_word_not_a_number():
    out = vl.merge(None, "a@b.com", allowed=True, hotels=vl.ALL_HOTELS, when=NOW)
    assert out.loc[0, "hotels"] == vl.ALL_HOTELS


def test_a_corrupt_count_restarts_at_one_rather_than_raising():
    broken = _log([["a@b.com", "", "", "not a number", vl.ALLOWED, "2"]])
    assert vl.merge(broken, "a@b.com", allowed=True, hotels=2, when=NOW).loc[0, "sign_ins"] == "1"


def test_a_blank_address_changes_nothing():
    existing = _log([_row("a@b.com", 2)])
    assert vl.merge(existing, "", allowed=True, hotels=1, when=NOW) is None
    assert vl.merge(existing, None, allowed=True, hotels=1, when=NOW) is None


def test_the_columns_are_stable():
    assert list(vl.merge(None, "a@b.com", allowed=True, hotels=1,
                         when=NOW).columns) == vl.COLUMNS


def test_a_duplicated_row_is_collapsed_to_one():
    """A hand edit can leave two rows for one person; the next write folds them into one,
    keeping the total rather than picking a winner."""
    existing = _log([_row("a@b.com", 5, sign_ins=4), _row("a@b.com", 2, sign_ins=6)])
    out = vl.merge(existing, "a@b.com", allowed=True, hotels=1, when=NOW)
    assert len(out) == 1
    assert out.loc[0, "sign_ins"] == "11"


# ---- days_since ----

def test_days_since_counts_whole_days():
    assert vl.days_since((NOW - timedelta(days=7)).isoformat(), now=NOW) == 7


def test_days_since_is_none_when_there_is_no_stamp():
    assert vl.days_since("", now=NOW) is None
    assert vl.days_since(None, now=NOW) is None


def test_an_unreadable_stamp_does_not_raise():
    assert vl.days_since("last Tuesday", now=NOW) is None


# ---- review ----

def test_everyone_with_access_appears_even_if_they_never_signed_in():
    access = _access([["new@b.com", "SITEA", "Viewer"]])
    out = vl.review(pd.DataFrame(), access, ["SITEA"], now=NOW)
    assert list(out["Email"]) == ["new@b.com"]
    assert out.loc[0, "Last sign-in"] == vl.NEVER
    assert out.loc[0, "Status"] == vl.NEVER_SIGNED_IN


def test_a_recent_sign_in_reads_as_active():
    access = _access([["a@b.com", "SITEA", "Viewer"]])
    out = vl.review(_log([_row("a@b.com", 3)]), access, ["SITEA"], now=NOW)
    assert out.loc[0, "Status"] == vl.ACTIVE
    assert out.loc[0, "Days since"] == 3


def test_a_long_absence_reads_as_dormant():
    """The whole point: find the person who left and nobody mentioned it."""
    access = _access([["gone@b.com", "SITEA", "Viewer"]])
    out = vl.review(_log([_row("gone@b.com", 200)]), access, ["SITEA"], now=NOW)
    assert out.loc[0, "Status"] == vl.DORMANT


def test_the_dormancy_line_is_the_configured_number_of_days():
    access = _access([["a@b.com", "SITEA", "Viewer"]])
    under = vl.review(_log([_row("a@b.com", vl.DORMANT_DAYS - 1)]), access, ["SITEA"], now=NOW)
    over = vl.review(_log([_row("a@b.com", vl.DORMANT_DAYS)]), access, ["SITEA"], now=NOW)
    assert under.loc[0, "Status"] == vl.ACTIVE
    assert over.loc[0, "Status"] == vl.DORMANT


def test_someone_who_tried_but_is_not_listed_is_shown_as_having_no_access():
    out = vl.review(_log([_row("stranger@b.com", 2, status=vl.BLOCKED, hotels="0")]),
                    _access([]), ["SITEA"], now=NOW)
    assert list(out["Email"]) == ["stranger@b.com"]
    assert out.loc[0, "Status"] == vl.NO_ACCESS


def test_the_hotel_count_comes_from_the_access_list_not_the_log():
    """The log records what they had; the review must show what they have now."""
    access = _access([["a@b.com", "SITEA", "Viewer"], ["a@b.com", "SITEB", "Viewer"]])
    out = vl.review(_log([_row("a@b.com", 1, hotels="99")]), access,
                    ["SITEA", "SITEB"], now=NOW)
    assert out.loc[0, "Hotels"] == "2"


def test_every_hotel_is_spelled_out_rather_than_counted():
    access = _access([["boss@b.com", "ALL", "Admin"]])
    out = vl.review(_log([_row("boss@b.com", 1)]), access, ["SITEA", "SITEB"], now=NOW)
    assert out.loc[0, "Hotels"] == vl.ALL_HOTELS


def test_the_role_is_shown():
    access = _access([["boss@b.com", "ALL", "Admin"], ["a@b.com", "SITEA", "Viewer"]])
    out = vl.review(_log([]), access, ["SITEA"], now=NOW).set_index("Email")
    assert out.loc["boss@b.com", "Role"] == "Admin"
    assert out.loc["a@b.com", "Role"] == "Viewer"


def test_the_longest_absence_is_listed_first():
    access = _access([["a@b.com", "SITEA", "Viewer"], ["b@b.com", "SITEA", "Viewer"],
                      ["never@b.com", "SITEA", "Viewer"]])
    log = _log([_row("a@b.com", 2), _row("b@b.com", 120)])
    out = vl.review(log, access, ["SITEA"], now=NOW)
    assert list(out["Email"]) == ["never@b.com", "b@b.com", "a@b.com"]


def test_an_empty_log_and_an_empty_access_list_give_an_empty_table():
    out = vl.review(pd.DataFrame(), pd.DataFrame(), ["SITEA"], now=NOW)
    assert out.empty
    assert list(out.columns) == vl.REVIEW_COLUMNS


def test_the_review_columns_are_stable():
    access = _access([["a@b.com", "SITEA", "Viewer"]])
    out = vl.review(_log([_row("a@b.com", 1)]), access, ["SITEA"], now=NOW)
    assert list(out.columns) == vl.REVIEW_COLUMNS


def test_one_person_appears_once_however_many_access_rows_they_have():
    access = _access([["a@b.com", "SITEA", "Viewer"], ["a@b.com", "SITEB", "Admin"]])
    out = vl.review(_log([_row("a@b.com", 1)]), access, ["SITEA", "SITEB"], now=NOW)
    assert len(out) == 1


def test_matching_between_the_log_and_the_access_list_ignores_case():
    access = _access([["A@B.com", "SITEA", "Viewer"]])
    out = vl.review(_log([_row("a@b.com", 4)]), access, ["SITEA"], now=NOW)
    assert len(out) == 1
    assert out.loc[0, "Days since"] == 4


def test_the_sign_in_count_is_shown():
    access = _access([["a@b.com", "SITEA", "Viewer"]])
    out = vl.review(_log([_row("a@b.com", 1, sign_ins=42)]), access, ["SITEA"], now=NOW)
    assert out.loc[0, "Sign-ins"] == 42
