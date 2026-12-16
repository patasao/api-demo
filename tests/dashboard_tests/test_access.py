"""Who may see which hotels: the rules behind web_app_site_access.csv."""

import pandas as pd
import pytest

from dashboard.core import access

SITES = ["FSLAKE", "FSOLDTWN", "FSPARK", "FSRIVER"]


def _table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["email", "site_id", "role"])


# ---- normalise_email ----

def test_an_address_is_lower_cased_and_trimmed():
    assert access.normalise_email("  Bob.Smith@Example.COM ") == "bob.smith@example.com"


def test_a_missing_address_becomes_an_empty_string():
    assert access.normalise_email(None) == ""
    assert access.normalise_email("") == ""
    assert access.normalise_email(float("nan")) == ""


def test_a_guest_tenant_alias_is_turned_back_into_the_real_address():
    """Microsoft may return the #EXT# alias, but the CSV holds what people actually type."""
    alias = "bob_outlook.com#EXT#@contoso.onmicrosoft.com"
    assert access.normalise_email(alias) == "bob@outlook.com"


def test_the_alias_split_uses_the_last_underscore():
    alias = "first_last_outlook.com#EXT#@contoso.onmicrosoft.com"
    assert access.normalise_email(alias) == "first_last@outlook.com"


def test_an_alias_in_a_different_case_still_unmangles():
    alias = "Bob_Outlook.COM#EXT#@Contoso.onmicrosoft.com"
    assert access.normalise_email(alias) == "bob@outlook.com"


# ---- normalise ----

def test_the_table_comes_back_with_the_three_expected_columns():
    out = access.normalise(_table([["a@b.com", "FSRIVER", "Viewer"]]))
    assert list(out.columns) == ["email", "site_id", "role"]


def test_an_empty_or_missing_table_does_not_raise():
    for value in (None, pd.DataFrame()):
        out = access.normalise(value)
        assert out.empty
        assert list(out.columns) == ["email", "site_id", "role"]


def test_header_spelling_is_forgiven():
    raw = pd.DataFrame([{" Email ": "a@b.com", "SITE_ID": "fsriver", "Role": "admin"}])
    out = access.normalise(raw)
    assert out.loc[0, "email"] == "a@b.com"
    assert out.loc[0, "site_id"] == "FSRIVER"


def test_rows_with_no_address_are_dropped():
    out = access.normalise(_table([["", "FSRIVER", "Viewer"], ["a@b.com", "FSOLDTWN", "Viewer"]]))
    assert list(out["email"]) == ["a@b.com"]


def test_a_missing_role_column_is_treated_as_blank():
    raw = pd.DataFrame([{"email": "a@b.com", "site_id": "FSRIVER"}])
    assert access.normalise(raw).loc[0, "role"] == ""


# ---- principal ----

def test_a_listed_person_gets_only_their_own_hotels():
    table = _table([["a@b.com", "FSRIVER", "Viewer"],
                    ["a@b.com", "FSOLDTWN", "Viewer"],
                    ["other@b.com", "FSLAKE", "Viewer"]])
    who = access.principal(table, "a@b.com", SITES)
    assert who.site_ids == ("FSOLDTWN", "FSRIVER")
    assert who.has_access is True


def test_the_hotels_come_back_in_configured_order_not_csv_order():
    table = _table([["a@b.com", "FSRIVER", "Viewer"], ["a@b.com", "FSLAKE", "Viewer"]])
    assert access.principal(table, "a@b.com", SITES).site_ids == ("FSLAKE", "FSRIVER")


def test_an_unknown_address_gets_nothing():
    table = _table([["a@b.com", "FSRIVER", "Viewer"]])
    who = access.principal(table, "stranger@b.com", SITES)
    assert who.site_ids == ()
    assert who.has_access is False


def test_an_empty_table_blocks_everyone():
    who = access.principal(pd.DataFrame(), "a@b.com", SITES)
    assert who.has_access is False


def test_a_missing_table_blocks_everyone():
    """An unreadable CSV must fail shut, never open."""
    who = access.principal(None, "a@b.com", SITES)
    assert who.has_access is False


def test_a_blank_address_gets_nothing_even_when_rows_exist():
    table = _table([["a@b.com", "FSRIVER", "Viewer"]])
    assert access.principal(table, "", SITES).has_access is False


def test_matching_ignores_case_and_spacing():
    table = _table([["  A@B.com ", "FSRIVER", "Viewer"]])
    assert access.principal(table, "a@b.COM", SITES).site_ids == ("FSRIVER",)


def test_a_guest_signing_in_under_the_alias_still_matches_the_real_address():
    table = _table([["bob@outlook.com", "FSRIVER", "Viewer"]])
    alias = "bob_outlook.com#EXT#@contoso.onmicrosoft.com"
    assert access.principal(table, alias, SITES).site_ids == ("FSRIVER",)


def test_all_means_every_configured_hotel():
    table = _table([["boss@b.com", "ALL", "Viewer"]])
    who = access.principal(table, "boss@b.com", SITES)
    assert who.site_ids == tuple(SITES)
    assert who.is_all is True


def test_all_is_matched_whatever_the_case():
    table = _table([["boss@b.com", "all", "Viewer"]])
    assert access.principal(table, "boss@b.com", SITES).site_ids == tuple(SITES)


def test_a_site_that_is_not_configured_is_ignored():
    table = _table([["a@b.com", "NOSUCHSITE", "Viewer"], ["a@b.com", "FSRIVER", "Viewer"]])
    assert access.principal(table, "a@b.com", SITES).site_ids == ("FSRIVER",)


def test_only_bad_sites_means_no_access():
    table = _table([["a@b.com", "NOSUCHSITE", "Admin"]])
    assert access.principal(table, "a@b.com", SITES).has_access is False


def test_a_repeated_hotel_is_listed_once():
    table = _table([["a@b.com", "FSRIVER", "Viewer"], ["a@b.com", "FSRIVER", "Viewer"]])
    assert access.principal(table, "a@b.com", SITES).site_ids == ("FSRIVER",)


# ---- the Admin role ----

def test_the_admin_role_is_recognised():
    table = _table([["a@b.com", "FSRIVER", "Admin"]])
    assert access.principal(table, "a@b.com", SITES).is_admin is True


def test_the_admin_role_is_case_insensitive():
    for spelling in ("admin", "ADMIN", " Admin "):
        table = _table([["a@b.com", "FSRIVER", spelling]])
        assert access.principal(table, "a@b.com", SITES).is_admin is True


def test_a_viewer_is_not_an_admin():
    table = _table([["a@b.com", "FSRIVER", "Viewer"]])
    assert access.principal(table, "a@b.com", SITES).is_admin is False


def test_a_blank_or_misspelt_role_is_a_viewer():
    """Fails safe: a typo must never hand out the Admin tab."""
    for spelling in ("", "Adminn", "administrator", "Super"):
        table = _table([["a@b.com", "FSRIVER", spelling]])
        assert access.principal(table, "a@b.com", SITES).is_admin is False


def test_one_admin_row_is_enough():
    """The role belongs to the person, not to one hotel."""
    table = _table([["a@b.com", "FSRIVER", "Viewer"], ["a@b.com", "FSOLDTWN", "Admin"]])
    assert access.principal(table, "a@b.com", SITES).is_admin is True


def test_another_persons_admin_row_does_not_leak():
    table = _table([["a@b.com", "FSRIVER", "Viewer"], ["boss@b.com", "ALL", "Admin"]])
    assert access.principal(table, "a@b.com", SITES).is_admin is False


def test_the_role_and_the_hotels_are_independent():
    """Admin on one hotel unlocks the tab without widening which hotels they see."""
    table = _table([["a@b.com", "FSRIVER", "Admin"]])
    who = access.principal(table, "a@b.com", SITES)
    assert who.is_admin is True
    assert who.site_ids == ("FSRIVER",)


def test_a_viewer_can_hold_every_hotel_without_the_admin_tab():
    table = _table([["a@b.com", "ALL", "Viewer"]])
    who = access.principal(table, "a@b.com", SITES)
    assert who.site_ids == tuple(SITES)
    assert who.is_admin is False


def test_the_principal_remembers_the_normalised_address():
    table = _table([["a@b.com", "FSRIVER", "Viewer"]])
    assert access.principal(table, " A@B.COM ", SITES).email == "a@b.com"


@pytest.mark.parametrize("junk", ["nan", "NaN", "None"])
def test_placeholder_text_is_not_treated_as_a_site(junk):
    table = _table([["a@b.com", junk, "Viewer"]])
    assert access.principal(table, "a@b.com", SITES).has_access is False


class TestForgivingHeaders:
    """A CSV written in Excel rarely has the exact header the code wants."""

    def rows(self, columns):
        return pd.DataFrame([["a@b.com", "ALL", "Admin"]], columns=columns)

    def test_a_capitalised_header_still_works(self):
        who = access.principal(self.rows(["Email", "Site_ID", "Role"]), "a@b.com", SITES)
        assert who.site_ids == tuple(SITES)

    def test_a_space_in_the_header_still_works(self):
        who = access.principal(self.rows(["Email", "Site ID", "Role"]), "a@b.com", SITES)
        assert who.site_ids == tuple(SITES)

    def test_a_dash_in_the_header_still_works(self):
        who = access.principal(self.rows(["E-mail", "site-id", "role"]), "a@b.com", SITES)
        assert who.site_ids == tuple(SITES)

    def test_a_byte_order_mark_does_not_hide_the_column(self):
        who = access.principal(self.rows(["\ufeffemail", "site_id", "role"]),
                               "a@b.com", SITES)
        assert who.site_ids == tuple(SITES)

    def test_hotel_is_accepted_as_the_site_column(self):
        who = access.principal(self.rows(["email", "hotel", "role"]), "a@b.com", SITES)
        assert who.site_ids == tuple(SITES)

    def test_an_all_wildcard_is_read_in_any_case(self):
        table = pd.DataFrame([["a@b.com", "all", "Viewer"]],
                             columns=["email", "site_id", "role"])
        assert access.principal(table, "a@b.com", SITES).is_all is True


class TestNoAddressAtAll:
    """Microsoft does not always send an email claim, and that reads as 'nobody'."""

    def test_a_blank_address_has_no_access(self):
        table = _table([["a@b.com", "ALL", "Viewer"]])
        assert access.principal(table, "", SITES).has_access is False


class TestRoles:
    def test_there_are_exactly_two_roles(self):
        assert access.ROLES == ("Admin", "Viewer")


class TestWhatIsWrongWithAnEditedList:
    """Everything the Admin tab must refuse to save, said in plain words."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_a_good_list_has_nothing_wrong_with_it(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        assert access.problems(table, SITES) == []

    def test_a_completely_blank_row_is_ignored(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["", "", ""])
        assert access.problems(table, SITES) == []

    def test_an_address_without_an_at_sign_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["nobody", SITES[0], "Viewer"])
        assert any("nobody" in p for p in access.problems(table, SITES))

    def test_a_row_with_no_hotel_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", "", "Viewer"])
        assert any("c@d.com" in p for p in access.problems(table, SITES))

    def test_an_unknown_hotel_code_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", "NOPE", "Viewer"])
        assert any("NOPE" in p for p in access.problems(table, SITES))

    def test_an_unknown_role_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Boss"])
        assert any("Boss" in p for p in access.problems(table, SITES))

    def test_the_same_person_twice_for_one_hotel_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["a@b.com", "ALL", "Viewer"])
        assert any("twice" in p for p in access.problems(table, SITES))

    def test_the_same_person_at_two_hotels_is_fine(self):
        table = self.rows(["a@b.com", "ALL", "Admin"],
                          ["c@d.com", SITES[0], "Viewer"],
                          ["c@d.com", SITES[1], "Viewer"])
        assert access.problems(table, SITES) == []

    def test_a_list_with_no_admin_left_is_refused(self):
        table = self.rows(["a@b.com", "ALL", "Viewer"])
        assert any("Admin" in p for p in access.problems(table, SITES))

    def test_an_empty_list_is_refused(self):
        """Saving an empty file would lock everybody out, including the person saving."""
        assert access.problems(self.rows(), SITES) != []


class TestWhatGetsWritten:
    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_blank_rows_are_dropped(self):
        out = access.for_upload(self.rows(["A@B.com", "all", "admin"], ["", "", ""]))
        assert len(out) == 1

    def test_the_address_is_written_in_lower_case(self):
        out = access.for_upload(self.rows(["A@B.com", "all", "admin"]))
        assert out.iloc[0]["email"] == "a@b.com"

    def test_the_hotel_code_is_written_in_capitals(self):
        out = access.for_upload(self.rows(["a@b.com", "all", "admin"]))
        assert out.iloc[0]["site_id"] == "ALL"

    def test_the_role_is_written_the_way_the_file_expects(self):
        out = access.for_upload(self.rows(["a@b.com", "ALL", "admin"]))
        assert out.iloc[0]["role"] == "Admin"

    def test_a_missing_role_becomes_viewer(self):
        out = access.for_upload(self.rows(["a@b.com", "ALL", ""]))
        assert out.iloc[0]["role"] == "Viewer"

    def test_only_the_three_columns_are_written(self):
        extra = self.rows(["a@b.com", "ALL", "Admin"])
        extra["source_file"] = "web_app_site_access.csv"
        assert list(access.for_upload(extra).columns) == ["email", "site_id", "role"]

    def test_the_rows_come_out_in_a_steady_order(self):
        out = access.for_upload(self.rows(["z@b.com", "ALL", "Viewer"],
                                          ["a@b.com", "ALL", "Admin"]))
        assert list(out["email"]) == ["a@b.com", "z@b.com"]

    def test_the_file_written_has_a_header(self):
        raw = access.to_csv_bytes(self.rows(["a@b.com", "ALL", "Admin"]))
        assert raw.decode("utf-8").splitlines()[0] == "email,site_id,role"


class TestWhatIsAboutToChange:
    """Before saving, say what the save would do, in one line."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_nothing_changed_says_so(self):
        table = self.rows(["a@b.com", "ALL", "Admin"])
        assert access.change_summary(table, table) == ""

    def test_a_new_row_is_counted_as_added(self):
        before = self.rows(["a@b.com", "ALL", "Admin"])
        after = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        assert "1 added" in access.change_summary(before, after)

    def test_a_missing_row_is_counted_as_removed(self):
        before = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        after = self.rows(["a@b.com", "ALL", "Admin"])
        assert "1 removed" in access.change_summary(before, after)

    def test_a_changed_role_is_counted_on_its_own(self):
        before = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        after = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Admin"])
        assert "1 role changed" in access.change_summary(before, after)

    def test_several_changes_are_all_reported(self):
        before = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        after = self.rows(["a@b.com", "ALL", "Viewer"], ["e@f.com", SITES[1], "Viewer"])
        text = access.change_summary(before, after)
        assert "1 added" in text and "1 removed" in text and "1 role changed" in text


class TestWhoIsOnTheList:
    """The picker needs one entry per person, not one per row."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_an_empty_list_has_nobody_on_it(self):
        assert access.people(None) == []

    def test_each_address_appears_once(self):
        table = self.rows(["a@b.com", SITES[0], "Viewer"],
                          ["a@b.com", SITES[1], "Viewer"],
                          ["c@d.com", "ALL", "Admin"])
        assert access.people(table) == ["a@b.com", "c@d.com"]

    def test_the_same_address_typed_two_ways_is_one_person(self):
        table = self.rows(["A@B.com", SITES[0], "Viewer"],
                          [" a@b.com ", SITES[1], "Viewer"])
        assert access.people(table) == ["a@b.com"]


class TestWhereARoleSitsInTheList:
    """A dropdown needs a starting position, never an exception."""

    def test_admin_is_found(self):
        assert access.ROLES[access.role_index("Admin")] == "Admin"

    def test_a_blank_role_reads_as_viewer(self):
        assert access.ROLES[access.role_index("")] == "Viewer"

    def test_nonsense_reads_as_viewer_rather_than_raising(self):
        assert access.ROLES[access.role_index("Supervisor")] == "Viewer"


class TestWhatOnePersonHasToday:
    """The two controls are filled in from the stored rows."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def table(self):
        return self.rows(["a@b.com", "ALL", "Admin"],
                         ["c@d.com", SITES[0], "Viewer"],
                         ["c@d.com", SITES[1], "Viewer"])

    def test_every_hotel_that_person_has(self):
        assert access.hotels_for(self.table(), "c@d.com") == [SITES[0], SITES[1]]

    def test_somebody_not_on_the_list_has_none(self):
        assert access.hotels_for(self.table(), "nobody@b.com") == []

    def test_all_shows_as_a_hotel_of_its_own(self):
        assert access.hotels_for(self.table(), "a@b.com") == ["ALL"]

    def test_the_role_of_a_plain_viewer(self):
        assert access.role_for(self.table(), "c@d.com") == "Viewer"

    def test_the_role_of_an_admin(self):
        assert access.role_for(self.table(), "a@b.com") == "Admin"

    def test_admin_on_one_row_only_still_reads_as_admin(self):
        """Sign-in already works this way, so the box has to agree with it."""
        mixed = self.rows(["c@d.com", SITES[0], "Viewer"],
                          ["c@d.com", SITES[1], "Admin"])
        assert access.role_for(mixed, "c@d.com") == "Admin"

    def test_nobody_on_the_list_reads_as_a_viewer(self):
        assert access.role_for(self.table(), "nobody@b.com") == "Viewer"


class TestSettingOnePersonsHotels:
    """One person's rows are replaced wholesale; everybody else is copied through."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def table(self):
        return self.rows(["a@b.com", "ALL", "Admin"],
                         ["c@d.com", SITES[0], "Viewer"],
                         ["c@d.com", SITES[1], "Viewer"])

    def test_the_same_hotels_and_role_changes_nothing(self):
        out = access.set_person(self.table(), "c@d.com", [SITES[0], SITES[1]], "Viewer")
        assert access.change_summary(self.table(), out) == ""

    def test_a_hotel_can_be_added(self):
        out = access.set_person(self.table(), "c@d.com",
                                [SITES[0], SITES[1], SITES[2]], "Viewer")
        assert access.hotels_for(out, "c@d.com") == [SITES[0], SITES[1], SITES[2]]

    def test_a_hotel_can_be_taken_away(self):
        out = access.set_person(self.table(), "c@d.com", [SITES[0]], "Viewer")
        assert access.hotels_for(out, "c@d.com") == [SITES[0]]

    def test_several_hotels_without_all_is_allowed(self):
        out = access.set_person(None, "c@d.com", [SITES[0], SITES[2]], "Viewer")
        assert len(out) == 2
        assert "ALL" not in list(out["site_id"])

    def test_the_role_lands_on_every_row(self):
        out = access.set_person(self.table(), "c@d.com", [SITES[0], SITES[1]], "Admin")
        mine = out[out["email"] == "c@d.com"]
        assert set(mine["role"]) == {"Admin"}

    def test_nobody_else_is_touched(self):
        out = access.set_person(self.table(), "c@d.com", [], "Viewer")
        hit = out[out["email"] == "a@b.com"]
        assert len(hit) == 1 and hit["role"].iloc[0] == "Admin"

    def test_no_hotels_at_all_removes_the_person(self):
        out = access.set_person(self.table(), "c@d.com", [], "Viewer")
        assert "c@d.com" not in access.people(out)

    def test_the_same_hotel_twice_is_stored_once(self):
        out = access.set_person(None, "c@d.com", [SITES[0], SITES[0]], "Viewer")
        assert len(out) == 1


class TestAddingOnePerson:
    """A new row goes in beside the others, never over them."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def table(self):
        return self.rows(["a@b.com", "ALL", "Admin"])

    def test_the_new_row_is_there(self):
        out = access.add_row(self.table(), "New@B.com", SITES[0], "Viewer")
        hit = out[out["email"] == "new@b.com"]
        assert hit["site_id"].iloc[0] == SITES[0]
        assert hit["role"].iloc[0] == "Viewer"

    def test_the_rows_already_there_survive(self):
        out = access.add_row(self.table(), "new@b.com", SITES[0], "Viewer")
        assert "a@b.com" in access.people(out)

    def test_an_address_may_be_added_for_a_second_hotel(self):
        out = access.add_row(self.rows(["c@d.com", SITES[0], "Viewer"]),
                             "c@d.com", SITES[1], "Viewer")
        assert len(out) == 2

    def test_a_repeat_of_the_same_pair_does_not_double_the_row(self):
        out = access.add_row(self.rows(["c@d.com", SITES[0], "Viewer"]),
                             "c@d.com", SITES[0], "Admin")
        assert len(out) == 1

    def test_several_hotels_can_be_added_in_one_go(self):
        out = access.add_row(self.table(), "new@b.com", [SITES[0], SITES[2]], "Viewer")
        assert access.hotels_for(out, "new@b.com") == [SITES[0], SITES[2]]

    def test_adding_no_hotels_adds_nobody(self):
        out = access.add_row(self.table(), "new@b.com", [], "Viewer")
        assert "new@b.com" not in access.people(out)


class TestWhyARowCannotBeAdded:
    """The Add button explains itself before it is pressed."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_a_good_row_has_no_complaints(self):
        assert access.add_problems(self.rows(["a@b.com", "ALL", "Admin"]),
                                   "c@d.com", SITES[0], "Viewer", SITES) == []

    def test_text_that_is_not_an_address_is_refused(self):
        found = access.add_problems(None, "Bob", SITES[0], "Viewer", SITES)
        assert any("email address" in line for line in found)

    def test_an_unknown_hotel_is_refused(self):
        found = access.add_problems(None, "c@d.com", "NOWHERE", "Viewer", SITES)
        assert any("NOWHERE" in line for line in found)

    def test_all_is_accepted_as_a_hotel(self):
        assert access.add_problems(None, "c@d.com", "ALL", "Viewer", SITES) == []

    def test_an_address_already_on_the_list_is_not_judged_here(self):
        """Being on the list already is a job for already_there, not a bad row."""
        assert access.add_problems(self.rows(["c@d.com", SITES[0], "Viewer"]),
                                   "c@d.com", SITES[1], "Admin", SITES) == []

    def test_a_list_of_good_hotels_has_no_complaints(self):
        assert access.add_problems(None, "c@d.com", [SITES[0], SITES[1]],
                                   "Viewer", SITES) == []

    def test_picking_no_hotel_at_all_is_refused(self):
        found = access.add_problems(None, "c@d.com", [], "Viewer", SITES)
        assert any("at least one hotel" in line for line in found)

    def test_one_bad_hotel_among_good_ones_is_refused(self):
        found = access.add_problems(None, "c@d.com", [SITES[0], "NOWHERE"],
                                    "Viewer", SITES)
        assert any("NOWHERE" in line for line in found)



class TestWhoCanGrantAccess:
    """A blocked visitor is shown every Admin, so they can ask any one of them."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def test_an_empty_list_has_nobody(self):
        assert access.admins(None) == []

    def test_a_list_with_no_admin_has_nobody(self):
        assert access.admins(self.rows(["c@d.com", SITES[0], "Viewer"])) == []

    def test_only_the_admins_come_back(self):
        table = self.rows(["a@b.com", "ALL", "Admin"], ["c@d.com", SITES[0], "Viewer"])
        assert access.admins(table) == ["a@b.com"]

    def test_all_five_admins_come_back_not_just_one(self):
        rows = [[f"a{i}@b.com", "ALL", "Admin"] for i in range(5)]
        assert len(access.admins(self.rows(*rows))) == 5

    def test_an_admin_with_several_hotels_appears_once(self):
        table = self.rows(["a@b.com", SITES[0], "Admin"], ["a@b.com", SITES[1], "Admin"])
        assert access.admins(table) == ["a@b.com"]

    def test_admin_on_one_row_only_still_counts(self):
        table = self.rows(["a@b.com", SITES[0], "Viewer"], ["a@b.com", SITES[1], "Admin"])
        assert access.admins(table) == ["a@b.com"]

    def test_the_role_is_read_however_it_was_typed(self):
        assert access.admins(self.rows(["a@b.com", "ALL", " admin "])) == ["a@b.com"]

    def test_they_come_out_in_a_steady_order(self):
        table = self.rows(["z@b.com", "ALL", "Admin"], ["a@b.com", "ALL", "Admin"])
        assert access.admins(table) == ["a@b.com", "z@b.com"]


class TestSomebodyAlreadyOnTheList:
    """Adding an address that is already there sends the admin to the editor above."""

    def rows(self, *rows):
        return pd.DataFrame(list(rows), columns=["email", "site_id", "role"])

    def table(self):
        return self.rows(["c@d.com", SITES[0], "Viewer"],
                         ["c@d.com", SITES[1], "Viewer"])

    def test_an_address_nobody_has_says_nothing(self):
        assert access.already_there(self.table(), "new@b.com") == ""

    def test_an_empty_list_says_nothing(self):
        assert access.already_there(None, "c@d.com") == ""

    def test_no_address_at_all_says_nothing(self):
        assert access.already_there(self.table(), "") == ""

    def test_the_address_is_named(self):
        assert "c@d.com" in access.already_there(self.table(), "c@d.com")

    def test_every_hotel_they_hold_is_named(self):
        line = access.already_there(self.table(), "c@d.com")
        assert SITES[0] in line and SITES[1] in line

    def test_their_role_is_named(self):
        assert "Viewer" in access.already_there(self.table(), "c@d.com")

    def test_an_admin_is_named_as_an_admin(self):
        assert "Admin" in access.already_there(self.rows(["c@d.com", "ALL", "Admin"]),
                                               "c@d.com")

    def test_it_points_at_the_section_above(self):
        assert "above" in access.already_there(self.table(), "c@d.com")

    def test_the_same_address_typed_differently_still_matches(self):
        assert access.already_there(self.table(), " C@D.com ") != ""
