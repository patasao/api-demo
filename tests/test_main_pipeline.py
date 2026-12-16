"""main.py cleans and transforms one site at a time, releasing each before the next.
Holding every site at once is what killed the CI runner, not concurrency."""

from datetime import datetime

import pandas as pd
import pytest

import config
import main as main_module
from services import etl_status

# FSLAKE first: it is the hotel these tests drop, and it must be present to be dropped.
SITES = [("FSLAKE", "FSLAKE", 1), ("FSV", "FSVALLEY", 1), ("FSH", "FSRIVER", 4)]


class Spy:
    def __init__(self):
        self.extract_groups = None
        self.clean_calls = []          # one entry per Clean(...) construction
        self.transform_calls = []      # (group_ids, cleaned_df) per PMSTransform(...)
        self.live_at_once = 0          # peak cleaned dicts alive at the same time
        self.flushed = False
        self.skipped = []              # sites FakeClean reports as dropped
        self.clean_raises = set()
        self.transform_fails = set()


@pytest.fixture
def spy(monkeypatch):
    s = Spy()

    class FakeExtract:
        def __init__(self, group_ids=None):
            s.extract_groups = group_ids

        def extract(self):
            pass

    class FakeClean:
        def __init__(self, group_ids=None):
            s.clean_calls.append(group_ids)
            site = (group_ids[0][0], group_ids[0][1])
            if site in s.clean_raises:
                raise RuntimeError(f"clean exploded for {site}")
            self.skipped_sites = [site] if site in s.skipped else []
            self._site = site

        def all(self):
            return {f"{self._site[0]}_{self._site[1]}_rooms": pd.DataFrame()}

    class FakePMSTransform:
        def __init__(self, group_ids=None, current_year_only=True, years=None, cleaned_df=None):
            s.transform_calls.append((group_ids, cleaned_df))
            s.live_at_once = max(s.live_at_once, len(cleaned_df))
            self._site = (group_ids[0][0], group_ids[0][1])

        def transform(self):
            return self._site not in s.transform_fails

    # Pinned, not read live: config.group_ids is edited by hand to target a subset,
    # and these tests assert on which hotels reach which step.
    monkeypatch.setitem(config.pms, "sites", list(SITES))
    monkeypatch.setattr(main_module, "PMSAPI", FakeExtract)
    monkeypatch.setattr(main_module, "Clean", FakeClean)
    monkeypatch.setattr(main_module, "PMSTransform", FakePMSTransform)
    monkeypatch.setattr(etl_status, "flush", lambda **kw: setattr(s, "flushed", True) or True)
    etl_status.reset(now=datetime(2026, 8, 26, 9, 0, 0))
    yield s
    etl_status.reset()


def _sites(calls):
    return [(g[0][0], g[0][1]) for g in calls]


# --- extract is unchanged: it streams to the raw folder and retains nothing ---

def test_extract_still_gets_every_site_in_one_go(spy):
    main_module.main()
    assert spy.extract_groups == list(SITES)


# --- clean and transform are now per site ---

def test_clean_runs_once_per_site(spy):
    main_module.main()

    assert len(spy.clean_calls) == len(SITES)
    assert _sites(spy.clean_calls) == [(g[0], g[1]) for g in SITES]


def test_each_clean_gets_exactly_one_site(spy):
    main_module.main()
    assert all(len(g) == 1 for g in spy.clean_calls)


def test_transform_runs_once_per_site(spy):
    main_module.main()

    assert len(spy.transform_calls) == len(SITES)
    assert all(len(g) == 1 for g, _ in spy.transform_calls)


def test_only_one_site_of_cleaned_data_is_ever_held(spy):
    """The whole point. Peak memory must be one site, not twenty-five."""
    main_module.main()
    assert spy.live_at_once == 1


def test_each_transform_gets_its_own_sites_frames(spy):
    main_module.main()

    for group_ids, cleaned in spy.transform_calls:
        group, site = group_ids[0][0], group_ids[0][1]
        assert list(cleaned) == [f"{group}_{site}_rooms"]


# --- failures stay local to one site ---

def test_a_skipped_site_is_not_transformed(spy):
    spy.skipped = [("FSLAKE", "FSLAKE")]

    main_module.main()

    assert ("FSLAKE", "FSLAKE") not in _sites([g for g, _ in spy.transform_calls])
    assert len(spy.transform_calls) == len(SITES) - 1


def test_a_skipped_site_does_not_stop_the_others(spy):
    spy.skipped = [("FSLAKE", "FSLAKE")]

    main_module.main()

    assert len(spy.clean_calls) == len(SITES)


def test_a_site_that_raises_does_not_stop_the_others(spy):
    """One bad hotel must cost that hotel, not the twenty-four after it."""
    spy.clean_raises = {("FSV", "FSVALLEY")}

    with pytest.raises(SystemExit):
        main_module.main()

    assert len(spy.clean_calls) == len(SITES)
    assert ("FSH", "FSRIVER") in _sites([g for g, _ in spy.transform_calls])


def test_a_raising_site_fails_the_run(spy):
    spy.clean_raises = {("FSV", "FSVALLEY")}

    with pytest.raises(SystemExit) as exit_info:
        main_module.main()

    assert exit_info.value.code == 1


def test_a_failed_transform_fails_the_run(spy):
    spy.transform_fails = {("FSH", "FSRIVER")}

    with pytest.raises(SystemExit) as exit_info:
        main_module.main()

    assert exit_info.value.code == 1


def test_a_merely_skipped_site_does_not_fail_the_run(spy):
    """Missing required data upstream is a known state, recorded in ETL_status.csv.
    It should not turn the whole scheduled job red every single day."""
    spy.skipped = [("FSLAKE", "FSLAKE")]

    main_module.main()      # must not raise SystemExit


def test_skipped_sites_do_not_add_an_unattributed_error_row(spy):
    """Clean already wrote an attributed ERROR per hotel. A second row out here would
    carry no step, group or site, and the Admin tab's filters would hide it."""
    spy.skipped = [("FSLAKE", "FSLAKE")]

    main_module.main()

    blanks = [r for r in etl_status.rows()
              if r["status"] == etl_status.ERROR and not r["site_id"]]
    assert blanks == []


# --- the status buffer still spans the whole run ---

def test_the_buffer_is_flushed_once_at_the_end(spy):
    main_module.main()
    assert spy.flushed is True


def test_the_buffer_is_flushed_even_when_extract_raises(spy, monkeypatch):
    class Boom:
        def __init__(self, group_ids=None):
            pass

        def extract(self):
            raise RuntimeError("extract exploded")

    monkeypatch.setattr(main_module, "PMSAPI", Boom)

    with pytest.raises(SystemExit) as exit_info:
        main_module.main()

    assert exit_info.value.code == 1
    assert spy.flushed is True


def test_the_buffer_is_flushed_when_a_site_raises(spy):
    spy.clean_raises = {("FSV", "FSVALLEY")}

    with pytest.raises(SystemExit):
        main_module.main()

    assert spy.flushed is True
