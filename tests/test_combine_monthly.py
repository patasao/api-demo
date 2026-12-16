"""Rolling twelve monthly files into one yearly file, on demand.
A partial year is left alone: a yearly file built from ten months looks complete but is not."""

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import config
from process.api_combine_monthly import MonthlyCombiner

GROUP, SITE, STREAM = "FSH", "FSRIVER", "roompicks"
YEAR = config.this_year.year - 1


def _name(month: int, year: int = YEAR) -> str:
    return f"{SITE}_{STREAM}_{year}-{month:02d}-01.parquet"


def _yearly(year: int = YEAR) -> str:
    return f"{SITE}_{STREAM}_{year}.parquet"


def _parquet(rows: int) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.table({"data.Reference": [f"IB{i}" for i in range(rows)]}), buffer)
    return buffer.getvalue()


class FakeSP:
    """Stands in for the file store, recording the order operations happen in."""

    def __init__(self, names):
        self.blobs = {n: _parquet(i + 1) for i, n in enumerate(names)}
        self.events = []          # ("move"|"upload", name)
        self.uploaded = {}

    def _list_parquet_files(self, folder_path):
        return [{"name": n, "id": n} for n in self.blobs]

    def _get_file_bytes(self, item_id):
        return self.blobs[item_id]

    def move_file(self, source_path, dest_folder, new_name=None):
        self.events.append(("move", source_path.rsplit("/", 1)[1]))
        return {"id": "moved"}

    def upload_bytes(self, data, destination_path, file_name):
        self.events.append(("upload", file_name))
        self.uploaded[file_name] = data

    @property
    def moved(self):
        return [n for kind, n in self.events if kind == "move"]


def _combiner(sp, groups=((GROUP, SITE, 4),)):
    instance = object.__new__(MonthlyCombiner)
    instance.groups = list(groups)
    instance._reader = sp
    instance._uploader = sp
    return instance


# --- reading the folder ---

def test_months_are_grouped_by_year():
    files = [{"name": _name(m)} for m in (1, 2, 3)]
    found = MonthlyCombiner._months_by_year(files, SITE, STREAM)

    assert sorted(found[YEAR]) == [1, 2, 3]


def test_files_for_another_stream_or_site_are_ignored():
    files = [{"name": _name(1)},
             {"name": f"{SITE}_fintransactions_{YEAR}-02-01.parquet"},
             {"name": f"FSOLDTWN_{STREAM}_{YEAR}-03-01.parquet"},
             {"name": "something else.parquet"}]

    found = MonthlyCombiner._months_by_year(files, SITE, STREAM)

    assert found == {YEAR: {1: files[0]}}


# --- the twelve-file rule ---

def test_a_full_year_is_combined():
    sp = FakeSP([_name(m) for m in range(1, 13)])
    _combiner(sp).combine()

    assert list(sp.uploaded) == [_yearly()], "a whole year is named by the year alone"


def test_a_partial_year_is_left_completely_alone():
    """Eleven months must not become a yearly file that looks whole."""
    sp = FakeSP([_name(m) for m in range(1, 12)])
    _combiner(sp).combine()

    assert sp.events == []


def test_a_year_already_combined_is_left_alone():
    """The yearly name carries no month, so there is nothing for the combiner to match."""
    sp = FakeSP([_yearly()])
    _combiner(sp).combine()

    assert sp.events == []


def test_the_current_year_is_never_combined():
    """December would be rewritten by the next daily run and counted twice."""
    current = config.this_year.year
    sp = FakeSP([_name(m, current) for m in range(1, 13)])
    _combiner(sp).combine()

    assert sp.events == []


# --- what the combine actually does ---

def test_every_row_survives_the_combine():
    sp = FakeSP([_name(m) for m in range(1, 13)])
    _combiner(sp).combine()

    combined = pq.read_table(io.BytesIO(sp.uploaded[_yearly()]))
    assert combined.num_rows == sum(range(1, 13))   # 1 + 2 + ... + 12


def test_every_month_is_archived():
    """All twelve, January included - the yearly file no longer reuses its name."""
    sp = FakeSP([_name(m) for m in range(1, 13)])
    _combiner(sp).combine()

    assert sorted(sp.moved) == sorted(_name(m) for m in range(1, 13))


def test_the_archive_happens_before_the_upload():
    """Upload first and the folder briefly holds the year twice - silently doubled revenue.
    Archive first and it briefly holds less - obviously wrong, and recoverable from temp/."""
    sp = FakeSP([_name(m) for m in range(1, 13)])
    _combiner(sp).combine()

    kinds = [kind for kind, _ in sp.events]
    assert kinds.index("upload") == len(kinds) - 1


def test_the_files_are_archived_into_temp():
    sp = FakeSP([_name(m) for m in range(1, 13)])
    folders = []
    sp.move_file = lambda src, dest, new_name=None: folders.append(dest)
    _combiner(sp).combine()

    assert folders and all(f.endswith(f"/{GROUP}/{SITE}/temp") for f in folders)
