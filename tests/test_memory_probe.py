"""The runner died mid-roompicks with no traceback, which is what an OOM kill looks like.
These parsers turn /proc into the evidence line; they are pure so they test off Linux too."""

import os
import sys

import pytest

from services import memory


@pytest.fixture
def fake_proc(tmp_path, monkeypatch):
    """The runner's own code path, driven from files. Without this the Linux branch is
    never executed on a Windows laptop and a break would only show up in a live run."""
    statm = tmp_path / "statm"
    statm.write_text("2000 512 40 1 0 300 0")          # 512 resident pages
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 16384000 kB\nMemAvailable: 2048000 kB\n")

    monkeypatch.setattr(memory, "_ON_WINDOWS", False)
    monkeypatch.setattr(memory, "_STATM", statm)
    monkeypatch.setattr(memory, "_MEMINFO", meminfo)
    monkeypatch.setattr(os, "sysconf", lambda name: 1024 * 1024, raising=False)
    return tmp_path


def test_statm_second_field_is_resident_pages():
    # statm: size resident shared text lib data dirty, in pages
    assert memory._parse_statm("2000 512 40 1 0 300 0", page_size=1024 * 1024) == 512.0


def test_statm_survives_junk():
    assert memory._parse_statm("", page_size=4096) == 0.0
    assert memory._parse_statm("2000", page_size=4096) == 0.0


def test_the_linux_path_reports_real_numbers(fake_proc):
    """What the runner will print. 512 pages of 1 MB, and 2,048,000 kB available."""
    assert memory.rss_mb() == 512.0
    assert memory.available_mb() == 2000.0
    assert memory.usage("phase 2") == "mem [phase 2]: rss=512 MB, available=2000 MB"


def test_the_linux_path_has_no_commit_field(fake_proc):
    """rss is already honest on Linux, so the line stays two numbers wide."""
    assert memory.commit_mb() == 0.0
    assert "commit" not in memory.stats()


def test_a_missing_proc_reads_na_rather_than_crashing_the_etl(fake_proc, monkeypatch):
    """A kernel or container that hides /proc must cost a log line, never the run."""
    monkeypatch.setattr(memory, "_STATM", fake_proc / "gone")
    monkeypatch.setattr(memory, "_MEMINFO", fake_proc / "gone")

    assert memory.usage("phase 2") == "mem [phase 2]: rss=n/a, available=n/a"


def test_meminfo_reads_available_kb_as_mb():
    text = "MemTotal:       16384000 kB\nMemFree:          204800 kB\nMemAvailable:    2048000 kB\n"

    assert memory._parse_meminfo(text) == 2000.0


def test_meminfo_without_the_key_is_zero():
    """Older kernels omit MemAvailable. A missing number must not crash the ETL."""
    assert memory._parse_meminfo("MemTotal: 16384000 kB\n") == 0.0


def test_usage_is_one_line_and_never_raises():
    line = memory.usage("Phase 2 roompicks")

    assert "Phase 2 roompicks" in line
    assert "\n" not in line


def test_unreadable_values_print_as_na_not_zero():
    """0 MB resident would read as a real measurement. Windows and any /proc failure
    must say so instead, or the evidence line lies about the peak."""
    line = memory._format("somewhere", rss=0.0, available=0.0)

    assert "rss=n/a" in line and "available=n/a" in line


def test_real_values_print_as_whole_megabytes():
    assert memory._format("site", rss=1234.6, available=5678.4) == \
        "mem [site]: rss=1235 MB, available=5678 MB"


def test_stats_carries_no_label_for_callers_that_have_their_own():
    line = memory.stats()

    assert "mem [" not in line and "rss=" in line


# --- the probe has to work where the ETL is actually run: the runner and this laptop ---

@pytest.mark.skipif(sys.platform not in ("linux", "win32"), reason="no probe for this OS")
def test_this_platform_reports_real_numbers():
    """A dry run on Windows is how the memory question gets answered before the next
    workflow run. n/a here would make that local run worthless."""
    assert memory.rss_mb() > 1, "pytest alone holds more than a megabyte"
    assert memory.available_mb() > 1


@pytest.mark.skipif(sys.platform not in ("linux", "win32"), reason="no probe for this OS")
def test_peak_is_never_below_the_current_reading():
    assert memory.peak_rss_mb() >= memory.rss_mb() - 1


# --- commit: the number Windows does not shrink when the machine runs short ---

def test_commit_is_shown_when_the_os_reports_it():
    """Windows rss is the working set, which the OS trims under pressure - the local
    profile showed it falling while the frame was still growing. Commit does not lie."""
    assert memory._stats(rss=1535.0, available=3694.0, commit=9200.0) == \
        "rss=1535 MB, commit=9200 MB, available=3694 MB"


def test_commit_is_omitted_where_it_has_no_meaning():
    """On Linux rss is already the honest number; an extra n/a would be noise."""
    assert memory._stats(rss=8123.0, available=4321.0) == "rss=8123 MB, available=4321 MB"


@pytest.mark.skipif(sys.platform != "win32", reason="commit is a Windows counter")
def test_windows_commit_follows_a_real_allocation():
    """Not "commit >= rss": the working set counts shared DLL pages that private commit
    does not. What matters is that commit rises when a frame does."""
    import numpy as np

    before = memory.commit_mb()
    hog = np.zeros(25_000_000)          # 200 MB of float64
    grew = memory.commit_mb() - before
    del hog

    assert grew > 100, f"commit moved only {grew:.0f} MB for a 200 MB array"


@pytest.mark.skipif(sys.platform != "win32", reason="commit is a Windows counter")
def test_peak_commit_never_falls_below_current_commit():
    assert memory.peak_commit_mb() >= memory.commit_mb()
