"""One log file per run, named for the program that started it.

A shared pms_api.log mixed every process together, and pytest wrote into it too:
one afternoon buried a real run under 15,000 lines of fixture chatter."""

import logging
import time
from pathlib import Path

import pytest

from services import logger as log_mod

ROOT = Path(log_mod.__file__).resolve().parents[1]


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    """A throwaway log/ with the singleton reset, so each test builds its own handler."""
    monkeypatch.setattr(log_mod, "_LOG_DIR", tmp_path)
    monkeypatch.setattr(log_mod, "_file_handler", None)
    monkeypatch.setattr(log_mod, "_under_pytest", lambda: False)
    return tmp_path


def _files(log_dir):
    return sorted(p.name for p in log_dir.glob("*.txt"))


# --- naming the file after the entry point ---

@pytest.mark.parametrize("argv0, expected", [
    (ROOT / "main.py", "main"),
    (ROOT / "process" / "api_backfill_data.py", "process-api_backfill_data"),
    (ROOT / "process" / "api_combine_monthly.py", "process-api_combine_monthly"),
])
def test_the_slug_is_the_script_path_inside_the_repo(monkeypatch, argv0, expected):
    """python -m process.api_backfill_data puts that file in argv[0], so the slug reads
    like the module you typed."""
    monkeypatch.setattr(log_mod.sys, "argv", [str(argv0)])

    assert log_mod._entry_point() == expected


def test_a_script_outside_the_repo_falls_back_to_its_own_name(monkeypatch):
    """streamlit and other installed commands live in the venv, not the repo."""
    monkeypatch.setattr(log_mod.sys, "argv", ["/usr/local/bin/streamlit"])

    assert log_mod._entry_point() == "streamlit"


def test_an_empty_argv_still_produces_a_name(monkeypatch):
    monkeypatch.setattr(log_mod.sys, "argv", [""])

    assert log_mod._entry_point() == "python"


# --- the file itself ---

def test_the_file_is_named_slug_log_datetime(log_dir, monkeypatch):
    monkeypatch.setattr(log_mod.sys, "argv", [str(ROOT / "main.py")])

    log_mod._shared_file_handler().emit(
        logging.LogRecord("main", logging.INFO, "f", 1, "hello", None, None))

    assert len(_files(log_dir)) == 1
    name = _files(log_dir)[0]
    assert name.startswith("main-log-") and name.endswith(".txt")
    assert len(name) == len("main-log-20260831_150412.txt")


def test_every_logger_in_the_run_shares_one_file(log_dir, monkeypatch):
    """The whole point of one file per entry point: a storage 404 during transform
    has to sit next to the transform error, in order."""
    monkeypatch.setattr(log_mod.sys, "argv", [str(ROOT / "main.py")])

    first = log_mod._shared_file_handler()
    second = log_mod._shared_file_handler()

    assert first is second


def test_a_run_that_logs_nothing_leaves_no_file(log_dir, monkeypatch):
    """delay=True: an aborted run should not litter log/ with an empty file."""
    monkeypatch.setattr(log_mod.sys, "argv", [str(ROOT / "main.py")])

    log_mod._shared_file_handler()

    assert _files(log_dir) == []


# --- pytest must not write here ---

def test_pytest_gets_no_file_handler(tmp_path, monkeypatch):
    """The bug this replaces. _under_pytest is real here - only _LOG_DIR is redirected."""
    monkeypatch.setattr(log_mod, "_LOG_DIR", tmp_path)
    monkeypatch.setattr(log_mod, "_file_handler", None)

    assert log_mod._shared_file_handler() is None
    assert list(tmp_path.iterdir()) == []


def test_a_logger_built_under_pytest_has_no_file_handler():
    built = log_mod.get_logger("test_no_file_handler_please")

    assert not any(isinstance(h, logging.FileHandler) for h in built.handlers)
    assert any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in built.handlers), "the console handler is still attached"


# --- retention ---

def test_logs_older_than_the_window_are_deleted(log_dir):
    stale = log_dir / "main-log-20200101_000000.txt"
    stale.write_text("old")
    old = time.time() - (log_mod._RETENTION_DAYS + 1) * 86400
    import os
    os.utime(stale, (old, old))

    log_mod._prune_old_logs()

    assert not stale.exists()


def test_recent_logs_and_unrelated_files_are_kept(log_dir):
    fresh = log_dir / "main-log-20260831_150412.txt"
    fresh.write_text("new")
    other = log_dir / "notes.md"
    other.write_text("keep me")

    log_mod._prune_old_logs()

    assert fresh.exists() and other.exists()
