"""Every ETL outcome as one row, so a skipped hotel is visible instead of silent.
The buffer lives in memory during a run; main.py flushes it to demo_data/status at the end."""

import contextvars
import logging
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from io import StringIO

import pandas as pd

COLUMNS = ["run_id", "run_at", "step", "group_id", "site_id", "stream", "status", "message"]
FIELDS = ("step", "group_id", "site_id", "stream")

OK, SKIPPED, WARNING, ERROR = "OK", "SKIPPED", "WARNING", "ERROR"

# A missing required stream means revenue would read zero on the dashboard, so it
# must fail loudly. A missing optional one just means the property does not use it.
REQUIRED_STREAMS = frozenset({"fintransactions", "statuscodes", "roompicks", "rooms"})
OPTIONAL_STREAMS = frozenset({"allotments", "allotmentsnapshot", "blockdays", "blockdayuploads",
                              "maintenancewindows", "siteinformations"})

RETENTION_DAYS = 30
FILE_NAME = "ETL_status.csv"

MAX_MESSAGE = 500   # a traceback pasted whole is unreadable in the Admin table
MAX_BUFFER = 50_000 # the Streamlit process never flushes, so the buffer must not grow forever

_scope: contextvars.ContextVar[dict] = contextvars.ContextVar("etl_scope", default={})
_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar("etl_status_suppressed", default=False)
_buffer: list = []
_lock = threading.Lock()
_run_id = None


class MissingStreamError(Exception):
    """A required event stream has no files at all, so the hotel cannot be transformed."""

    def __init__(self, group_id: str, site_id: str, stream: str):
        self.group_id, self.site_id, self.stream = group_id, site_id, stream
        super().__init__(f"{group_id}/{site_id}: required stream '{stream}' has no data")


@contextmanager
def status_scope(**fields):
    """Tag every status row raised inside this block. Nests; inner fields win, None is ignored."""
    merged = {**_scope.get(), **{k: v for k, v in fields.items() if v is not None}}
    token = _scope.set(merged)
    try:
        yield
    finally:
        _scope.reset(token)


def current_scope() -> dict:
    return dict(_scope.get())


def reset(now: datetime | None = None) -> str:
    """Empty the buffer and fix a new run_id. Called once at the top of a pipeline run."""
    global _run_id
    with _lock:
        _buffer.clear()
        _run_id = (now or datetime.now()).isoformat(timespec="seconds")
    return _run_id


def _ensure_run_id() -> str:
    """A run started outside main.py (a notebook, a test) still needs an id."""
    global _run_id
    with _lock:
        if _run_id is None:
            _run_id = datetime.now().isoformat(timespec="seconds")
        return _run_id


def record(status: str, message: str = "", **overrides) -> None:
    """Append one row from the active scope. OK and SKIPPED only - the handler owns WARNING and ERROR."""
    if _suppressed.get():
        return
    scope = {**_scope.get(), **{k: v for k, v in overrides.items() if v is not None}}
    row = {
        "run_id": _ensure_run_id(),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "status": str(status),
        "message": str(message)[:MAX_MESSAGE],
    }
    for field in FIELDS:
        row[field] = str(scope.get(field) or "")
    with _lock:
        _buffer.append(row)
        # Drop oldest first: a process that never flushes must not grow without bound.
        if len(_buffer) > MAX_BUFFER:
            del _buffer[:len(_buffer) - MAX_BUFFER]


def rows() -> list:
    with _lock:
        return list(_buffer)


def to_frame(rows_: list) -> pd.DataFrame:
    if not rows_:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})
    return pd.DataFrame(rows_).reindex(columns=COLUMNS).fillna("")


class StatusHandler(logging.Handler):
    """Turns any WARNING or ERROR into a status row, tagged with the active scope."""

    def __init__(self):
        super().__init__(level=logging.WARNING)

    def emit(self, log_record: logging.LogRecord) -> None:
        # A failure here must never take the pipeline down, so swallow everything.
        try:
            status = ERROR if log_record.levelno >= logging.ERROR else WARNING
            record(status, log_record.getMessage())
        except Exception:
            pass


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Force any frame onto the exact columns, as strings, so concat cannot reorder them.
    Shared with the dashboard loader, which reads the same file back."""
    if frame is None or frame.empty:
        return to_frame([])
    out = frame.drop(columns=[c for c in ("source_file",) if c in frame]).copy()
    for column in COLUMNS:
        if column not in out:
            out[column] = ""
    return out[COLUMNS].fillna("").astype(str)


def _drop_expired(frame: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Keep the retention window. An unparseable stamp is kept, not silently deleted."""
    if frame.empty:
        return frame
    stamps = pd.to_datetime(frame["run_at"], errors="coerce", format="mixed")
    cutoff = pd.Timestamp(now - timedelta(days=RETENTION_DAYS))
    return frame[stamps.isna() | (stamps >= cutoff)].reset_index(drop=True)


@contextmanager
def _suppress_own_logging():
    """Stop flush()'s own file I/O from re-seeding the buffer it just cleared.
    A ContextVar, not a plain flag, so it survives into ContextThreadPoolExecutor workers."""
    token = _suppressed.set(True)
    try:
        yield
    finally:
        _suppressed.reset(token)


def flush(reader=None, writer=None, now: datetime | None = None) -> bool:
    """Merge the buffer into demo_data/status/ETL_status.csv. Returns False on failure, never raises."""
    # Imported here, not at module level: local_storage imports logger, which imports this module.
    import config
    from services.local_storage import LocalStore

    with _lock:
        pending = list(_buffer)
        _buffer.clear()
    if not pending:
        return True

    try:
        with _suppress_own_logging():
            reader = reader or LocalStore()
            writer = writer or LocalStore()

            folder = config.paths['status_dir']
            try:
                existing = reader.read_csv(f"{folder}/{FILE_NAME}")
            except Exception:
                existing = pd.DataFrame()

            combined = pd.concat([normalise(existing), to_frame(pending)], ignore_index=True)
            combined = _drop_expired(combined, now or datetime.now())

            buffer = StringIO()
            combined.to_csv(buffer, index=False, encoding="utf-8")
            writer.upload_bytes(buffer.getvalue().encode("utf-8"), folder, FILE_NAME)
        return True
    except Exception as exc:
        # Not logger.error: the handler would append to a buffer nobody will flush.
        print(f"ETL status flush failed: {exc}", file=sys.stderr)
        return False
