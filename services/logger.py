import contextvars
import functools
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from services import etl_status

_ROOT = Path(__file__).resolve().parents[1]
_LOG_DIR = _ROOT / 'log'
_RETENTION_DAYS = 14

_DATE_FMT = '%Y-%m-%d %H:%M:%S'
_CONSOLE_FMT = '%(asctime)s - %(levelname)s -%(tag)s %(message)s'
_FILE_FMT = '%(asctime)s - %(levelname)s - %(name)s -%(tag)s %(message)s'

_log_tags: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar('log_tags', default=())

_file_handler = None
_file_handler_lock = threading.Lock()

class _TagFilter(logging.Filter):
    """Render the active log_context() tags into %(tag)s for every record."""
    def filter(self, record: logging.LogRecord) -> bool:
        tags = _log_tags.get()
        record.tag = f" [{' | '.join(tags)}]" if tags else ""
        return True

@contextmanager
def log_context(*tags):
    """Tag every log emitted inside this block — nest site then event stream.
    Tags accumulate, so an inner block appends to the outer one."""
    token = _log_tags.set(_log_tags.get() + tuple(str(t) for t in tags if t))
    try:
        yield
    finally:
        _log_tags.reset(token)

def call_tagged(tag, fn, *args, **kwargs):
    """Call fn with one extra log tag, for per-event-stream work handed to an executor."""
    with log_context(tag):
        return fn(*args, **kwargs)

class ContextThreadPoolExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor that carries log_context() tags into its worker threads.
    Plain threads start with an empty context, which would drop the tags."""
    def submit(self, fn, /, *args, **kwargs):
        context = contextvars.copy_context()
        return super().submit(context.run, functools.partial(fn, *args, **kwargs))

def _entry_point() -> str:
    """The program being run, as a filename part. main.py -> "main"; running
    -m process.api_backfill_data puts that file in argv[0] -> "process-api_backfill_data"."""
    script = Path(sys.argv[0] or 'python').resolve()
    try:
        return '-'.join(script.relative_to(_ROOT).with_suffix('').parts)
    except ValueError:
        return script.stem or 'python'     # streamlit and other installed commands


def _under_pytest() -> bool:
    """Tests must never write to log/. They once buried a real run under 15,000 fixture lines."""
    return 'pytest' in sys.modules or 'PYTEST_CURRENT_TEST' in os.environ


def _prune_old_logs() -> None:
    """Per-run files never overwrite each other, so age them out instead."""
    cutoff = time.time() - _RETENTION_DAYS * 86400
    for path in _LOG_DIR.glob('*-log-*.txt'):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass                            # locked by another run, or already gone


def _shared_file_handler():
    """One file per run, named for the program that started it and shared by every logger
    in the process, so a run's timeline stays in one place. None under pytest."""
    global _file_handler
    if _under_pytest():
        return None
    with _file_handler_lock:
        if _file_handler is None:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            _prune_old_logs()
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = _LOG_DIR / f'{_entry_point()}-log-{stamp}.txt'
            # delay=True: a run that logs nothing leaves no empty file behind.
            handler = logging.FileHandler(path, encoding='utf-8', delay=True)
            handler.setFormatter(logging.Formatter(fmt=_FILE_FMT, datefmt=_DATE_FMT))
            handler.addFilter(_TagFilter())
            _file_handler = handler
    return _file_handler

def get_logger(name: str) -> logging.Logger:
    """Log to the console and to log/{entry point}-log-{datetime}.txt, kept 14 days.
    The log dir is resolved from this file, so it does not follow the working dir."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(fmt=_CONSOLE_FMT, datefmt=_DATE_FMT))
        console.addFilter(_TagFilter())
        logger.addHandler(console)
        file_handler = _shared_file_handler()
        if file_handler is not None:
            logger.addHandler(file_handler)
        logger.addHandler(etl_status.StatusHandler())
        logger.propagate = False
    return logger
