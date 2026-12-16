"""Memory probe: an OOM kill takes the runner agent with it, so the numbers have to be
emitted as the run goes. Linux reads /proc, Windows asks the kernel through ctypes."""

import ctypes
import os
import sys
from pathlib import Path

_STATM = Path("/proc/self/statm")
_MEMINFO = Path("/proc/meminfo")
_MB = 1024 * 1024
_ON_WINDOWS = sys.platform == "win32"
_WIN_API = None


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _windows_api():
    """Bound lazily: importing WinDLL on the Linux runner would raise at import time.
    argtypes are not optional - a 64-bit handle defaults to int and the call fails."""
    global _WIN_API
    if _WIN_API is None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                               ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                                               ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        _WIN_API = (kernel32, psapi)
    return _WIN_API


def _windows_counters() -> _PROCESS_MEMORY_COUNTERS:
    kernel32, psapi = _windows_api()
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                      ctypes.byref(counters), counters.cb):
        raise OSError(f"GetProcessMemoryInfo failed: {ctypes.get_last_error()}")
    return counters


def _parse_statm(text: str, page_size: int) -> float:
    """Resident set size in MB from /proc/self/statm. Field 2 is resident pages."""
    parts = text.split()
    if len(parts) < 2:
        return 0.0
    try:
        return int(parts[1]) * page_size / (1024 * 1024)
    except ValueError:
        return 0.0


def _parse_meminfo(text: str) -> float:
    """MemAvailable in MB - what the whole machine can still hand out before the
    OOM killer wakes up. 0.0 when the kernel does not report it."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) / 1024      # the kernel reports kilobytes
                except ValueError:
                    return 0.0
    return 0.0


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except Exception:
        return ""


def rss_mb() -> float:
    """This process's resident memory, or 0.0 where the OS cannot report it."""
    try:
        if _ON_WINDOWS:
            return _windows_counters().WorkingSetSize / _MB
        return _parse_statm(_read(_STATM), os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 0.0


def available_mb() -> float:
    """Memory the machine can still give out, or 0.0 where the OS cannot report it."""
    try:
        if _ON_WINDOWS:
            kernel32, _ = _windows_api()
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return 0.0
            return status.ullAvailPhys / _MB
        return _parse_meminfo(_read(_MEMINFO))
    except Exception:
        return 0.0


def commit_mb() -> float:
    """Windows only: memory charged to this process, working set plus what was paged out.
    The working set falls when the machine runs short, which hides a frame still growing."""
    try:
        if _ON_WINDOWS:
            return _windows_counters().PagefileUsage / _MB
        return 0.0                  # Linux rss is already the honest number
    except Exception:
        return 0.0


def peak_commit_mb() -> float:
    """Windows only: high-water mark of commit. Peak working set is capped by the RAM
    the laptop happens to have, so this is the number a 16 GB runner has to fit."""
    try:
        if _ON_WINDOWS:
            return _windows_counters().PeakPagefileUsage / _MB
        return 0.0
    except Exception:
        return 0.0


def peak_rss_mb() -> float:
    """Highest resident memory this process ever reached, or 0.0 if unreportable."""
    try:
        if _ON_WINDOWS:
            return _windows_counters().PeakWorkingSetSize / _MB
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux: kilobytes
    except Exception:
        return 0.0


def _stats(rss: float, available: float, commit: float = 0.0) -> str:
    """0 MB is never a real reading, so print it as n/a rather than a false measurement.
    Commit is dropped entirely where the OS has no such counter."""
    fields = [("rss", rss)] + ([("commit", commit)] if commit else []) + [("available", available)]
    return ", ".join(f"{name}={round(value)} MB" if value else f"{name}=n/a"
                     for name, value in fields)


def _format(label: str, rss: float, available: float, commit: float = 0.0) -> str:
    return f"mem [{label}]: {_stats(rss, available, commit)}"


def stats() -> str:
    """Bare numbers, for callers that already have a label in their own log line."""
    return _stats(rss_mb(), available_mb(), commit_mb())


def usage(label: str) -> str:
    """One log line: how much this process holds, and how much the machine has left."""
    return _format(label, rss_mb(), available_mb(), commit_mb())
