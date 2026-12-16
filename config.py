"""Demo settings: where the CSV data lives, which hotels exist, and the demo's date."""

from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent

## ======================= Path =======================
DATA_DIR = ROOT / "demo_data"

paths = {
    'raw_dir'    : str(DATA_DIR / "raw"),       # parquet the extract writes, one folder per stream
    'trans_dir'  : str(DATA_DIR / "trans"),     # report CSVs the transform writes
    'config_dir' : str(DATA_DIR / "config"),
    'budget_dir' : str(DATA_DIR / "budget"),
    'input_dir'  : str(DATA_DIR / "dashboard_input"),
    'status_dir' : str(DATA_DIR / "status"),
    'mock_api_dir': str(DATA_DIR / "mock_api"), # event files the mock API serves
}

## ======================= Hotels =======================
# (group_id, site_id, fiscal_year_start_month). All three hotels are fictional.
sites = [
    ("FSH", "FSRIVER", 4),
    ("FSH", "FSOLDTWN", 4),
    ("FSH", "FSBEACH", 1),
]

## ======================= PMS API =======================
# A fake API. services/mock_api.py answers these URLs from demo_data/mock_api/,
# so no request ever leaves the machine.
pms = {
    'base_url': "https://api.example-pms.test/v1",
    'blob_url': "https://blobs.example-pms.test",
    'use_mock': True,
    # One key per group, as the real API issues them. These are placeholders.
    'api_keys': {
        "FSH": "demo-key-0000-not-a-real-secret",
    },
    'url_compo': {
        # Snapshot: the current state, with no history.
        'BlobUris': [
            'statuscodes',
            'rooms',
            'blockdayuploads',
            'allotmentsnapshot',
        ],
        # Event log: one file per day, read from a month start onward.
        'LogUris': [
            'fintransactions',
            'maintenancewindows',
            'roompicks',
            'blockdays',
            'allotments',
        ],
    },
    'sites': sites,
}

## ======================= dates =======================
# Frozen to the day after the demo data ends, so the demo still works next year.
DEMO_TODAY = datetime(2026, 12, 9)

today_date = DEMO_TODAY
as_of_date = today_date - timedelta(days=1)
this_month = as_of_date.replace(day=1)
this_year = this_month.replace(month=1)

dates = {
    'this_month_str' : this_month.strftime("%Y-%m-%d"),
    'this_year_str' : this_year.strftime("%Y-%m-%d"),
}

## ======================= dashboard access =======================
# Shown on the Admin tab's access notes; the demo has no sign-in.
access_contact = "demo.admin@example.com"
