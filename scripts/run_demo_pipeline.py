"""Runs the whole pipeline against the mock API: backfill the history, then the daily run.
Run after generate_demo_data.py. Fills demo_data/raw and demo_data/trans."""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import main as daily  # noqa: E402
from process.api_backfill_data import PMSBackfill  # noqa: E402
from services import etl_status  # noqa: E402

# Last year too, so the dashboard can compare with the same time last year.
YEARS = [config.this_year.year - 1, config.this_year.year]


def run() -> None:
    for folder in (config.paths['raw_dir'], config.paths['trans_dir']):
        shutil.rmtree(folder, ignore_errors=True)

    # 1. Backfill: snapshots, then every daily event log since the history starts.
    etl_status.reset()
    backfill = PMSBackfill(cache_dir=ROOT / ".backfill_cache", work_dir=ROOT / ".backfill_work")
    backfill.backfill(hotel_info_only=True)
    backfill.backfill()
    etl_status.flush()
    for scratch in (".backfill_work", ".backfill_cache"):   # local copies, no longer needed
        shutil.rmtree(ROOT / scratch, ignore_errors=True)

    # 2. The daily run: this month's extract, then clean and transform.
    daily.main(years=YEARS)


if __name__ == "__main__":
    run()
