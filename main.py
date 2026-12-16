# Import the three pipeline stages: extract from the API, clean, and transform.
from process.api_extract_data import PMSAPI
from process.api_clean_data import Clean
from process.api_transform_data import PMSTransform
# Import the logger factory, the ETL status recorder and the memory usage helper.
from services.logger import get_logger
from services import etl_status, memory
# config holds site lists and paths. argparse reads options. gc frees memory. sys sets the exit code.
import argparse
import config
import gc
import sys

# Create the logger for this file. Its log lines are tagged 'main'.
logger = get_logger('main')

# Sites held in memory at once. Raise this only once the peak-memory line shows headroom.
SITES_IN_FLIGHT = 1


# Clean and transform one site. site is a tuple: (group_id, site_id, ...).
def _process_site(site, years=None) -> str:
    """Clean one site, transform it, and let go. Returns 'ok', 'skipped' or 'failed'."""
    group_id, site_id = site[0], site[1]
    # Start with no cleaned data, so the finally block can always delete it.
    cleaned = None
    try:
        # Clean the raw data of this one site only. all() returns the cleaned data.
        cleaner = Clean([site])
        cleaned = cleaner.all()
        # Clean marks a site as skipped when required data is missing.
        if cleaner.skipped_sites:
            return "skipped"
        # Transform into report files: the current year, or the years asked for.
        ok = PMSTransform([site], current_year_only=True, years=years,
                          cleaned_df=cleaned).transform()
        return "ok" if ok else "failed"
    except Exception as exc:
        # One bad hotel costs that hotel, not the ones after it.
        with etl_status.status_scope(group_id=group_id, site_id=site_id):
            logger.error(f"Site failed: {exc}", exc_info=True)
        return "failed"
    # Always free the cleaned data, also after an error.
    finally:
        del cleaned
        gc.collect()


# Run the full ETL: extract all sites, then clean and transform one site at a time.
def main(years=None, skip_extract: bool = False):
    # Clear any status rows left from an earlier run.
    etl_status.reset()
    group_ids = config.pms['sites']

    try:
        logger.info("Starting ETL pipeline...")

        # Step 1: get this month's events from the PMS API and save them to demo_data/raw.
        if skip_extract:
            logger.info("Step 1/3: skipped - using the raw files already on disk")
        else:
            logger.info("Step 1/3: Extracting data from the PMS API...")
            PMSAPI(group_ids).extract()
            logger.info("✓ Data extraction completed")

        # Steps 2 and 3 run per site, so peak memory is one hotel rather than all of them.
        logger.info(f"Steps 2-3/3: Cleaning and transforming {len(group_ids)} site(s), "
                    f"{SITES_IN_FLIGHT} at a time...")
        skipped, failed = [], []
        for index, site in enumerate(group_ids, start=1):
            label = f"{site[0]}/{site[1]}"
            logger.info(f"── Site {index}/{len(group_ids)}: {label} ──")
            outcome = _process_site(site, years)
            # Per site, not just at the end: an out-of-memory kill never reaches the last line.
            logger.info(memory.usage(f"after site {index}/{len(group_ids)} {label}"))
            if outcome == "skipped":
                skipped.append(label)
            elif outcome == "failed":
                failed.append(label)

        peak = memory.peak_rss_mb()
        if peak:
            logger.info(f"Peak memory: {peak:.0f} MB — the ceiling for raising SITES_IN_FLIGHT.")

        if skipped:
            # info, not error: Clean already wrote an ERROR row per hotel.
            logger.info(f"Skipped {len(skipped)} site(s) with missing required data: {sorted(skipped)}")

        # One or more failed sites make the whole run fail with exit code 1.
        if failed:
            logger.error(f"✗ {len(failed)} site(s) failed: {sorted(failed)}")
            sys.exit(1)

        logger.info("✓ ETL pipeline completed successfully!")

    except SystemExit:
        raise
    except Exception as e:
        logger.error(f"✗ ETL pipeline failed: {str(e)}", exc_info=True)
        sys.exit(1)
    # Always write the collected status rows, whether the run passed or failed.
    finally:
        etl_status.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily run: extract, clean, transform.")
    parser.add_argument("--years", type=int, nargs="+",
                        help="years to transform (default: the current year only)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="transform the raw files already on disk")
    args = parser.parse_args()
    main(years=args.years, skip_extract=args.skip_extract)
