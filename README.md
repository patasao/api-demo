# Hotel Daily Operations Report (DOR) — API Pipeline and Dashboard Demo

Two parts that work together:

1. **A data pipeline** (`process/`) that pulls event logs from a hotel property management
   system (PMS) API, stores them as parquet, cleans them, and turns them into daily
   report tables.
2. **A Streamlit dashboard** (`dashboard/`) that reads those tables and shows a daily
   operations report: occupancy, room revenue, pickup, cancellations, forecasts and a
   weekly report for the general manager.

> **All data in this repository is made up.** The three hotels ("Fablestay Riverside",
> "Fablestay Old Town" and "Fablestay Beach Resort") are fictional. The PMS API is a
> local mock: its URL (`api.example-pms.test`) and API key are placeholders, and no
> request ever leaves your machine.

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The app opens at <http://localhost:8501>. There is no sign-in: every visitor is a demo
admin who can see every hotel and the Admin tab.

The report files the app reads are already in `demo_data/trans/`. To rebuild everything
from scratch, run the pipeline yourself:

```bash
python scripts/generate_demo_data.py   # 1. simulate the hotels and fill the mock API (~2 min)
python scripts/run_demo_pipeline.py    # 2. backfill + daily run: raw/ then trans/ (~6 min)
```

To deploy on Streamlit Community Cloud, point it at `dashboard/app.py`. No secrets are needed.

---

## The data pipeline

```
 Mock PMS API                 demo_data/raw/                    demo_data/trans/
 (services/mock_api.py)       one parquet per stream            report CSVs per hotel
┌──────────────────┐ extract ┌──────────────────┐ clean +      ┌──────────────────┐
│ LogUris: event   │────────►│ fintransactions  │ transform    │ actual forecast  │
│   logs, 1 blob   │  gzip   │ roompicks        │─────────────►│ availability     │──► dashboard
│   per day        │  NDJSON │ blockdays, ...   │  pandas      │ eod              │
│ BlobUris: state  │  → arrow│ statuscodes, ... │              │ reservation      │
│   snapshots      │         └──────────────────┘              └──────────────────┘
└──────────────────┘
```

| Stage | File | What it does |
|---|---|---|
| Extract | `process/api_extract_data.py` | Asks the API for this month's blob list, downloads the blobs in parallel, unzips them, reads the NDJSON with pyarrow under one planned schema, and writes one parquet file per stream and month |
| Backfill | `process/api_backfill_data.py` | One-off history pull: caches every blob on disk, then writes one parquet per closed year and one per month of the current year |
| Clean | `process/api_clean_data.py` | Reads only the rows and columns the transform needs, using parquet row filters |
| Transform | `process/api_transform_data.py` | Rebuilds what the hotel had "on the books" for every day, and writes the four report tables |
| Combine | `process/api_combine_monthly.py` | Folds a finished year's twelve monthly files into one |
| Run | `main.py` | The daily run: extract, then clean and transform one hotel at a time |

**Event streams.** `roompicks` (room bookings and every status change), `fintransactions`
(charges and payments), `blockdays` and `allotments` (group blocks), `maintenancewindows`
(rooms out of service), plus snapshots of `statuscodes` and `rooms`.

**Rules the transform applies:**

- **Business day = night audit.** An event belongs to the hotel's business day, which ends
  when the night audit runs (about 03:00). The audit time is found per night from the burst
  of automatic room charges it posts.
- **"On the books" history.** Each booking's state is spread over every day it was true,
  until its next change. This is what makes pickup and pace reports possible.
- **Actuals come from charges, forecasts from bookings.** Past nights use posted room
  revenue; future nights use the booking's rate.
- **Arrived or not.** Once a stay date has passed, only bookings that checked in still
  count.
- **Group blocks.** Rooms held for a group count until they are picked up, released or
  cancelled.
- **Failure is visible.** Every skipped stream, warning and error becomes a row in
  `demo_data/status/ETL_status.csv`, which the Admin tab shows.

The mock API (`services/mock_api.py`) is a `requests` transport adapter. It is mounted
on the pipeline's HTTP session, so the extract code makes the same calls it would make
to a real service: API-key check, `?from=` month windows, 404 for a stream a hotel does
not use, and `HEAD` for blob sizes.

---

## What the dashboard shows

| Tab | What it answers |
|---|---|
| **DOR Detail** | Today, month-to-date and year-to-date actuals against budget, from room statistics down to collections |
| **Variance** | A day-by-day grid for the selected month, then the same view by market segment |
| **Pickup** | Booking pace for the selected month: by segment, by month and by financial year, against budget and last year |
| **Market Segments** | Revenue, rooms sold and average rate on the books by day of week, this year against last year |
| **Cancellations** | Daily pickup and cancellations, and which stay dates they affected |
| **Reservations** | New bookings, cancellations, group blocks and top companies |
| **Forecaster** | A month-end projection built from rooms-sold and average-rate entries for each segment |
| **GMWeekly** | The general manager's weekly view: last 7 days, month to date and on the books |
| **GMEmail** | A ready-to-send weekly summary, with an Excel download |
| **Admin** | Who has access, and the status of the latest data pipeline run |

Header controls: hotel, as-of date, and two switches for service charge (SVC) and VAT.

---

## Project structure

```
api_demo/
├── main.py                    # Daily pipeline run
├── config.py                  # Folders, hotels, fake API settings, the demo's fixed date
├── process/                   # Extract, backfill, clean, transform, combine
├── services/
│   ├── mock_api.py            # The fake PMS API, served from demo_data/mock_api/
│   ├── local_storage.py       # File storage under demo_data/
│   ├── etl_status.py          # Pipeline run log (Admin tab)
│   ├── logger.py              # Tagged logging, one file per run in log/
│   └── memory.py              # Memory use per step
├── dashboard/
│   ├── app.py                 # Entry point and tab registry
│   ├── core/                  # Pure calculation rules (no Streamlit)
│   ├── data/                  # loader.py reads demo_data/; frames.py shapes the tables
│   ├── tabs/                  # One module per tab
│   └── ui/                    # Filters, tab strip, HTML tables, theme, logo
├── scripts/
│   ├── generate_demo_data.py  # Simulates the hotels; writes reference CSVs and API events
│   ├── mock_events.py         # Shapes the simulation into API event records
│   ├── run_demo_pipeline.py   # Backfill + daily run against the mock API
│   └── build_gm_template.py   # Rebuilds the GMEmail Excel template
└── tests/                     # pytest: pipeline (tests/, tests/transform/) and dashboard
```

---

## The demo data

```
demo_data/
├── mock_api/          # What the fake API serves: gzipped NDJSON, one file per stream and day
│                      #   (not committed; generate_demo_data.py rebuilds it)
├── raw/FSH/<hotel>/<stream>/   # Parquet written by the extract and backfill
├── trans/FSH/<hotel>/ # Report CSVs written by the transform
├── config/            # Hotel list, market-segment map, revenue-code map, VAT, SVC, access list
├── budget/            # Monthly and daily budgets for every hotel
├── dashboard_input/   # all_inputs.csv: forecasts typed into the app (starts empty)
└── status/            # Pipeline run log and sign-in log for the Admin tab
```

| Report file | One row per |
|---|---|
| `<hotel> actual forecast <year>.csv` | Snapshot date × stay date × segment × rate plan: rooms and revenue on the books |
| `<hotel> availability <year>.csv` | Stay date: rooms sold, complimentary, house use, out of order, total rooms, guests |
| `<hotel> eod <year>.csv` | Day × revenue or payment code: net, tax and gross ("end of day") |
| `<hotel> reservation <year>.csv` | Room booking or group block, in its latest state |

**How it is made.** The generator simulates bookings for each hotel from a seasonal,
day-of-week demand model. Each booking gets a lead time, a length of stay, a segment
and a rate. Some are cancelled, some never arrive, and groups hold blocks of rooms
before their rooming list arrives. Every change becomes an API event, and the night
audit posts a room charge for every occupied room. Budgets come from the demand model,
not from the bookings, so the variances look realistic.

Old Town takes no group business, so it has no block streams: the pipeline logs those as
SKIPPED rather than failing.

The demo's "today" is fixed at **9 December 2026** in `config.py`, so the app still works
long after the data was made. The seed is fixed, so the same commands always produce the
same files.

**Saving.** The DOR Detail (advance deposit), GMEmail (forecast entries) and Admin (access
list) tabs can save changes. In the demo these go to the CSV files in `demo_data/`. On
Streamlit Community Cloud they last until the app restarts.

---

## Key rules (dashboard)

- **Occupancy** counts sellable rooms only: `rooms sold / (total rooms − rooms held out for maintenance)`.
  Complimentary and house-use rooms are left out of the top line.
- **Actual or forecast.** A row is an actual when its snapshot date is on or after the
  stay date. Otherwise it is on the books for the future.
- **Same time last year** shifts the snapshot date and the stay dates back one year together.
- **Service charge** (Beach Resort only) is a per-line rate. The SVC switch adds it to
  revenue on every tab except DOR Detail, which always applies it line by line.
- **VAT** comes from the hotel's country. It is charged on revenue plus service charge.
- **A missing budget line shows blank, not zero**, so "no budget set" stays visible.

---

## Tests

```bash
python -m pytest tests -q
```

About 2,350 tests. The pipeline tests cover the API retry and timeout rules, schema
planning, the backfill cache, the audit-close detection, the "on the books" history,
group blocks and the reservation report. `tests/dashboard_tests/test_demo_app.py` runs
the whole app headless against `demo_data/`, opening every tab and every hotel.
