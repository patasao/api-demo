"""A fake PMS API that answers from files in demo_data/mock_api/, with no network.
Mounted on a requests session, so the extract code sends real-looking HTTP calls."""

import json
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
from requests.adapters import BaseAdapter

import config

# Store layout: <group>/<site>/<stream>/YYYY/MM/DD.json.gz for event logs,
# and <group>/<site>/snapshots/<stream>.json.gz for current-state snapshots.
SNAPSHOT_FOLDER = "snapshots"


def store_root() -> Path:
    return Path(config.paths['mock_api_dir'])


def log_path(group_id: str, site_id: str, stream: str, day: date) -> Path:
    return store_root() / group_id / site_id / stream / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}.json.gz"


def snapshot_path(group_id: str, site_id: str, stream: str) -> Path:
    return store_root() / group_id / site_id / SNAPSHOT_FOLDER / f"{stream}.json.gz"


class MockPMSAdapter(BaseAdapter):
    """Serves the two index endpoints and the blob files behind them."""

    def __init__(self, today: date | None = None):
        super().__init__()
        # Blobs dated after "today" do not exist yet, as on the real service.
        self.today = today or config.today_date.date()

    # ── Response helpers ─────────────────────────────────────────────────
    @staticmethod
    def _response(request, status: int, body: bytes = b"", content_type="application/json"):
        response = requests.Response()
        response.status_code = status
        response._content = body if request.method != "HEAD" else b""
        response.headers["Content-Type"] = content_type
        response.headers["Content-Length"] = str(len(body))
        response.url = request.url
        response.request = request
        response.reason = {200: "OK", 401: "Unauthorized", 404: "Not Found"}.get(status, "")
        return response

    def _json(self, request, payload: dict):
        return self._response(request, 200, json.dumps(payload).encode("utf-8"))

    def _not_found(self, request):
        return self._response(request, 404, b'{"error": "not found"}')

    # ── Routing ──────────────────────────────────────────────────────────
    def send(self, request, **kwargs):
        url = urlsplit(request.url)
        base = urlsplit(config.pms['base_url'])
        parts = [p for p in url.path.split("/") if p]

        if url.netloc == base.netloc:
            # /v1/<endpoint>/<stream>/<group>/<site>
            parts = parts[len([p for p in base.path.split("/") if p]):]
            if len(parts) != 4:
                return self._not_found(request)
            endpoint, stream, group_id, site_id = parts
            if request.headers.get("x-api-key") != config.pms['api_keys'].get(group_id):
                return self._response(request, 401, b'{"error": "invalid api key"}')
            if endpoint == "LogUris":
                start = parse_qs(url.query).get("from", [None])[0]
                return self._log_index(request, stream, group_id, site_id, start)
            if endpoint == "BlobUris":
                return self._snapshot_index(request, stream, group_id, site_id)
            return self._not_found(request)

        if url.netloc == urlsplit(config.pms['blob_url']).netloc:
            return self._blob(request, parts)
        return self._not_found(request)

    def _blob_url(self, *parts) -> str:
        # The signature mimics a storage token; the backfill cache ignores the query string.
        return f"{config.pms['blob_url']}/{'/'.join(parts)}?sig=demo"

    def _log_index(self, request, stream, group_id, site_id, start):
        """One blob URL per day from ?from= to today. 404 when there is none."""
        folder = store_root() / group_id / site_id / stream
        try:
            first = date.fromisoformat(start) if start else date.min
        except ValueError:
            return self._response(request, 400, b'{"error": "bad from date"}')
        days = []
        for f in folder.glob("*/*/*.json.gz"):
            day = date(int(f.parent.parent.name), int(f.parent.name), int(f.name[:2]))
            if first <= day <= self.today:
                days.append(day)
        if not days:
            return self._not_found(request)
        urls = [self._blob_url(group_id, site_id, stream, f"{d:%Y}", f"{d:%m}", f"{d:%d}", "log.json.gz")
                for d in sorted(days)]
        return self._json(request, {"eventLogs": urls})

    def _snapshot_index(self, request, stream, group_id, site_id):
        if not snapshot_path(group_id, site_id, stream).is_file():
            return self._not_found(request)
        url = self._blob_url(group_id, site_id, SNAPSHOT_FOLDER, f"{stream}.json.gz")
        return self._json(request, {"snapshot": url})

    def _blob(self, request, parts):
        """Gzipped NDJSON, exactly as stored."""
        if len(parts) == 7:      # group/site/stream/YYYY/MM/DD/log.json.gz
            group_id, site_id, stream, y, m, d, _ = parts
            path = log_path(group_id, site_id, stream, date(int(y), int(m), int(d)))
        elif len(parts) == 4 and parts[2] == SNAPSHOT_FOLDER:
            path = store_root() / parts[0] / parts[1] / SNAPSHOT_FOLDER / parts[3]
        else:
            return self._not_found(request)
        if not path.is_file():
            return self._not_found(request)
        return self._response(request, 200, path.read_bytes(), "application/gzip")

    def close(self):
        pass


def mount(session: requests.Session) -> requests.Session:
    """Route the fake API hosts to the mock. Longer prefixes win over the real adapters."""
    adapter = MockPMSAdapter()
    for url in (config.pms['base_url'], config.pms['blob_url']):
        parts = urlsplit(url)
        session.mount(f"{parts.scheme}://{parts.netloc}", adapter)
    return session
