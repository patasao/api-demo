"""File storage on the local disk, under demo_data/.
Same calls as a cloud drive client, so the pipeline code does not change."""

import shutil
from concurrent.futures import as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from services.logger import ContextThreadPoolExecutor, get_logger

logger = get_logger(__name__)


def _with_count(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    """Carry how many parquet files backed this frame: 0 means "no folder", not "no rows"."""
    frame.attrs["file_count"] = count
    return frame


class LocalStore:
    """Reads and writes files in plain folders. A file's id is its full path."""
    READ_WORKERS = 5

    def __init__(self, root: str | Path | None = None):
        # Paths in the pipeline are already absolute, so the root is only a fallback.
        self.root = Path(root) if root else None
        self.access_token = "local"   # kept for callers that refresh a token

    def _path(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() or self.root is None else self.root / p

    @property
    def drive_id(self) -> str:
        return "local"

    # ── Read ──────────────────────────────────────────────────────────────
    def _list_parquet_files(self, folder_path: str) -> List[Dict]:
        folder = self._path(folder_path)
        if not folder.is_dir():
            return []
        return [{"name": f.name, "id": str(f)} for f in sorted(folder.glob("*.parquet"))]

    def _get_file_bytes(self, item_id: str) -> bytes:
        return Path(item_id).read_bytes()

    def file_bytes_by_path(self, path: str) -> Optional[bytes]:
        p = self._path(path)
        return p.read_bytes() if p.is_file() else None

    def read_csv(self, path: str) -> pd.DataFrame:
        """One CSV, or every CSV in a folder. A missing path gives an empty frame."""
        p = self._path(path)
        files = sorted(p.glob("*.csv")) if p.is_dir() else ([p] if p.is_file() else [])
        frames = []
        for f in files:
            try:
                frame = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue
            frame["source_file"] = f.name
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    @staticmethod
    def _present_columns(buffer: BytesIO, cols: Optional[List[str]]) -> Optional[List[str]]:
        """Only the requested columns this file has; pyarrow refuses a read of a missing one."""
        if cols is None:
            return None
        have = set(pq.read_schema(buffer).names)
        buffer.seek(0)
        return [c for c in cols if c in have]

    @staticmethod
    def _with_requested_columns(frame: pd.DataFrame, cols: Optional[List[str]],
                                absent: set) -> pd.DataFrame:
        """Fill a column some file lacked with "None", the text the extract writes for a null."""
        if not cols:
            return frame
        for column in absent:
            frame[column] = ("None" if column not in frame.columns
                             else frame[column].fillna("None"))
        return frame[list(cols)]

    def read_parquet(self, folder_path: str, rows: Optional[Any] = None,
                     cols: Optional[List[str]] = None) -> pd.DataFrame:
        """Every parquet file in a folder as one frame, filtered by `rows`, trimmed to `cols`."""
        files = self._list_parquet_files(folder_path)
        if not files:
            logger.info(f"No parquet files found at '{folder_path}'")
            return _with_count(pd.DataFrame(), 0)

        def _read_one(index: int, item: Dict):
            buffer = BytesIO(self._get_file_bytes(item["id"]))
            present = self._present_columns(buffer, cols)
            return index, pq.read_table(buffer, filters=rows, columns=present), \
                set(cols or ()) - set(present or ())

        tables, absent = [None] * len(files), set()
        with ContextThreadPoolExecutor(max_workers=self.READ_WORKERS) as executor:
            futures = {executor.submit(_read_one, i, f): f for i, f in enumerate(files)}
            for future in as_completed(futures):
                try:
                    index, table, missing = future.result()
                except Exception as e:
                    # A skipped file reads as a clean run on incomplete data, so fail instead.
                    name = futures[future]["name"]
                    raise RuntimeError(f"Failed to read {name} from '{folder_path}': {e}") from e
                tables[index] = table
                absent |= missing

        try:
            combined = pa.concat_tables(tables)
        except (pa.lib.ArrowInvalid, pa.lib.ArrowTypeError):
            logger.warning(f"Schema mismatch at '{folder_path}' — resolving.")
            combined = pa.concat_tables(tables, promote_options="permissive")

        frame = self._with_requested_columns(combined.to_pandas(), cols, absent)
        return _with_count(frame, len(files))

    # ── Write ─────────────────────────────────────────────────────────────
    def upload_bytes(self, data: bytes, destination_path: str, file_name: str) -> Dict[str, Any]:
        """Write bytes to destination/file_name. A file with the same name is replaced."""
        folder = self._path(destination_path)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / file_name
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)   # never leaves a half-written file behind
        return {"name": file_name, "id": str(target)}

    def upload_file(self, original_path: str, destination_path: str,
                    new_name: Optional[str] = None) -> Dict[str, Any]:
        source = Path(original_path)
        return self.upload_bytes(source.read_bytes(), destination_path, new_name or source.name)

    def move_file(self, source_path: str, dest_folder: str,
                  new_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Move one file. None when the source does not exist, as a cloud drive answers 404."""
        source = self._path(source_path)
        if not source.is_file():
            return None
        folder = self._path(dest_folder)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (new_name or source.name)
        shutil.move(str(source), str(target))
        return {"name": target.name, "id": str(target)}
