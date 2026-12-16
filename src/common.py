"""Read, format, and validate B01 trajectory data and submissions."""

import csv
import json
import os
import sys
import tempfile
from array import array
from collections.abc import Iterable
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import Path
from threading import Lock

import numpy as np


PRINT_LOCK = Lock()
_CSV_FIELDS = ("航迹编号", "时间戳", "经度", "纬度", "高度", "速度")
_TRACK_FIELDS = ("ts_epoch", "lon", "lat", "alt", "spd")


def emit_line(text: str) -> None:
    """Write a complete line atomically under the shared stdout lock."""
    with PRINT_LOCK:
        print(text, flush=True)


def read_jsonl(path: Path | str) -> list[dict]:
    """Read JSON objects with unique nonblank sample IDs, accepting a UTF-8 BOM."""
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            sample_id = record.get("样本编号") if isinstance(record, dict) else None
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError(f"{path}:{line_number}: 样本编号 must be a non-empty string")
            if sample_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate 样本编号 {sample_id!r}")
            seen.add(sample_id)
            records.append(record)
    return records


def write_jsonl(path: Path | str, records: Iterable[dict]) -> None:
    """Atomically replace a JSONL file with compact UTF-8 records and LF newlines."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
                output.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def get_query_text(record: dict) -> str:
    """Return the text of a retrieval or trajectory-understanding question."""
    return record["文本查询"] if "文本查询" in record else record["文本指令"]


def get_polygon_coords(region: dict) -> list[list[float]]:
    """Return longitude/latitude vertices from either B01 region schema."""
    return region["坐标"] if "坐标" in region else region["边界"]


def parse_iso_utc(ts_str: str) -> float:
    """Convert an ISO-8601 timestamp to POSIX seconds, treating naive input as UTC."""
    stamp = datetime.fromisoformat(ts_str)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.timestamp()


def format_utc_cn(epoch_sec: float, include_day: bool = False) -> str:
    """Format UTC time to tenths of a second, carrying rounding across midnight."""
    second, tenth = divmod(round(epoch_sec * 10), 10)
    stamp = datetime.fromtimestamp(second, UTC)
    day = f"{stamp.day}日" if include_day else ""
    fraction = f".{tenth}" if tenth else ""
    return f"{day}{stamp.hour:02d}时{stamp.minute:02d}分{stamp.second}{fraction}秒"


def format_duration_cn(seconds: float) -> str:
    """Format seconds to one decimal place, omitting a zero fractional digit."""
    rounded = round(seconds, 1)
    return f"{rounded:.1f}".removesuffix(".0") + "秒" if rounded else "0秒"


def _load_tracks(csv_path: Path, encoding: str) -> dict[str, dict]:
    """Accumulate CSV rows directly into unboxed float64-compatible buffers."""
    buffers = {}
    nan = np.nan
    with csv_path.open(encoding=encoding, newline="") as source:
        rows = csv.reader(source)
        header = next(rows, [])
        if any(name not in header for name in _CSV_FIELDS):
            raise ValueError(f"{csv_path}: expected CSV columns {', '.join(_CSV_FIELDS)}")
        select_fields = itemgetter(*(header.index(name) for name in _CSV_FIELDS))
        previous_id = None
        for row in rows:
            if not row:
                continue
            track_id, timestamp, lon, lat, alt, spd = select_fields(row)
            if track_id != previous_id:
                if track_id not in buffers:
                    buffers[track_id] = tuple(array("d") for _ in _TRACK_FIELDS)
                ts_values, lon_values, lat_values, alt_values, spd_values = buffers[track_id]
                previous_id = track_id
            ts_values.append(parse_iso_utc(timestamp))
            lon_values.append(float(lon))
            lat_values.append(float(lat))
            alt_values.append(float(alt) if alt.strip() else nan)
            spd_values.append(float(spd) if spd.strip() else nan)
    return {
        track_id: dict(zip(_TRACK_FIELDS, (np.asarray(column, dtype=np.float64) for column in columns)))
        for track_id, columns in buffers.items()
    }


def load_tracks_csv(csv_path: Path | str) -> dict[str, dict]:
    """Stream UTF-8(-BOM) or GB18030 tracks, preserving missing altitude and speed."""
    path = Path(csv_path)
    try:
        return _load_tracks(path, "utf-8-sig")
    except UnicodeDecodeError:
        return _load_tracks(path, "gb18030")


def _validate_retrieval(sample_id: str, result: object, top_k: int, valid_track_ids: set[str]) -> list[str]:
    """Check a retrieval result's length, ranks, and unique known track IDs."""
    if not isinstance(result, list):
        return [f"{sample_id}: 结果 must be a retrieval list"]
    errors = []
    if len(result) != top_k:
        errors.append(f"{sample_id}: expected top_k={top_k}, got {len(result)} results")
    seen = set()
    for rank, item in enumerate(result, 1):
        if not isinstance(item, dict):
            errors.append(f"{sample_id}: result {rank} must be an object")
            continue
        if type(item.get("序号")) is not int or item["序号"] != rank:
            errors.append(f"{sample_id}: result {rank} must have 序号 {rank}")
        track_id = item.get("航迹编号")
        if not isinstance(track_id, str) or track_id not in valid_track_ids:
            errors.append(f"{sample_id}: result {rank} has invalid 航迹编号 {track_id!r}")
        elif track_id in seen:
            errors.append(f"{sample_id}: duplicate 航迹编号 {track_id!r}")
        else:
            seen.add(track_id)
    return errors


def validate_submission(
    records: list[dict], expected_task1_ids: list[str],
    expected_task2_topk: dict[str, int], valid_track_ids: set[str],
) -> list[str]:
    """Return deterministic validation errors for the combined B01 submission."""
    task1_ids = set(expected_task1_ids)
    expected = task1_ids | expected_task2_topk.keys()
    errors = []
    if len(task1_ids) != len(expected_task1_ids):
        errors.append("duplicate expected Task 1 样本编号")
    if task1_ids.intersection(expected_task2_topk):
        errors.append("样本编号 cannot be shared by Task 1 and Task 2")
    seen = set()
    for row, record in enumerate(records, 1):
        sample_id = record.get("样本编号") if isinstance(record, dict) else None
        if not isinstance(sample_id, str) or not sample_id.strip():
            errors.append(f"line {row}: 样本编号 must be a non-empty string")
            continue
        if sample_id in seen:
            errors.append(f"line {row}: duplicate 样本编号 {sample_id!r}")
        seen.add(sample_id)
        result = record.get("结果")
        if sample_id in task1_ids:
            if not isinstance(result, str) or result not in {"A", "B", "C", "D"}:
                errors.append(f"{sample_id}: 结果 must be one of A/B/C/D")
        elif sample_id in expected_task2_topk:
            errors.extend(_validate_retrieval(sample_id, result, expected_task2_topk[sample_id], valid_track_ids))
        else:
            errors.append(f"line {row}: unexpected 样本编号 {sample_id!r}")
    errors.extend(f"missing 样本编号 {sample_id!r}" for sample_id in sorted(expected - seen))
    return errors
