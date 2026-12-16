"""Generate a small, 100% synthetic Task 1 + Task 2 dataset for offline verification."""

from __future__ import annotations

import csv
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from common import write_jsonl
from synth_generator import _draw_domain, generate_track


def _to_track_json(tr, tid: str, start_dt: datetime) -> dict:
    pts = []
    for t, lo, la, al, sp in zip(tr.rel_t, tr.lon, tr.lat, tr.alt, tr.spd):
        pts.append({
            "时间戳": round(float(t), 2),
            "经度": round(float(lo), 6),
            "纬度": round(float(la), 6),
            "高度": round(float(al), 2) if np.isfinite(al) else None,
            "速度": round(float(sp), 2) if np.isfinite(sp) else None,
        })
    return {
        "航迹编号": tid,
        "起始时间": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "点位序列": pts,
    }


def build_demo(out_root: Path, n_tracks: int = 30, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    t1_dir = out_root / "task1"
    t2_dir = out_root / "task2"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)

    base_dt = datetime(2025, 5, 1, 8, 0, 0, tzinfo=UTC)
    tracks = [generate_track(rng, f"demo_trk_{i + 1:03d}", _draw_domain(rng)).cleaned() for i in range(n_tracks)]

    # Task 1: 4 synthetic segment questions + 2 synthetic region questions
    seg_qs = []
    for i in range(4):
        tr = tracks[i]
        dt = base_dt + timedelta(hours=i)
        seg_qs.append({
            "样本编号": f"demo_seg_{i + 1:03d}",
            "航迹数据": _to_track_json(tr, f"demo_trk_{i + 1:03d}", dt),
            "文本指令": (
                "请分析该航迹的高度层变化序列，选择最符合的一项：\n"
                "A. 爬升-巡航保持-下降\n"
                "B. 巡航保持-爬升-巡航保持\n"
                "C. 下降-巡航保持-爬升\n"
                "D. 阶梯型上升-巡航保持"
            ),
        })
    write_jsonl(t1_dir / "01_segment_questions.jsonl", seg_qs)

    reg_qs = []
    for i in range(2):
        tr = tracks[4 + i]
        lon_mid = float(np.median(tr.lon))
        lat_mid = float(np.median(tr.lat))
        poly = [
            [round(lon_mid - 0.05, 5), round(lat_mid - 0.05, 5)],
            [round(lon_mid + 0.05, 5), round(lat_mid - 0.05, 5)],
            [round(lon_mid + 0.05, 5), round(lat_mid + 0.05, 5)],
            [round(lon_mid - 0.05, 5), round(lat_mid + 0.05, 5)],
        ]
        reg_qs.append({
            "样本编号": f"demo_reg_{i + 1:03d}",
            "航迹数据": _to_track_json(tr, f"demo_trk_{5 + i:03d}", base_dt + timedelta(hours=4 + i)),
            "区域": [{"区域编号": "区域A", "类型": "多边形", "坐标": poly}],
            "文本指令": (
                "目标航迹是否进入过区域A？\n"
                "A. 是，目标进入过区域A\n"
                "B. 否，目标未进入区域A\n"
                "C. 目标仅在终点后进入区域A\n"
                "D. 航迹坐标完全缺失，无法判断"
            ),
        })
    write_jsonl(t1_dir / "02_region_questions.jsonl", reg_qs)

    # Task 2: synthetic track corpus CSV + 3 synthetic queries
    csv_path = t2_dir / "02_tracks.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["航迹编号", "时间戳", "经度", "纬度", "高度", "速度"])
        for idx, tr in enumerate(tracks):
            tid = f"demo_trk_{idx + 1:03d}"
            dt0 = base_dt + timedelta(minutes=15 * idx)
            for t, lo, la, al, sp in zip(tr.rel_t, tr.lon, tr.lat, tr.alt, tr.spd):
                ts = (dt0 + timedelta(seconds=float(t))).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"
                w.writerow([
                    tid, ts, f"{float(lo):.6f}", f"{float(la):.6f}",
                    "" if not np.isfinite(al) else f"{float(al):.2f}",
                    "" if not np.isfinite(sp) else f"{float(sp):.2f}",
                ])

    lon0 = float(np.median(tracks[0].lon))
    lat0 = float(np.median(tracks[0].lat))
    ret_qs = [
        {
            "样本编号": "demo_ret_001",
            "文本查询": "检索出现爬升随后进入巡航保持的目标航迹。",
            "top_k": 5,
        },
        {
            "样本编号": "demo_ret_002",
            "文本查询": "检索在上午出现盘旋绕飞或八字绕飞的目标航迹。",
            "top_k": 5,
        },
        {
            "样本编号": "demo_ret_003",
            "区域": [{
                "区域编号": "区域A",
                "类型": "多边形",
                "坐标": [
                    [round(lon0 - 0.1, 5), round(lat0 - 0.1, 5)],
                    [round(lon0 + 0.1, 5), round(lat0 - 0.1, 5)],
                    [round(lon0 + 0.1, 5), round(lat0 + 0.1, 5)],
                    [round(lon0 - 0.1, 5), round(lat0 + 0.1, 5)],
                ],
            }],
            "文本查询": "检索经过区域A且发生减速的目标航迹。",
            "top_k": 5,
        },
    ]
    write_jsonl(t2_dir / "01_retrieval_questions.jsonl", ret_qs)
    print(f"[DEMO] Built pure-synthetic dataset at {out_root} ({len(seg_qs)} seg, {len(reg_qs)} reg, {len(ret_qs)} ret, {n_tracks} tracks)")


if __name__ == "__main__":
    build_demo(Path(__file__).resolve().parent / "input")
