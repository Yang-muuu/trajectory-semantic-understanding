"""Three-stage cross-modal trajectory retrieval and semantic reranking for B01 Task 2."""

from __future__ import annotations

from collections import OrderedDict
from datetime import UTC, datetime
import heapq
import itertools
import json
import logging
import math
import time
import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterable
from threading import Lock

import numpy as np

if __package__:
    from .common import PRINT_LOCK as _PRINT_LOCK, emit_line, get_polygon_coords, get_query_text, load_tracks_csv
    from .geo_engine import TrackSpatialIndex, compute_polygon_intervals
    from .llm_client import batch_execute, call_llm_json, failure_kind
    from .neural_segmenter import compute_segment_kinematics
    from .task2_parser import BehaviorEventSpec, ParsedRetrievalQuery, parse_retrieval_query
    from .track_cleaner import CleanTrack, clean_track_from_arrays
else:
    from common import PRINT_LOCK as _PRINT_LOCK, emit_line, get_polygon_coords, get_query_text, load_tracks_csv
    from geo_engine import TrackSpatialIndex, compute_polygon_intervals
    from llm_client import batch_execute, call_llm_json, failure_kind
    from neural_segmenter import compute_segment_kinematics
    from task2_parser import BehaviorEventSpec, ParsedRetrievalQuery, parse_retrieval_query
    from track_cleaner import CleanTrack, clean_track_from_arrays


if TYPE_CHECKING:
    if __package__:
        from .neural_segmenter import TrajectorySegmenter
    else:
        from neural_segmenter import TrajectorySegmenter

_LOG = logging.getLogger(__name__)

# Universal UTC time-of-day core and soft half-open [lo, hi) windows calibrated to ISO-8601 UTC start hours.
_TOD_WINDOWS: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {
    "凌晨": ([(0.0, 5.0)], [(0.0, 5.5)]),
    "清晨": ([(5.0, 8.5)], [(4.5, 9.0)]),
    "早上": ([(5.0, 8.5)], [(4.5, 9.0)]),
    "上午": ([(7.0, 12.0)], [(6.0, 12.0)]),
    "中午": ([(11.5, 13.5)], [(11.0, 14.0)]),
    "下午": ([(13.5, 17.0)], [(13.0, 17.5)]),
    "傍晚": ([(16.5, 20.0)], [(16.0, 20.5)]),
    "黄昏": ([(16.5, 20.0)], [(16.0, 20.5)]),
    "晚上": ([(19.5, 24.001)], [(19.0, 24.001), (0.0, 5.0)]),
    "夜间": ([(19.5, 24.001)], [(19.0, 24.001), (0.0, 5.0)]),
    "深夜": ([(23.0, 24.001), (0.0, 4.5)], [(21.0, 24.001), (0.0, 5.0)]),
}

_MIN_RELATION_SCORE = 0.35
_SPEED_MODIFIERS = {"龟速", "低速", "高速"}
_RAMP_LABELS = {("alt", "爬升"), ("alt", "下降"), ("spd", "加速"), ("spd", "减速")}

_RERANK_SYSTEM_PROMPT = (
    "按查询相关性从高到低排序。先比较日期、时刻、区域、局部物理和时序条件，再比较动作、修饰词及边界候选。"
    "在同一约束组内主动提升证据更强者，重点复核前十边界。优先核心时段、实测修饰词与几何支持。"
    "阶梯看同向步数、纯度与平台；顿挫看大跳变、陡过渡和紧凑平台，大仰角兼看爬升率，跑道巡逻看平行折返与横向间距。"
    "缺测不作违反。相对时刻和偏移默认单位为分钟，标为秒的除外。"
    "证据相当时保留原顺序。仅返回含 ranked_indices 的单个JSON对象。禁止解释、航迹编号、重复或越界索引。"
)


def _hms_to_hour(hms: str) -> float:
    """Convert a validated UTC clock to fractional hours."""
    parts = hms.strip().split(":")
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    s = float(parts[2]) if len(parts) > 2 else 0.0
    return h + m / 60.0 + s / 3600.0


def _in_hour_ranges(hour: float, ranges: list[tuple[float, float]]) -> bool:
    """Check membership of half-open [lo, hi) UTC hour intervals."""
    return any(lo <= hour < hi for lo, hi in ranges)


def _smooth_range_score(val_min: float, val_max: float, req_min: float | None, req_max: float | None, scale: float) -> float:
    """Continuous compliance score in [0, 1] checking whether observed [val_min, val_max] fits [req_min, req_max]."""
    if req_min is None and req_max is None:
        return 1.0
    if not (math.isfinite(val_min) and math.isfinite(val_max)):
        return 0.5
    excess = 0.0
    if req_min is not None and val_min < req_min:
        excess += req_min - val_min
    if req_max is not None and val_max > req_max:
        excess += val_max - req_max
    if excess <= 0.0:
        return 1.0
    return float(math.exp(-excess / max(scale, 1.0)))


def _pointwise_range_score(values: np.ndarray, valid: np.ndarray, req_min: float | None, req_max: float | None, scale: float) -> float:
    """Return the soft score for valid readings inside an interval."""
    return _pointwise_range_evidence(values, valid, req_min, req_max, scale)[0]


def _pointwise_range_evidence(
    values: np.ndarray, valid: np.ndarray, req_min: float | None, req_max: float | None, scale: float,
) -> tuple[float, bool | None]:
    """Return the soft score and observed compliance, with None for missing readings."""
    if req_min is None and req_max is None:
        return 1.0, True
    obs = values[valid & np.isfinite(values)]
    if not obs.size:
        return 0.5, None
    ok = np.ones(obs.size, dtype=bool)
    viol = np.zeros(obs.size, dtype=np.float64)
    if req_min is not None:
        low = obs < req_min
        ok &= ~low
        viol = np.maximum(viol, np.where(low, req_min - obs, 0.0))
    if req_max is not None:
        high = obs > req_max
        ok &= ~high
        viol = np.maximum(viol, np.where(high, obs - req_max, 0.0))
    frac_ok = float(ok.mean())
    if frac_ok >= 1.0:
        return 1.0, True
    p95_viol = float(np.percentile(viol, 95))
    return float(0.6 * frac_ok + 0.4 * math.exp(-p95_viol / max(scale, 1.0))), frac_ok > 0.0


class TrackCorpusIndex:
    """Precomputed cleaned tracks, spatial bounds, and neural semantics for Task 2 corpus."""

    def __init__(
        self,
        tracks: list[CleanTrack],
        semantics: list[dict],
        spatial_index: TrackSpatialIndex,
    ):
        """Store aligned tracks, neural segments, date/hour arrays, and spatial index."""
        self.tracks = tracks
        self.semantics = semantics
        self.spatial_index = spatial_index
        self.track_ids = [t.track_id for t in tracks]
        self.valid_track_ids = set(self.track_ids)
        if len(self.track_ids) != len(self.valid_track_ids) or len(tracks) != len(semantics):
            raise ValueError("Track IDs must be unique and track semantics must be aligned")
        self.id_to_idx = {tid: i for i, tid in enumerate(self.track_ids)}

        self._polygon_cache = OrderedDict()
        self._cache_lock = Lock()
        n = len(tracks)
        self.start_date = [""] * n
        self.start_hour = np.full(n, np.nan, dtype=np.float64)
        self.cadence_s = np.zeros(n, dtype=np.float64)
        self.alt_p05 = np.full(n, np.nan, dtype=np.float64)
        self.alt_p95 = np.full(n, np.nan, dtype=np.float64)
        self.spd_p05 = np.full(n, np.nan, dtype=np.float64)
        self.spd_median = np.full(n, np.nan, dtype=np.float64)
        self.spd_p95 = np.full(n, np.nan, dtype=np.float64)
        self.date_to_indices: dict[str, list[int]] = {}

        for i, tr in enumerate(tracks):
            usable = tr.rel_t[~tr.pos_outlier]
            if usable.size > 1:
                self.cadence_s[i] = np.median(np.diff(usable))
            if not len(tr.rel_t) or not math.isfinite(tr.start_epoch):
                continue
            dt = datetime.fromtimestamp(tr.start_epoch, UTC)
            dstr = dt.strftime("%Y-%m-%d")
            self.start_date[i] = dstr
            self.start_hour[i] = dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0
            self.date_to_indices.setdefault(dstr, []).append(i)
            va = tr.alt[tr.alt_valid & ~tr.pos_outlier]
            vs = tr.spd[tr.spd_valid & ~tr.pos_outlier]
            if va.size:
                self.alt_p05[i], self.alt_p95[i] = np.percentile(va, [5, 95])
            if vs.size:
                self.spd_p05[i], self.spd_median[i], self.spd_p95[i] = np.percentile(vs, [5, 50, 95])

    @classmethod
    def from_csv(
        cls,
        csv_path: Path | str,
        segmenter: TrajectorySegmenter,
        *,
        batch_size: int = 64,
    ) -> "TrackCorpusIndex":
        """Load, clean, index, and batch-segment all tracks from 02_tracks.csv once."""
        raw_map = load_tracks_csv(csv_path)
        tracks = []
        while raw_map:
            tid, raw = raw_map.popitem()
            tracks.append(clean_track_from_arrays(tid, raw["ts_epoch"], raw["lon"], raw["lat"], raw["alt"], raw["spd"]))
        tracks.reverse()
        spatial = TrackSpatialIndex(tracks)
        sems = segmenter.segment_tracks_batch(tracks, batch_size=batch_size, keep_frame_probs=False)
        return cls(tracks, sems, spatial)

    def get_polygon_intervals_for_candidates(
        self,
        candidate_indices: Iterable[int],
        polygon_coords: list[list[float]],
    ) -> dict[int, list[tuple[float, float, bool]]]:
        """Compute exact polygon dwell intervals only for bbox-hitting tracks in candidate_indices."""
        key = tuple(map(tuple, polygon_coords))
        with self._cache_lock:
            if key not in self._polygon_cache:
                hits = set(map(int, self.spatial_index.query_polygon_candidates(polygon_coords)))
                self._polygon_cache[key] = (hits, {}, Lock())
                if len(self._polygon_cache) > 32:
                    self._polygon_cache.popitem(last=False)
            else:
                self._polygon_cache.move_to_end(key)
            hits, cached, lock = self._polygon_cache[key]
        out = {}
        with lock:
            for idx in candidate_indices:
                if idx not in hits:
                    out[idx] = []
                    continue
                if idx not in cached:
                    tr = self.tracks[idx]
                    cached[idx] = compute_polygon_intervals(tr.rel_t, tr.lon, tr.lat, polygon_coords, tr.pos_outlier)
                out[idx] = cached[idx]
        return out


_SURFACE_PHASES = {"起飞", "进近", "滑行", "地面停放"}
_GROUND_ONLY = {"地面停放", "滑行"}
_AIRBORNE_MANEUVERS = {"直线飞行", "八字绕飞", "跑道巡逻", "盘旋绕飞", "往返巡航", "其他复杂机动"}
_LOOP_SIBLING = {"八字绕飞": "跑道巡逻", "跑道巡逻": "八字绕飞"}


def _cross_regime(label, target):
    return ((label in _GROUND_ONLY and target in _AIRBORNE_MANEUVERS)
            or (target in _GROUND_ONLY and label in _AIRBORNE_MANEUVERS))


def _long_loop(event):
    return (event.canonical_label in _LOOP_SIBLING and not event.modifiers
            and (event.min_duration_s or 0.) >= 600.)


def _sources(sem, layer, label):
    """Keep each head and resolution independent when bridging neural fragments."""
    heads = (layer, "phase") if label in _SURFACE_PHASES else (layer,)
    for head in heads:
        key = head + "_segments"
        for source, records in (("neural", sem), ("window", sem.get("window_segments", {})),
                                ("physics", sem.get("physics_segments", {}))):
            segments = records.get(key, records.get(head, ()))
            if segments:
                yield source, segments


def _merged_matching_segments(sem: dict, event: BehaviorEventSpec) -> list[dict]:
    """Pool evidence without letting coarse heuristics override neural class separation."""
    label = event.canonical_label
    staircase = label.startswith("阶梯型")
    strong_physics = label in _SURFACE_PHASES or staircase or label == "八字绕飞"
    neural_cands = []
    physics_cands = []
    coarse = []
    siblings = []
    for source, segments in _sources(sem, event.layer, label):
        if not event.modifiers and (event.layer, label) in _RAMP_LABELS:
            altitude = event.layer == "alt"
            coarse.extend({**s, "source": source, "primary_match": False, "coarse_alt_ramp": altitude,
                           "match_weight": (.78 if altitude else .72) * s["confidence"]}
                          for s in segments if s["label"] in _STEP_COMPONENTS
                          and _STEP_COMPONENTS[s["label"]][0] == label and s["confidence"] >= (.62 if altitude else .78))
        if source == "physics":
            for s in segments:
                if s["label"] == label or (label == "直线飞行" and s["label"] == "巡航"):
                    physics_cands.append({**s, "label": label, "source": source})
        else:
            if _long_loop(event):
                siblings.extend({**s, "source": source} for s in segments
                                if s["label"] == _LOOP_SIBLING[label] and s["duration_s"] >= .75 * event.min_duration_s)
            for match in _neural_matches(segments, event, limit=None if source == "window" else 7):
                if source == "window":
                    conf = float(match.get("confidence", 0.0))
                    if conf < .45 or (conf < .50 and (
                            not match["primary_match"] or
                            (event.min_duration_s and match["duration_s"] + 30. < event.min_duration_s))):
                        continue
                match.setdefault("source", source)
                neural_cands.append(match)
    has_primary_neural = any(m["primary_match"] for m in neural_cands)
    candidates = list(neural_cands)
    neural_layer_segs = sem.get(event.layer + "_segments", ())
    for s in physics_cands:
        if strong_physics:
            # A short speed fluctuation inside a much longer decoded staircase
            # is not corroboration of its boundaries. Require coverage both ways.
            coverage_span = max if staircase else min
            overlaps_neural = any(
                min(s["end_rel_t"], n["end_rel_t"]) - max(s["start_rel_t"], n["start_rel_t"])
                > .4 * coverage_span(s["duration_s"], n["duration_s"])
                for n in neural_cands if not staircase or n["primary_match"]
            )
            contradicted_ramp = (
                staircase
                and not overlaps_neural
                and any(
                    (event.layer, ns_seg["label"]) in _RAMP_LABELS
                    and float(ns_seg.get("confidence", 0.0)) >= 0.85
                    and (min(s["end_rel_t"], ns_seg["end_rel_t"]) - max(s["start_rel_t"], ns_seg["start_rel_t"]))
                    >= 0.65 * max(s["duration_s"], 1.0)
                    for ns_seg in neural_layer_segs
                )
            )
            conf = float(s["confidence"])
            unsupported = staircase and not overlaps_neural
            weight = .96 * conf
            if unsupported:
                weight = min(.62, (.45 if contradicted_ramp else .72) * conf)
            candidates.append({**s, "primary_match": not unsupported, "match_weight": weight,
                               "contradicted_ramp": contradicted_ramp})
        else:
            # For classes where Model #1 has strong discrimination (e.g. orbit vs racetrack),
            # physics corroborates overlapping neural matches and provides secondary fallback only.
            overlaps_neural = any(
                min(s["end_rel_t"], n["end_rel_t"]) - max(s["start_rel_t"], n["start_rel_t"])
                >= max(.35 * s["duration_s"], .50 * min(s["duration_s"], n["duration_s"]))
                for n in neural_cands if n["primary_match"]
            )
            strong_race = label == "跑道巡逻" and s["confidence"] >= .78
            if overlaps_neural or not has_primary_neural or strong_race:
                weight = (.80 if strong_race else .88 if overlaps_neural else .62) * float(s["confidence"])
                if strong_race and overlaps_neural:
                    weight = max(.92, weight)
                candidates.append({
                    **s,
                    "primary_match": bool(overlaps_neural),
                    "match_weight": weight,
                })
    primaries = [m for m in candidates if m["primary_match"]]
    for s in siblings:
        supported = (
            (s.get("second_label") == label and float(s.get("second_prob", 0.0)) >= 0.04)
            or label in (s.get("alternatives") or ())
            or any(
                min(p["end_rel_t"], s["end_rel_t"]) - max(p["start_rel_t"], s["start_rel_t"])
                >= 0.25 * max(1.0, min(p["duration_s"], s["duration_s"]))
                for p in physics_cands
            )
        )
        if supported or (not primaries and s["confidence"] >= .75 and s["duration_s"] >= .85 * event.min_duration_s):
            candidates.append({**s, "primary_match": False, "corroborated": supported,
                               "match_weight": (.72 if supported else .58) * s["confidence"]})
    candidates.extend(s for s in coarse if not any(
        min(s["end_rel_t"], m["end_rel_t"]) > max(s["start_rel_t"], m["start_rel_t"])
        for m in primaries))
    if len(candidates) < 2:
        return candidates
    # Non-maximum suppression. Preserve duration-compliant intervals ahead of shorter fragments.
    min_dur = float(event.min_duration_s or 0.0)
    candidates.sort(
        key=lambda x: (
            x["primary_match"],
            x["duration_s"] >= min_dur if min_dur > 0.0 else True,
            x["match_weight"],
            x["duration_s"] if min_dur > 0.0 else -x["duration_s"],
        ),
        reverse=True,
    )
    distinct = []
    for cur in candidates:
        cur_meets = min_dur > 0.0 and cur["duration_s"] >= min_dur
        for kept in distinct:
            # Keep both sources when the loop window itself needs physics corroboration.
            if (cur["label"] == _LOOP_SIBLING.get(label) and cur.get("corroborated")
                    and kept["source"] == "physics"):
                continue
            kept_meets = min_dur > 0.0 and kept["duration_s"] >= min_dur
            if min_dur > 0.0 and cur_meets and not kept_meets:
                continue
            overlap = min(cur["end_rel_t"], kept["end_rel_t"]) - max(cur["start_rel_t"], kept["start_rel_t"])
            if overlap > .65*(cur["duration_s"]+kept["duration_s"]-overlap):
                if (cur["primary_match"] and "physics" in (kept["source"], cur["source"])
                        and kept["source"] != cur["source"] and not kept.get("corroborated")):
                    kept["match_weight"] = min(1., kept["match_weight"]+.035)
                    kept["corroborated"] = True
                break
        else:
            distinct.append(cur)
    distinct.sort(
        key=lambda x: (
            x["primary_match"],
            x["duration_s"] >= min_dur if min_dur > 0.0 else True,
            x["match_weight"]*math.log1p(max(1., x["duration_s"])),
        ),
        reverse=True,
    )
    return distinct[:7]


def _neural_matches(segs, event, *, limit: int | None = 7):
    """Bridge only neighboring predictions from one neural timeline."""
    raw_matches: list[dict] = []
    for s in segs:
        if _cross_regime(s["label"], event.canonical_label):
            continue
        if _long_loop(event) and s["label"] == _LOOP_SIBLING[event.canonical_label]:
            # Resolve this case after gathering physics and primary evidence across heads.
            continue
        if s["label"] == event.canonical_label:
            raw_matches.append({**s, "primary_match": True, "match_weight": float(s["confidence"])})
        elif s.get("second_label") == event.canonical_label and float(s.get("second_prob", 0.0)) >= 0.12:
            raw_matches.append({**s, "primary_match": False, "match_weight": 0.65 * (0.35 + float(s["second_prob"]))})
    if not raw_matches:
        return []
    # Bridge brief gaps between adjacent matches with the same kind of evidence.
    merged = [raw_matches[0]]
    for cur in raw_matches[1:]:
        prev = merged[-1]
        gap = cur["start_rel_t"] - prev["end_rel_t"]
        # A brief interruption can still be a distinct, high-confidence event.
        interrupted = gap > 0 and any(
            s["start_rel_t"] >= prev["end_rel_t"] and s["end_rel_t"] <= cur["start_rel_t"]
            and (_cross_regime(s["label"], event.canonical_label)
                 or (s["confidence"] >= .8 and s["duration_s"] >= min(40., .3*prev["duration_s"])))
            for s in segs)
        if gap <= 75.0 and not interrupted and cur["primary_match"] == prev["primary_match"]:
            d1, d2 = max(prev["duration_s"], 1.0), max(cur["duration_s"], 1.0)
            for name in ("observed_fraction","weak_fraction"):
                if name in prev and name in cur:
                    prev[name]=round((prev[name]*d1+cur[name]*d2)/(d1+d2+max(0.,gap)),3)
            prev["end_rel_t"] = max(prev["end_rel_t"], cur["end_rel_t"])
            prev["duration_s"] = prev["end_rel_t"] - prev["start_rel_t"]
            prev["match_weight"] = (prev["match_weight"] * d1 + cur["match_weight"] * d2) / (d1 + d2)
            prev["confidence"] = (prev["confidence"] * d1 + cur["confidence"] * d2) / (d1 + d2)
        else:
            merged.append(cur)
    merged.sort(key=lambda x: (x["primary_match"], x["match_weight"] * math.log1p(max(x["duration_s"], 1.0))), reverse=True)
    return merged[:limit] if limit is not None else merged


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float, float]:
    """Return (overlap_duration, ov_start, ov_end)."""
    lo = max(a0, b0)
    hi = min(a1, b1)
    return (max(0.0, hi - lo), lo, hi)


def _offset_window_score(val: float, lo: float | None, hi: float | None, scale: float = 180.0) -> float:
    """Return 1.0 when val is inside inclusive [lo, hi], smoothly decaying outside."""
    if lo is not None and val < lo:
        return float(math.exp(-(lo - val) / scale))
    if hi is not None and val > hi:
        return float(math.exp(-(val - hi) / scale))
    return 1.0


def _crossing_bracket(times: np.ndarray, edge: float, *, entering: bool) -> tuple[float, float]:
    """Return the two observed fixes straddling an inferred closed-polygon crossing."""
    if len(times) < 2:
        return edge, edge
    right = int(times.searchsorted(edge, side="left" if entering else "right"))
    right = min(max(1, right), len(times) - 1)
    return float(times[right - 1]), float(times[right])


def _transition_score(sa: dict, sb: dict, direct: bool, cross_layer: bool, cadence: float,
                      *, cruise_min_s: float | None = None, phase_segments: Iterable[dict] = ()) -> float:
    """Return the soft score for an event transition."""
    return _transition_evidence(sa, sb, direct, cross_layer, cadence, cruise_min_s=cruise_min_s,
                                phase_segments=phase_segments)[0]


def _transition_evidence(sa: dict, sb: dict, direct: bool, cross_layer: bool, cadence: float,
                         *, cruise_min_s: float | None = None, phase_segments: Iterable[dict] = ()) -> tuple[float, bool]:
    """Score order and check direct handoffs against the decoded primary boundaries."""
    start_delta = sb["start_rel_t"] - sa["start_rel_t"]
    if start_delta < 0 or (start_delta == 0 and not cross_layer):
        return 0.0, False
    jitter = min(120., max(15., cadence * (2.0 if cross_layer else 1.0)))
    delta = sb["start_rel_t"] - sa["end_rel_t"]
    if direct:
        primary = all(s.get("primary_match") or (
            s.get("coarse_alt_ramp") and (s.get("delta_alt") or 0.) * _STEP_COMPONENTS[s["label"]][2] >= 40.
        ) for s in (sa, sb))
        if (cross_layer and cruise_min_s is not None and 0. < start_delta and delta < 0.
                and start_delta + jitter >= cruise_min_s and sb["end_rel_t"] <= sa["end_rel_t"]):
            # Straight flight can continue in the horizontal layer after a scalar ramp begins.
            onset = sb["start_rel_t"]
            cruise_lead = max((onset - max(sa["start_rel_t"], p["start_rel_t"]) for p in phase_segments
                               if p["label"] == "航路巡航" and p["start_rel_t"] < onset
                               and abs(p["end_rel_t"] - onset) <= jitter), default=start_delta)
            phase_support = min(1., (cruise_lead + jitter) / max(1., cruise_min_s))
            return 0.85 + 0.15 * phase_support, primary
        score = math.exp(-max(0., abs(delta) - jitter) / (2 * jitter + 30.))
        return score, primary and start_delta > 0. and abs(delta) <= jitter
    if cross_layer:
        lead = min(jitter, max(1., sa["end_rel_t"] - sa["start_rel_t"]))
        ordered = min(1., start_delta / lead)
        return ordered * (0.65 + 0.35 * math.exp(-max(0., -delta - jitter) / (4 * jitter))), True
    if delta >= -jitter:
        return 1.0, True
    return math.exp(-max(0., -delta - jitter) / (2 * jitter)), True


def _matched_union_seconds(sem: dict, events: list[BehaviorEventSpec]) -> float:
    """Count each second of matching primary evidence once; use physics only when neural misses."""
    requested = {(ev.layer, ev.canonical_label) for ev in events}
    intervals: list[tuple[float, float]] = []
    for layer, label in requested:
        neural_hits = [
            (s["start_rel_t"], s["end_rel_t"])
            for source, segments in _sources(sem, layer, label)
            if source != "physics"
            for s in segments
            if s["label"] == label or (label == "直线飞行" and s["label"] == "巡航")
        ]
        if neural_hits:
            intervals.extend(neural_hits)
        elif label in {"起飞", "滑行", "地面停放"}:
            intervals.extend(
                (s["start_rel_t"], s["end_rel_t"])
                for source, segments in _sources(sem, layer, label)
                if source == "physics"
                for s in segments
                if s["label"] == label
            )
    intervals.sort()
    seconds, end = 0.0, -math.inf
    for lo, hi in intervals:
        seconds += max(0., hi - max(end, lo))
        end = max(end, hi)
    return seconds


def _speed_modifier_score(modifier: str, speed: float | None) -> float:
    """Monotonic speed preferences, discounting stationary low-speed matches."""
    if speed is None or not math.isfinite(speed):
        return 0.5
    speed = max(0., speed)
    if modifier == "高速":
        return speed / (speed + 195.4)
    if modifier == "龟速":
        return 1. / (1. + (speed / 18.)**1.35)
    return min(1., speed)**2 * 68.6 / (68.6 + max(1., speed))


def _score_modifier_kinematics(modifiers: list[str], kin: dict, layer: str, canonical_label: str = "",
                               *, staircase=None) -> float:
    """Compute physical alignment in [0, 1] using the event's scalar or planar evidence."""
    scores = [_speed_modifier_score(mod, kin.get("mean_spd")) for mod in modifiers if mod in _SPEED_MODIFIERS]
    scalar_mods = [mod for mod in modifiers if mod not in _SPEED_MODIFIERS]
    if layer == "planar":
        if "精准" in scalar_mods:
            straightness = kin.get("straightness")
            scores.append(straightness if straightness is not None else 0.5)
    elif scalar_mods:
        rate_key = "climb_rate" if layer == "alt" else "accel"
        mean = kin.get(rate_key + "_mean")
        active_val = kin.get(rate_key + "_active_p85")
        lo, hi = kin.get("min_" + layer), kin.get("max_" + layer)
        delta_val = kin.get("delta_" + layer)
        has_span = (lo is not None and hi is not None) or delta_val is not None
        has_jump = "顿挫" in scalar_mods and kin.get("max_step_jump_" + layer) is not None
        if mean is None and active_val is None and not has_span and not has_jump:
            scores.extend(0.5 for _ in scalar_mods)
        else:
            rate = abs(mean) if mean is not None else active_val
            active = active_val if active_val is not None else rate
            jump = kin.get("max_step_jump_" + layer) or 0.
            delta = abs(delta_val) if delta_val is not None else 0.
            span = max(jump, delta, hi - lo if lo is not None and hi is not None else 0.)
            step_span = max(jump, delta / 3.)
            plateau = kin.get("plateau_frac_" + layer) or 0.
            longest = kin.get("longest_plateau_s_" + layer) or 0.
            steps = kin.get("step_count_" + layer) or 0
            if layer == "alt":
                step_scale, rate_scale, active_scale, noise_rate, motion_floor = 305., 12., 14., .35, 15.
            else:
                # Speed staircases have different typical step sizes and rates by direction.
                decelerating = (delta_val if delta_val is not None else (mean or 0.)) < 0
                step_scale, rate_scale = (10.9, .102) if decelerating else (7.3, .079)
                active_scale, noise_rate, motion_floor = .25, .055, 2.
            movement = min(1., span / motion_floor)
            jump_score = jump / (jump + step_scale)
            active_score = active / (active + active_scale) if active is not None else .5
            if staircase is None:
                staircase = "staircase_purity_" + layer in kin
            purity = kin.get("staircase_purity_" + layer, 1.) if staircase else 1.
            direction = (1 if canonical_label in ("爬升", "阶梯型上升", "加速", "阶梯型加速") else
                         -1 if canonical_label in ("下降", "阶梯型下降", "减速", "阶梯型减速") else 0)
            for mod in scalar_mods:
                inherent = {"大仰角": 1, "骤降": -1}.get(mod, 0)
                if (mod in ("大仰角", "陡峭", "断崖式", "断崖", "急促", "急速", "骤降", "大落差", "顿挫")
                        and delta_val is not None
                        and min(direction * delta_val, inherent * delta_val) < -motion_floor):
                    scores.append(.05)
                elif mod == "精准":
                    if active is None or rate is None:
                        scores.append(0.5)
                    else:
                        excursion = span - delta
                        scores.append(noise_rate / (noise_rate + abs(active - rate)) * step_scale / (step_scale + excursion))
                elif mod == "大仰角" and layer == "alt":
                    angle = kin.get("climb_angle_p85_deg")
                    if angle is not None and active is not None:
                        scores.append(.60 * active / (active + 10.) + .40 * angle / (angle + 5.))
                    elif active is not None:
                        scores.append(active / (active + 8.))
                    else:
                        scores.append(0.5)
                elif mod in ("陡峭", "断崖式", "断崖", "急促", "急速", "骤降"):
                    if active is None or rate is None:
                        scores.append(0.5)
                    else:
                        transition = jump_score if staircase else max(jump_score, rate / (rate + rate_scale))
                        scores.append((.70 * active_score + .30 * transition) * (.25 + .75 * purity))
                elif mod == "大落差":
                    scores.append(step_span / (step_span + step_scale) if has_span else 0.5)
                elif mod in ("微小落差", "缓阶"):
                    scores.append(movement * step_scale / (step_span + step_scale) if has_span else 0.5)
                elif mod == "大跨度":
                    scores.append(span / (span + 2 * step_scale) if has_span else 0.5)
                elif mod == "小跨度":
                    scores.append(movement * (2 * step_scale) / (span + 2 * step_scale) if has_span else 0.5)
                elif mod == "微波":
                    if has_span:
                        detectable = min(1., span / (1. if layer == "alt" else 0.5))
                        scores.append(detectable * step_scale / (step_scale + 4 * span))
                    else:
                        scores.append(0.5)
                elif mod in ("柔和", "平缓", "缓慢"):
                    if active is None:
                        scores.append(0.5)
                    else:
                        gentle_scale = 4. if layer == "alt" else rate_scale
                        scores.append(movement * gentle_scale / (active + gentle_scale))
                elif mod == "长平台":
                    scores.append(movement * (0.5 * plateau + 0.5 * longest / (longest + 120.)) if has_span else 0.5)
                elif mod == "短平台":
                    scores.append(movement * plateau * 120. / (longest + 120.) if has_span else 0.5)
                elif mod == "顿挫":
                    compact = min(1., plateau / .18) * 90. / (90. + longest)
                    abrupt = (.38 * (min(jump_score, .5) if steps < 2 else jump_score)
                              + .32 * active_score + .18 * min(1., steps / 2.) + .12 * compact)
                    scores.append(movement * abrupt * (.20 + .80 * purity) * (.35 if steps < 2 else 1.))
    return float(sum(scores) / len(scores)) if scores else 1.0


def _has_during_range(event: BehaviorEventSpec) -> bool:
    return any(v is not None for v in (event.during_alt_min, event.during_alt_max,
                                       event.during_spd_min, event.during_spd_max))


def _score_time(corpus: TrackCorpusIndex, idx: int, parsed: ParsedRetrievalQuery,
                *, graded: bool = False) -> float:
    """Score track start timestamp against parsed date, explicit HMS range, or time-of-day word."""
    if parsed.date_iso is None and parsed.start_time_hms is None and parsed.time_of_day is None:
        return 1.0
    if parsed.date_iso is not None and corpus.start_date[idx] != parsed.date_iso:
        return 0.0
    hour = float(corpus.start_hour[idx])
    if not math.isfinite(hour) and (parsed.start_time_hms or parsed.time_of_day):
        return 0.0
    if parsed.start_time_hms and parsed.end_time_hms:
        lo, hi = _hms_to_hour(parsed.start_time_hms), _hms_to_hour(parsed.end_time_hms)
        if lo <= hi:
            if lo <= hour <= hi:
                return 1.0
            dist = min(abs(hour - lo), abs(hour - hi))
        else:
            if hour >= lo or hour <= hi:
                return 1.0
            dist = min(abs(hour - lo), abs(hour - hi))
        return float(0.4 * math.exp(-dist / 2.0))
    if parsed.time_of_day and parsed.time_of_day in _TOD_WINDOWS:
        core, soft = _TOD_WINDOWS[parsed.time_of_day]
        # Legacy callers use the discrete clock-only filter. Retrieval uses
        # continuous proximity even on filter-only queries.
        if not graded and not parsed.events and not parsed.speed_modifier:
            if parsed.time_of_day == "上午":
                return 1. if 8. <= hour < 12. else .80 if 7. <= hour < 8. else .05
            return 1. if _in_hour_ranges(hour, core) else .80 if _in_hour_ranges(hour, soft) else .05
        if _in_hour_ranges(hour, core):
            return 1.0
        if _in_hour_ranges(hour, soft):
            return .65 if parsed.time_of_day == "上午" else .80
        distance = min(abs((hour-edge+12.) % 24.-12.) for interval in core for edge in interval)
        return .05 + .35 * math.exp(-distance/3.)
    return 1.0


def _time_hard_ok(parsed: ParsedRetrievalQuery, time_score: float) -> bool:
    return ((time_score == 1.0 if parsed.start_time_hms else time_score > 0.0)
            and (not parsed.time_of_day or time_score >= 0.80))


def _dwell_capacity(parsed: ParsedRetrievalQuery) -> dict[str, float]:
    """Infer a lower bound on one uninterrupted visit, independent of event decoding."""
    durations = {e.event_id: e.min_duration_s or 0. for e in parsed.events}
    required = {}
    for rel in parsed.region_relations:
        if rel.relation == "dwell_contains_event" and len(rel.target_event_ids) == 1:
            # For multiple targets only their intersection has to fit.
            seconds = durations.get(rel.target_event_ids[0], 0.)
        elif rel.relation == "dwell_overlap":
            seconds = rel.min_overlap_s or 0.
        else:
            continue
        if seconds > 0:
            required[rel.region_id] = max(required.get(rel.region_id, 0.), seconds)
    return required


def _in_range_interval(track, event, mask, cadence):
    """Longest observed run satisfying all requested axes, bridging brief single-fix NaNs but splitting on violations or long outages."""
    inside = mask.copy()
    bad = np.zeros(len(track.rel_t), dtype=bool)
    for axis in ("alt", "spd"):
        lo = getattr(event, "during_" + axis + "_min")
        hi = getattr(event, "during_" + axis + "_max")
        if lo is None and hi is None:
            continue
        values = getattr(track, axis)
        valid = getattr(track, axis + "_valid") & np.isfinite(values)
        inside &= valid
        if lo is not None:
            inside &= values >= lo
            bad |= mask & valid & (values < lo)
        if hi is not None:
            inside &= values <= hi
            bad |= mask & valid & (values > hi)
    ix = np.flatnonzero(inside)
    if not ix.size:
        return 0., None, None
    times = track.rel_t[ix]
    bad_cum = np.r_[0, np.cumsum(bad)]
    has_bad_between = (bad_cum[ix[1:]] - bad_cum[ix[:-1] + 1]) > 0
    cuts = np.flatnonzero(has_bad_between | (np.diff(times) > max(60., 4. * cadence)))
    starts, ends = times[np.r_[0, cuts+1]], times[np.r_[cuts, len(ix)-1]]
    best = int(np.argmax(ends - starts))
    return float(ends[best] - starts[best]), float(starts[best]), float(ends[best])


def _range_possible(track: CleanTrack, event: BehaviorEventSpec, jitter: float) -> bool:
    """Check whether there could be an uninterrupted in-range interval of sufficient length."""
    required = event.min_duration_s or 0.
    if not required or not _has_during_range(event) or not track.rel_t.size:
        return True
    # Invalid observations do not prove a violation. Known out-of-range fixes split the time axis.
    bad = np.zeros(len(track.rel_t), dtype=bool)
    for axis in ("alt", "spd"):
        values = getattr(track, axis)
        valid = getattr(track, axis + "_valid") & ~track.pos_outlier
        lo, hi = getattr(event, "during_" + axis + "_min"), getattr(event, "during_" + axis + "_max")
        if lo is not None:
            bad |= valid & (values < lo)
        if hi is not None:
            bad |= valid & (values > hi)
    times = track.rel_t
    edges = np.concatenate((times[:1], times[bad], times[-1:]))
    return bool(np.diff(edges).max() + 2 * jitter >= required)


_STEP_COMPONENTS = {
    "阶梯型上升": ("爬升", "巡航保持", 1), "阶梯型下降": ("下降", "巡航保持", -1),
    "阶梯型加速": ("加速", "速度保持", 1), "阶梯型减速": ("减速", "速度保持", -1),
}


def _ramp_runs(track, segments, event):
    """Join compatible neural ramps and holds only when multiple measured shelves survive smoothing."""
    ramp, hold, direction = _STEP_COMPONENTS[event.canonical_label]
    axis = event.layer
    valid = getattr(track, axis + "_valid") & ~track.pos_outlier
    readings = getattr(track, axis)
    extra = []
    # Never span an opposite ramp, a changing direction or a long observation gap.
    for compatible, group in itertools.groupby(segments, lambda x: x["label"] in (ramp, hold)):
        if not compatible:
            continue
        run = list(group)
        ramps = [x for x in run if x["label"] == ramp]
        if not ramps:
            continue
        a, b = run[0]["start_rel_t"], run[-1]["end_rel_t"]
        if b-a < 90.:
            continue
        ix = np.flatnonzero(valid & (track.rel_t >= a) & (track.rel_t <= b))
        if len(ix) < 12:
            continue
        t, y = track.rel_t[ix], readings[ix] * direction
        span = float(y[-1]-y[0])
        dt = np.diff(t)
        if (span < (45. if axis=="alt" else 5.) or dt.max() > max(60.,4.*np.median(dt))
                or span < .8 * np.ptp(y)):
            continue
        # Centered two-fix rates suppress independent jitter without interpolating across outages.
        rate = (y[2:]-y[:-2])/(t[2:]-t[:-2])
        nominal = span/(t[-1]-t[0])
        flat = np.abs(rate) < .45 * nominal
        cut = np.flatnonzero(np.diff(np.r_[False,flat,False])).reshape(-1,2)
        shelves = [(i,j) for i,j in cut if j-i >= 2 and t[j]-t[i] >= 12.]
        if len(shelves) < 2:
            continue
        steps = sum(y[k]-y[j] > .08*span for (_,j),(k,_) in zip(shelves,shelves[1:]))
        if steps < 1 or (len(ramps) < 2 and steps < 2):
            continue
        fraction = sum(t[j]-t[i] for i,j in shelves)/(t[-1]-t[0])
        if fraction < .12:
            continue
        confidence = sum(x["confidence"]*x["duration_s"] for x in run)/max(1.,b-a)
        extra.append(dict(label=event.canonical_label,start_rel_t=a,end_rel_t=b,duration_s=b-a,
                          primary_match=True,confidence=confidence,match_weight=.92*confidence,
                          composed=True,observed_shelves=len(shelves)))
    return sorted(extra,key=lambda x:-x["duration_s"])[:2]


def _quality_groups(item):
    """Immutable ordering ahead of both shortlist scores and Stage C votes."""
    gaps = item["violations"]
    exact = (item["hard_ok"] and item["feasible"] and item["relation_ok"]
             and item["complete"] and item["unknown_ranges"] == 0)
    guard = (not exact, gaps[0], item.get("neg_region_miss", 0), gaps[2], item.get("event_range_miss", 0),
             gaps[1] if item.get("explicit_hms") else item.get("severe_tod_miss", 0), gaps[3] + gaps[4])
    if item.get("strict_relations"):
        return (*guard, *_priority(item), sum(gaps[1:]), item["unknown_ranges"])
    if item.get("range_only"):
        return (*guard, sum(gaps[1:]), item["unknown_ranges"])
    return (*guard, item["unknown_ranges"])


def _refine_score(item, parsed):
    """Grade partial matches on a common scale before pruning any candidates."""
    scores = item["subscores"]
    if not item.get("strict_relations") and _quality_groups(item)[0]:
        if not parsed.events and parsed.speed_modifier:
            return (.55*scores["modifier"] + .19*scores["region"] +
                    .16*scores["time"] + .10*scores["range"])
        # A vacuously true relation contributes nothing without a matching event.
        behavior = scores["behavior"]*(.75 + .25*scores["relation"])
        relevance = .75*behavior + .25*float(item["complete"])
        return (.36*relevance + .22*scores["region"] + .20*scores["time"]
                + .12*scores["range"] + .10*scores["modifier"])
    score = item["stage_b_score"]
    if not item["hard_ok"]:
        score = (.24*scores["time"] + .21*scores["region"] + .16*scores["range"]
                 + .18*scores["behavior"] + .13*scores["relation"] + .08*scores["modifier"])
    if parsed.events and not item["complete"]:
        covered = sum(seg is not None for seg in item["assigned"].values()) / len(parsed.events)
        score *= .76 + .12*covered + .12*scores["relation"]
    if any(e.modifiers for e in parsed.events):
        score *= .72 + .28*scores["modifier"]
    return score


def _candidate_union(items, key, limit):
    """Keep a global frontier plus primary, alternate-label, motion and time/region frontiers."""
    # All eligible tracks are checked before pruning. In particular, sequence order
    # can overturn a high-confidence but reversed pair arbitrarily deep in the pool.
    lanes = [[], [], [], [], []]
    quotas = (max(48,limit-48),12,12,12,12)
    for serial, item in enumerate(items):
        sub = item["subscores"]
        assigned = [v for v in item["assigned"].values() if v is not None]
        secondary = sum(v["match_weight"] for v in assigned if not v["primary_match"])
        scores = [item["stage_b_score"],sub["behavior"]+sub["relation"],secondary,
                  sub["modifier"]+sub["range"],sub["time"]+sub["region"]+sub["dwell"]]
        for lane, (heap, quota, value) in enumerate(zip(lanes, quotas, scores)):
            if lane == 2 and not secondary:
                continue
            if lane == 0:
                order = key(item, value)[:-1]
            else:
                order = (*_quality_groups(item)[:7],-value,-item["stage_b_score"])
            # The heap root is the worst item in this lane. Serial only breaks equal scores.
            entry = (tuple(-x for x in order),-serial,item)
            if len(heap) < quota:
                heapq.heappush(heap,entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap,entry)
    distinct = {row["track_id"]:row for lane in lanes for _,_,row in lane}
    return sorted(distinct.values(),key=lambda row:key(row,row["stage_b_score"]))[:limit]


def _alignment_evidence(item, parsed, track, windows=None):
    """Return signed transition gaps and overlap deficits in seconds, with masked observation counts."""
    assigned = item["assigned"]
    hits = []
    for event in parsed.events:
        seg = assigned.get(event.event_id)
        window_support=max((v.get("observed_confidence",v["confidence"]) for v in (windows or {}).get(event.layer,[])
                            if v["label"]==event.canonical_label and v["duration_s"]>=(event.min_duration_s or 0.)),default=None)
        if seg is None:
            hits.append(None if window_support is None else ["仅分窗",round(window_support,2)])
            continue
        a,b = seg["start_rel_t"],seg["end_rel_t"]
        inside = (track.rel_t >= a) & (track.rel_t <= b) & ~track.pos_outlier
        count = int(inside.sum())
        missing = [count-int((inside & mask).sum()) for mask in (track.alt_valid,track.spd_valid)]
        ratio = round(seg["duration_s"]/event.min_duration_s,2) if event.min_duration_s else None
        hits.append([2 if seg.get("composed") else int(seg.get("primary_match",False)),ratio,
                     item["event_ranges"].get(event.event_id),count,*missing,seg.get("observed_fraction"),seg.get("weak_fraction"),seg.get("observed_confidence"),window_support])
    gaps = []
    for rel in parsed.transitions:
        a,b = assigned.get(rel.from_event),assigned.get(rel.to_event)
        gaps.append(round(b["start_rel_t"]-a["end_rel_t"]) if a and b else None)
    deficits = []
    for rel in parsed.overlaps:
        a,b = assigned.get(rel.event_a),assigned.get(rel.event_b)
        if not a or not b:
            deficits.append(None)
        elif rel.relation == "start_near_end":
            delta = b["start_rel_t"]-a["end_rel_t"]
            deficits.append(round(max(0.,(rel.offset_min_s or 0)-delta,delta-(rel.offset_max_s or 0))))
        else:
            required = b["duration_s"] if rel.relation=="contains" else rel.min_overlap_s or 0.
            duration = max(0.,min(a["end_rel_t"],b["end_rel_t"])-max(a["start_rel_t"],b["start_rel_t"]))
            deficits.append(round(max(0.,required-duration)))
    return [item["violations"],hits,gaps,deficits]


def _handoff_support(track, parsed, assigned):
    """Check if a direct scalar reversal has an unrequested flat shoulder around its turning point."""
    events = {e.event_id:e for e in parsed.events}
    scores=[]
    for rel in parsed.transitions:
        if not rel.direct:
            continue
        a,b=events[rel.from_event],events[rel.to_event]
        first,second=assigned.get(a.event_id),assigned.get(b.event_id)
        if not first or not second or a.layer!=b.layer or a.layer not in ("alt","spd"):
            continue
        if {a.canonical_label,b.canonical_label} not in ({"爬升","下降"},{"加速","减速"}):
            continue
        midpoint=(first["end_rel_t"]+second["start_rel_t"])*.5
        width=min(120.,min(first["duration_s"],second["duration_s"])*.26)
        if width<40.:
            continue
        ix=np.flatnonzero(~track.pos_outlier & getattr(track,a.layer+"_valid")
                          & (track.rel_t>=first["start_rel_t"]) & (track.rel_t<=second["end_rel_t"]))
        if len(ix)<12:
            continue
        t,y=track.rel_t[ix],getattr(track,a.layer)[ix]
        if a.canonical_label in ("下降","减速"):
            y=-y
        local=np.flatnonzero(np.abs(t-midpoint)<=width)
        if not len(local):
            continue
        pivot=t[local[np.argmax(y[local])]]
        rates=[]
        for direction in (-1.,1.):
            x=(t-pivot)*direction
            near=(x>=0)&(x<=width)
            far=(x>=0)&(x<=width*3.)
            if near.sum()<4 or far.sum()<7 or np.diff(t[near]).max()>width*.6:
                continue
            def slope(mask):
                """Least squares rate into or out of the observed peak."""
                u=x[mask]-x[mask].mean()
                return float(-np.dot(u,y[mask]-y[mask].mean())/np.dot(u,u))
            trend=slope(far)
            if trend>(.02 if a.layer=="spd" else .18):
                rates.append(min(1.,max(0.,slope(near)/trend)))
        if len(rates)==2:
            scores.append(min(rates))
    return min(scores,default=1.)


def _physical_support(item, parsed, track):
    """Recheck the shortlisted planar assignments against measured turning geometry."""
    evidence = []
    for event in parsed.events:
        seg = item["assigned"].get(event.event_id)
        if not seg or event.layer != "planar":
            continue
        select = ((track.rel_t >= seg["start_rel_t"]) & (track.rel_t <= seg["end_rel_t"])
                  & ~track.pos_outlier)
        indices = np.flatnonzero(select)
        if len(indices) < 6:
            continue
        dx,dy = np.diff(track.x_m[indices]),np.diff(track.y_m[indices])
        moving = np.hypot(dx,dy)>5.
        if moving.sum()<5:
            continue
        angles = np.arctan2(dx[moving],dy[moving])
        turns = np.diff(np.unwrap(angles))
        absolute = float(np.abs(turns).sum())
        coherence = abs(float(turns.sum()))/max(absolute,1e-8)
        straight = float(np.hypot(dx.sum(),dy.sum()) / max(1.,np.hypot(dx,dy).sum()))
        amount = min(1.,absolute/(2*math.pi))
        label = event.canonical_label
        if label=="盘旋绕飞":
            support = amount*coherence
        elif label=="八字绕飞":
            support = amount*(1.-coherence)
        elif label=="跑道巡逻":
            support = amount*(.5*coherence+.5*float(np.mean(np.abs(turns)<.045)))
        elif label=="直线飞行":
            support = straight
        else:
            continue
        evidence.append(round(support,3))
    return evidence


def _priority(item: dict) -> tuple:
    """Keep hard constraints, geometric feasibility and complete alignments ahead of soft votes."""
    return (not item["hard_ok"], not item["feasible"], not item["relation_ok"], not item["complete"])


def _evaluate_track_against_query(
    corpus: TrackCorpusIndex,
    idx: int,
    parsed: ParsedRetrievalQuery,
    region_dwells: dict[str, list[tuple[float, float, bool]]],
    time_score: float,
) -> dict:
    """Compute exact multi-component soft score and structured evidence for one candidate track."""
    tr = corpus.tracks[idx]
    sem = corpus.semantics[idx]
    cadence = float(corpus.cadence_s[idx])

    # 1. Global alt/spd range compliance (on valid non-outlier observations)
    alt_s = _smooth_range_score(
        float(corpus.alt_p05[idx]), float(corpus.alt_p95[idx]),
        parsed.global_alt_min, parsed.global_alt_max, scale=600.0,
    )
    spd_s = _smooth_range_score(
        float(corpus.spd_p05[idx]), float(corpus.spd_p95[idx]),
        parsed.global_spd_min, parsed.global_spd_max, scale=25.0,
    )
    has_alt = parsed.global_alt_min is not None or parsed.global_alt_max is not None
    has_spd = parsed.global_spd_min is not None or parsed.global_spd_max is not None
    range_score = (alt_s * spd_s) ** (1 / max(1, int(has_alt) + int(has_spd)))
    # Treat material violations separately from rounding noise and absent measurements.
    hard_range_ok = (not np.isfinite(corpus.alt_p05[idx]) or alt_s >= math.exp(-50. / 600.)) and (
        not np.isfinite(corpus.spd_p05[idx]) or spd_s >= math.exp(-3. / 25.))

    # 2. Basic pass_through / not_pass_through hard check
    hard_region_ok = True
    basic_region_scores: list[float] = []
    for rel in parsed.region_relations:
        ivs = region_dwells.get(rel.region_id, [])
        passed = len(ivs) > 0
        if rel.relation == "not_pass_through":
            if passed:
                hard_region_ok = False
                basic_region_scores.append(0.0)
            else:
                basic_region_scores.append(1.0)
        else:
            if not passed:
                hard_region_ok = False
                basic_region_scores.append(0.0)
            else:
                basic_region_scores.append(1.0)
    basic_region_score = float(sum(basic_region_scores) / len(basic_region_scores)) if basic_region_scores else 1.0

    # 3. Behavior event assignment + Allen temporal & region-dwell relations
    usable_time = tr.rel_t[~tr.pos_outlier]
    last_fix = usable_time[-1] if usable_time.size else -math.inf
    dwell_jitter = min(cadence, 30.)
    complex_by_reg = {}
    for rr in parsed.region_relations:
        if rr.relation not in ("pass_through", "not_pass_through"):
            complex_by_reg.setdefault(rr.region_id, []).append(rr)
    kin_cache = {}
    event_cache = {}
    event_specs = {e.event_id: e for e in parsed.events}
    best_assign: dict[str, dict | None] = {}
    assigned_ranges = {}
    best_kin: dict[str, dict] = {}
    best_region_detail: list[dict] = []
    range_events = {ev.event_id for ev in parsed.events if _has_during_range(ev)}
    has_order = bool(parsed.transitions or parsed.overlaps or range_events)
    has_pass_after = any(r.relation == "pass_after_event" for r in parsed.region_relations)
    has_complex_dwell = bool(complex_by_reg)
    relation_ok = not (has_order or has_complex_dwell)
    complete = not parsed.events and relation_ok
    behavior_gate = 1.0
    behavior_score = 1.0
    relation_score = 1.0
    dwell_relation_score = 1.0
    modifier_score = 1.0

    if parsed.events:
        behavior_score = 0.0
        relation_score = 0.0 if has_order else 1.0
        dwell_relation_score = 0.0 if has_complex_dwell else 1.0
        behavior_gate = 0.12
        n_ev = len(parsed.events)
        cand_cap = 7 if n_ev <= 2 else (6 if n_ev == 3 else 5)
        cand_lists = []
        for ev in parsed.events:
            matches = [s for s in _merged_matching_segments(sem, ev)
                       if not _cross_regime(s["label"], ev.canonical_label)]
            if ev.canonical_label in _STEP_COMPONENTS and ev.layer in ("alt","spd"):
                matches = (matches + _ramp_runs(tr, sem.get(ev.layer+"_segments", ()), ev))[:7]
            matches = matches[:cand_cap]
            cand_lists.append(matches if matches else [None])

        # A decoded stepped descent/climb can include the final level shelf.
        # Offer the observed hold onset as a second boundary for direct handoffs.
        ev_index = {ev.event_id: i for i, ev in enumerate(parsed.events)}
        for trn in parsed.transitions:
            if not trn.direct or event_specs[trn.to_event].canonical_label != "巡航保持":
                continue
            ramps = cand_lists[ev_index[trn.from_event]]
            holds = cand_lists[ev_index[trn.to_event]]
            clipped = [dict(s, end_rel_t=h["start_rel_t"], duration_s=h["start_rel_t"] - s["start_rel_t"])
                       for s in ramps if s and s.get("coarse_alt_ramp")
                       for h in holds if h and h["primary_match"] and h.get("source") == "physics"
                       and s["start_rel_t"] < h["start_rel_t"] < s["end_rel_t"] <= h["end_rel_t"]]
            ramps.extend(clipped[:2])

        # Range clipping can move event starts. Avoid pruning on untrimmed
        # boundaries in that case, otherwise prune impossible chains early.
        product_size = math.prod(map(len, cand_lists))
        if product_size <= 64 or (range_events and product_size <= 625):
            combos = itertools.product(*cand_lists)
        elif n_ev >= 3 and (parsed.transitions or parsed.overlaps) and all(m[0] is not None for m in cand_lists):
            ev_layers = [ev.layer for ev in parsed.events]
            trn_checks = [
                (ev_index[trn.from_event], ev_index[trn.to_event],
                 ev_layers[ev_index[trn.from_event]] != ev_layers[ev_index[trn.to_event]])
                for trn in parsed.transitions
            ]
            ov_checks = [
                (ev_index[ov.event_a], ev_index[ov.event_b])
                for ov in parsed.overlaps if ov.relation in ("overlap", "contains")
            ]
            feasible_combos: list[tuple[int, tuple]] = []
            partial: list[dict | None] = [None] * n_ev

            def _dfs(pos: int, rank_sum: int) -> None:
                if len(feasible_combos) >= 625:
                    return
                if pos == n_ev:
                    feasible_combos.append((rank_sum, tuple(partial)))
                    return
                cur_layer = ev_layers[pos]
                for r_idx, seg in enumerate(cand_lists[pos]):
                    # Same-layer duplicate interval guard
                    clash = False
                    for prev in range(pos):
                        if ev_layers[prev] == cur_layer:
                            p_seg = partial[prev]
                            if (p_seg is not None and seg is not None
                                    and p_seg["start_rel_t"] == seg["start_rel_t"]
                                    and p_seg["end_rel_t"] == seg["end_rel_t"]):
                                clash = True
                                break
                    if clash:
                        continue
                    # Transition temporal monotonicity pruning
                    bad = False
                    for a_i, b_i, cross in trn_checks:
                        if a_i == pos and b_i < pos:
                            sb = partial[b_i]
                            if seg is not None and sb is not None:
                                sd = sb["start_rel_t"] - seg["start_rel_t"]
                                if sd < 0.0 or (sd == 0.0 and not cross):
                                    bad = True
                                    break
                        elif b_i == pos and a_i < pos:
                            sa = partial[a_i]
                            if sa is not None and seg is not None:
                                sd = seg["start_rel_t"] - sa["start_rel_t"]
                                if sd < 0.0 or (sd == 0.0 and not cross):
                                    bad = True
                                    break
                    if bad:
                        continue
                    # Overlap non-emptiness pruning
                    for a_i, b_i in ov_checks:
                        if (a_i == pos and b_i < pos) or (b_i == pos and a_i < pos):
                            other = partial[b_i if a_i == pos else a_i]
                            if seg is not None and other is not None:
                                if min(seg["end_rel_t"], other["end_rel_t"]) <= max(seg["start_rel_t"], other["start_rel_t"]):
                                    bad = True
                                    break
                    if bad:
                        continue
                    partial[pos] = seg
                    _dfs(pos + 1, rank_sum + r_idx)

            _dfs(0, 0)
            if feasible_combos:
                feasible_combos.sort(key=lambda x: x[0])
                combos = (c for _, c in feasible_combos)
            else:
                # No relation-feasible assignment exists; evaluate a compact top-ranked slice for partial fallback.
                ranks = (range(min(3, len(matches))) for matches in cand_lists)
                from_rank = heapq.nsmallest(32, itertools.product(*ranks), key=sum)
                combos = (tuple(matches[i] for matches, i in zip(cand_lists, rank)) for rank in from_rank)
        elif product_size <= 625:
            combos = itertools.product(*cand_lists)
        else:
            ranks = (range(len(matches)) for matches in cand_lists)
            from_rank = heapq.nsmallest(625, itertools.product(*ranks), key=sum) if product_size <= 20000 else (
                rank for rank in itertools.product(*(range(min(2, len(m))) for m in cand_lists)))
            combos = (tuple(matches[i] for matches, i in zip(cand_lists, rank)) for rank in itertools.islice(from_rank, 625))

        best_combo_key = (False, False, -1.0)
        for combo in combos:
            assign = {ev.event_id: seg for ev, seg in zip(parsed.events, combo)}
            # Prevent two distinct events on the same layer from binding to the exact same decoded interval.
            seen_layer_runs: set[tuple[str, float, float]] = set()
            same_run_collision = False
            for ev in parsed.events:
                seg = assign[ev.event_id]
                if seg is not None:
                    run_key = (ev.layer, seg["start_rel_t"], seg["end_rel_t"])
                    if run_key in seen_layer_runs:
                        same_run_collision = True
                        break
                    seen_layer_runs.add(run_key)
            if same_run_collision:
                continue
            # 3a. Per-event confidence, duration, and during-event alt/spd compliance
            ev_scores = []
            mod_scores = []
            cur_range_ok = True
            cur_complete = True
            for ev in parsed.events:
                seg = assign[ev.event_id]
                if seg is None:
                    cur_complete = False
                    ev_scores.append(0.0)
                    if ev.modifiers:
                        mod_scores.append(0.0)
                    cur_range_ok = cur_range_ok and ev.event_id not in range_events
                    continue
                bounds = (seg["start_rel_t"], seg["end_rel_t"])
                # Distinct sources can propose identical bounds with different confidence.
                cache_key = (ev.event_id, id(seg))
                if cache_key not in event_cache:
                    if ev.min_duration_s and ev.min_duration_s > 0:
                        dur_sat = min(1.0, (seg["duration_s"] + min(cadence, 30.)) / ev.min_duration_s)
                        dur_salience = 0.90 + 0.10 * min(1.0, seg["duration_s"] / max(ev.min_duration_s * 2.0, 600.0))
                    else:
                        dur_sat = 1.0
                        dur_salience = 0.95 + 0.05 * min(1.0, seg["duration_s"] / 120.0)
                    dur_range_sat = 1.0
                    range_ok = True
                    range_met = True
                    missing_range = False
                    if ev.event_id in range_events:
                        mask = (tr.rel_t >= bounds[0]) & (tr.rel_t <= bounds[1]) & ~tr.pos_outlier
                        a_sat, alt_ok = _pointwise_range_evidence(
                            tr.alt, mask & tr.alt_valid, ev.during_alt_min, ev.during_alt_max, 500.0,
                        )
                        s_sat, spd_ok = _pointwise_range_evidence(
                            tr.spd, mask & tr.spd_valid, ev.during_spd_min, ev.during_spd_max, 20.0,
                        )
                        dur_range_sat = min(a_sat, s_sat)
                        missing_range = alt_ok is None or spd_ok is None
                        range_met = dur_range_sat >= 1.
                        minimum = ev.min_duration_s or 0.
                        if minimum > 0. and not missing_range:
                            longest, start, end = _in_range_interval(tr, ev, mask, cadence)
                            if longest >= minimum:
                                if not range_met:
                                    dur_range_sat = max(dur_range_sat, .90 + .09*min(1., longest/seg["duration_s"]))
                                # Relations, kinematics and reported evidence must use the same run.
                                bounds = (start, end)
                                seg = dict(seg, start_rel_t=start, end_rel_t=end, duration_s=longest)
                                range_met = True
                            else:
                                # Sparse compliant observations cannot prove a continuous event.
                                missing_range = range_met
                                range_met = False
                        range_ok = alt_ok is not False and spd_ok is not False and dur_range_sat >= .05
                    mod_score = None
                    staircase = ev.canonical_label.startswith("阶梯型")
                    if ev.modifiers or staircase or seg.get("coarse_alt_ramp"):
                        if bounds not in kin_cache:
                            kin_cache[bounds] = compute_segment_kinematics(tr, *bounds)
                        kin = kin_cache[bounds]
                        if seg.get("coarse_alt_ramp"):
                            seg = dict(seg, delta_alt=kin.get("delta_alt"))
                        if (staircase and ev.layer == "spd" and not seg.get("primary_match")
                                and abs(kin.get("delta_alt") or 0.) > 1500.
                                and kin.get("staircase_purity_spd", 0.) < .85
                                and not any(e.layer == "alt" and e.canonical_label in ("爬升", "下降", "阶梯型上升", "阶梯型下降")
                                            for e in parsed.events)):
                            seg = dict(seg, match_weight=.60 * seg["match_weight"])
                        if ev.modifiers:
                            mod_score = _score_modifier_kinematics(ev.modifiers, kin, ev.layer, ev.canonical_label,
                                                                   staircase=staircase)
                        if seg.get("contradicted_ramp") and kin.get("staircase_purity_" + ev.layer, 0.) < .75:
                            seg = dict(seg, primary_match=False, match_weight=.77 * seg["match_weight"])
                    ev_score = float(seg["match_weight"]) * (0.15 + 0.85 * dur_sat) * dur_salience * dur_range_sat
                    if staircase:
                        ev_score *= .45 + .55 * kin.get("staircase_purity_" + ev.layer, 0.)
                    event_cache[cache_key] = (ev_score, mod_score, dur_range_sat, range_ok, range_met, missing_range, seg)
                ev_score, mod_score, _, range_ok, range_met, _, seg = event_cache[cache_key]
                assign[ev.event_id] = seg
                cur_complete = (cur_complete and seg["primary_match"] and range_met
                                and seg["duration_s"] + dwell_jitter >= (ev.min_duration_s or 0.))
                ev_scores.append(ev_score)
                cur_range_ok = cur_range_ok and range_ok
                if mod_score is not None:
                    mod_scores.append(mod_score)
            cur_beh = sum(ev_scores) / len(ev_scores)

            # 3b. Transitions & overlaps between events
            rel_parts = []
            transitions_ok = True
            for trn in parsed.transitions:
                sa, sb = assign.get(trn.from_event), assign.get(trn.to_event)
                if sa is None or sb is None:
                    rel_parts.append(0.0)
                    continue
                source, target = event_specs[trn.from_event], event_specs[trn.to_event]
                cross_layer = source.layer != target.layer
                cruise_handoff = (trn.direct and cross_layer and source.layer == "planar"
                                  and sa["label"] == source.canonical_label == "直线飞行"
                                  and (sb["label"] == target.canonical_label or sb.get("coarse_alt_ramp"))
                                  and (target.layer, target.canonical_label) in _RAMP_LABELS)
                score, boundary_ok = _transition_evidence(
                    sa, sb, trn.direct, cross_layer, cadence,
                    cruise_min_s=(source.min_duration_s or 0.) if cruise_handoff else None,
                    phase_segments=sem.get("phase_segments") or (),
                )
                rel_parts.append(score)
                transitions_ok = transitions_ok and boundary_ok

            for ov_spec in parsed.overlaps:
                sa, sb = assign.get(ov_spec.event_a), assign.get(ov_spec.event_b)
                if sa is None or sb is None:
                    rel_parts.append(0.0)
                    continue
                if ov_spec.relation == "start_near_end":
                    offset = sb["start_rel_t"] - sa["end_rel_t"]
                    rel_parts.append(_offset_window_score(offset, ov_spec.offset_min_s, ov_spec.offset_max_s, 120.0))
                elif ov_spec.relation == "contains":
                    ov_d, _, _ = _interval_overlap(sa["start_rel_t"], sa["end_rel_t"], sb["start_rel_t"], sb["end_rel_t"])
                    rel_parts.append(ov_d / max(sb["duration_s"], 1.0))
                else:
                    ov_d, _, _ = _interval_overlap(sa["start_rel_t"], sa["end_rel_t"], sb["start_rel_t"], sb["end_rel_t"])
                    req = max(ov_spec.min_overlap_s if ov_spec.min_overlap_s is not None else 60., 1.0)
                    satisfaction = min(1.0, ov_d / req)
                    if ov_d > 0. and ov_d < req:
                        satisfaction = min(1., (ov_d + min(cadence, 30.)) / req)
                    if satisfaction:
                        for layer,scale in (("alt",500.),("spd",20.)):
                            lo,hi = getattr(ov_spec,"during_"+layer+"_min"),getattr(ov_spec,"during_"+layer+"_max")
                            if lo is None and hi is None:
                                continue
                            within = ((tr.rel_t >= max(sa["start_rel_t"], sb["start_rel_t"])) &
                                      (tr.rel_t <= min(sa["end_rel_t"], sb["end_rel_t"])) &
                                      getattr(tr,layer+"_valid") & ~tr.pos_outlier)
                            fit,ok = _pointwise_range_evidence(getattr(tr,layer),within,lo,hi,scale)
                            satisfaction *= fit
                            cur_range_ok = cur_range_ok and ok is not False
                    rel_parts.append(satisfaction)
            cur_rel = (sum(rel_parts) / len(rel_parts) + min(rel_parts)) / 2 if rel_parts else 1.0
            cur_relation_ok = cur_range_ok and transitions_ok and all(score >= _MIN_RELATION_SCORE for score in rel_parts)

            # 3c. Complex region dwell relations against assigned event intervals
            dwell_parts = []
            cur_reg_detail = []
            cur_dwell_ok = True
            for rid, rrs in complex_by_reg.items():
                ivs = region_dwells.get(rid, [])
                if not ivs:
                    dwell_parts.append(0.0)
                    cur_dwell_ok = False
                    continue
                best_dwell_key = (False, -1.0)
                best_dwell_info: dict = {}
                for d0, d1, entered in ivs:
                    sub_scores = []
                    visit_ok = True
                    info = {"region": rid, "dwell_min": [round(d0 / 60.0, 2), round(d1 / 60.0, 2)]}
                    for rr in rrs:
                        t_segs = [assign.get(eid) for eid in rr.target_event_ids]
                        if not t_segs or any(x is None for x in t_segs):
                            sub_scores.append(0.0)
                            visit_ok = False
                            continue
                        # Joint intersection of target events (supports single event or pair overlap!)
                        ref_lo = max(x["start_rel_t"] for x in t_segs)  # type: ignore[index]
                        ref_hi = min(x["end_rel_t"] for x in t_segs)    # type: ignore[index]
                        if rr.relation == "pass_after_event":
                            if d1 <= ref_lo or ref_hi < ref_lo:
                                sub_scores.append(0.0)
                                visit_ok = False
                                continue
                            delay = max(0., ref_hi - d1)
                            sub_scores.append(math.exp(-delay / max(30., cadence)))
                            visit_ok = visit_ok and delay <= max(30., cadence)
                            info["pass_after_event_min"] = round((d1 - ref_hi) / 60., 2)
                            continue
                        if ref_hi <= ref_lo:
                            sub_scores.append(0.0)
                            visit_ok = False
                            continue
                        ov_d, _, _ = _interval_overlap(d0, d1, ref_lo, ref_hi)
                        if rr.relation == "dwell_contains_event":
                            spill = max(0., d0 - ref_lo) + max(0., ref_hi - d1)
                            sc = (ov_d / (ref_hi - ref_lo)) * math.exp(-max(0., spill - dwell_jitter) / 180.)
                            sub_scores.append(sc)
                            visit_ok = visit_ok and ov_d > 0. and d0 <= ref_lo + dwell_jitter and d1 >= ref_hi - dwell_jitter
                            info["contains_frac"] = round(sc, 3)
                        elif rr.relation == "dwell_overlap":
                            req = max(rr.min_overlap_s or 1.0, 1.0)
                            sc = min(1.0, (ov_d + dwell_jitter) / req) if ov_d > 0. else 0.
                            sub_scores.append(sc)
                            # Both ends of a real overlap may be uncertain by one observation step.
                            visit_ok = visit_ok and ov_d > 0. and ov_d + 2. * dwell_jitter >= req
                            info["overlap_min"] = round(ov_d / 60.0, 2)
                        else:
                            entering = rr.relation == "dwell_enter_offset_before_overlap_start"
                            if (entering and not entered) or (not entering and d1 >= last_fix):
                                sub_scores.append(0.0)
                                visit_ok = False
                                continue
                            edge = d0 if entering else d1
                            offset = ref_lo - edge if entering else edge - ref_lo
                            offsets = (offset, offset)
                            sc = _offset_window_score(offset, rr.offset_min_s, rr.offset_max_s, 180.0)
                            if rr.observed_window:
                                lo, hi = _crossing_bracket(usable_time, edge, entering=entering)
                                offsets = (ref_lo - hi, ref_lo - lo) if entering else (lo - ref_lo, hi - ref_lo)
                                sc = min(_offset_window_score(t, rr.offset_min_s, rr.offset_max_s, 90.) for t in offsets)
                                key = "enter_observed_min" if entering else "exit_observed_min"
                                info[key] = [round(t / 60., 2) for t in offsets]
                            visit_ok = visit_ok and (
                                (rr.offset_min_s is None or offsets[0] >= rr.offset_min_s - dwell_jitter)
                                and (rr.offset_max_s is None or offsets[1] <= rr.offset_max_s + dwell_jitter)
                            )
                            sub_scores.append(sc)
                            key = "enter_before_ref_start_min" if entering else "exit_after_ref_start_min"
                            info[key] = round(offset / 60.0, 2)
                    dwell_sc = (sum(sub_scores) / len(sub_scores) + min(sub_scores)) / 2 if sub_scores else 0.0
                    dwell_key = (visit_ok, dwell_sc)
                    if dwell_key > best_dwell_key:
                        best_dwell_key = dwell_key
                        best_dwell_info = info
                dwell_parts.append(best_dwell_key[1])
                cur_dwell_ok = cur_dwell_ok and best_dwell_key[0]
                cur_reg_detail.append(best_dwell_info)

            cur_dwell = sum(dwell_parts) / len(dwell_parts) if dwell_parts else 1.0
            cur_relation_ok = cur_relation_ok and cur_dwell_ok
            combo_total = 0.46 * cur_beh + 0.27 * cur_rel + 0.27 * cur_dwell
            cur_mod = sum(mod_scores) / len(mod_scores) if mod_scores else 1.0
            if mod_scores:
                combo_total = 0.82 * combo_total + 0.18 * cur_mod
            coverage = sum(seg is not None for seg in combo) / len(combo)
            cur_behavior_gate = 0.12 + 0.88 * coverage**2
            combo_total *= cur_behavior_gate
            if has_order:
                combo_total *= 0.25 + 0.75 * cur_rel
            if has_pass_after:
                combo_total *= 0.15 + 0.85 * cur_dwell
            # Compare assignments using the same criteria as the later track-level sort.
            cur_complete = cur_complete and cur_relation_ok and all(
                score >= 1. - 1e-9 for score in rel_parts[len(parsed.transitions):])
            combo_key = (cur_relation_ok, cur_complete, combo_total)
            if combo_key > best_combo_key:
                modifier_score = cur_mod
                best_combo_key = combo_key
                complete = cur_complete
                best_assign = assign
                assigned_ranges = {ev.event_id: event_cache[(ev.event_id, id(raw))]
                                   for ev, raw in zip(parsed.events, combo)
                                   if raw is not None and ev.event_id in range_events}
                behavior_score = cur_beh
                behavior_gate = cur_behavior_gate
                relation_score = cur_rel
                relation_ok = cur_relation_ok
                dwell_relation_score = cur_dwell
                best_region_detail = cur_reg_detail

        for eid, seg in best_assign.items():
            if seg is not None:
                bounds = (seg["start_rel_t"], seg["end_rel_t"])
                if bounds in kin_cache:
                    best_kin[eid] = kin_cache[bounds]

    if parsed.speed_modifier:
        speed_score = _speed_modifier_score(parsed.speed_modifier, float(corpus.spd_median[idx]))
        modifier_score = (modifier_score + speed_score) / 2 if any(e.modifiers for e in parsed.events) else speed_score

    # Weighted composite score with multiplicative gating on hard constraints
    hard_time_ok = _time_hard_ok(parsed, time_score)
    hard_gate = (1.0 if hard_region_ok else 0.12) * (1.0 if hard_time_ok else 0.10)
    has_mods = parsed.speed_modifier or any(e.modifiers for e in parsed.events)
    if not parsed.events and parsed.speed_modifier:
        core = .55*modifier_score + .25*range_score + .20*time_score
    elif has_complex_dwell:
        core = (
            0.32 * behavior_score
            + 0.23 * relation_score
            + 0.30 * dwell_relation_score
            + 0.10 * range_score
            + 0.05 * time_score
        )
        if has_mods:
            core = 0.86 * core + 0.14 * modifier_score
    else:
        w_mod = 0.14 if has_mods else 0.0
        w_beh = 0.42 - 0.5 * w_mod
        w_rel = 0.16
        w_rng = 0.22 - 0.5 * w_mod
        w_tim = 0.20
        core = (
            w_beh * behavior_score
            + w_rel * relation_score
            + w_rng * range_score
            + w_tim * time_score
            + w_mod * modifier_score
        )
    order_gate = (0.25 + 0.75 * relation_score) if has_order else 1.0
    if not relation_ok:
        order_gate *= 0.10
    dwell_gate = (0.15 + 0.85 * dwell_relation_score) if has_pass_after else 1.0
    stage_b_score = float(hard_gate * (0.15 * basic_region_score + 0.85 * core) * (0.70 + 0.30 * range_score)
                          * order_gate * behavior_gate * dwell_gate)

    # Preserve independently observable constraints even if all neural assignments miss a label.
    capacity = _dwell_capacity(parsed)
    longest = {rid: max((b-a for a, b, _ in region_dwells.get(rid, ())), default=0.) for rid in capacity}
    feasible = (all(longest[rid] + 2*dwell_jitter >= seconds for rid, seconds in capacity.items())
                and all(_range_possible(tr, ev, dwell_jitter) for ev in parsed.events if ev.event_id in range_events))
    region_misses = {rel.region_id for rel in parsed.region_relations
                     if bool(region_dwells.get(rel.region_id)) == (rel.relation=="not_pass_through")}
    date_miss = bool(parsed.date_iso and corpus.start_date[idx] != parsed.date_iso)
    unknown = int(has_alt and not np.isfinite(corpus.alt_p05[idx])) + int(has_spd and not np.isfinite(corpus.spd_p05[idx]))
    event_range_miss = sum(int(not result[3]) for result in assigned_ranges.values())
    unknown += sum(int(result[5]) for result in assigned_ranges.values())
    unknown += sum(1 for eid in range_events if eid not in assigned_ranges)
    return {
        "violations": (int(date_miss), int(not date_miss and not hard_time_ok), len(region_misses),
                       int(has_alt and np.isfinite(corpus.alt_p05[idx]) and alt_s < math.exp(-50./600.)),
                       int(has_spd and np.isfinite(corpus.spd_p05[idx]) and spd_s < math.exp(-3./25.)),
                       event_range_miss),
        "explicit_hms": bool(parsed.start_time_hms and parsed.end_time_hms),
        "severe_tod_miss": int(bool(parsed.time_of_day) and not parsed.start_time_hms and time_score < .50),
        "event_range_miss": event_range_miss,
        "unknown_ranges": unknown,
        "neg_region_miss": sum(r.relation == "not_pass_through" and r.region_id in region_misses
                               for r in parsed.region_relations),
        "strict_relations": bool(has_complex_dwell or parsed.overlaps or
                                 (len(parsed.events) >= 2 and any(e.min_duration_s for e in parsed.events))),
        "range_only": not (parsed.events or parsed.region_relations or parsed.speed_modifier
                           or parsed.time_of_day or parsed.start_time_hms) and (has_alt or has_spd),
        "feasible": feasible,
        "complete": complete,
        "max_visit_s": longest,
        "track_idx": idx,
        "track_id": tr.track_id,
        "stage_b_score": stage_b_score,
        "hard_ok": bool(hard_region_ok and hard_range_ok and hard_time_ok),
        "relation_ok": relation_ok,
        "subscores": {
            "time": round(time_score, 3),
            "region": round(basic_region_score, 3),
            "dwell": round(dwell_relation_score, 3),
            "behavior": round(behavior_score, 3),
            "relation": round(relation_score, 3),
            "range": round(range_score, 3),
            "modifier": round(modifier_score, 3),
        },
        "assigned": best_assign,
        "kinematics": best_kin,
        "event_ranges": {eid: round(result[2], 3) for eid, result in assigned_ranges.items()},
        "region_presence": {rid: int(bool(ivs)) for rid, ivs in region_dwells.items()},
        "region_detail": best_region_detail,
    }


def _select_candidate_pool(
    corpus: TrackCorpusIndex,
    question: dict,
    parsed: ParsedRetrievalQuery,
    min_pool: int,
) -> tuple[list[int], dict[str, dict[int, list[tuple[float, float, bool]]]]]:
    """Fast spatial/date candidate selection with graceful relaxation ladder (never < min_pool)."""
    n = len(corpus.tracks)
    all_indices = list(range(n))
    region_by_id = {r["区域编号"]: get_polygon_coords(r) for r in question.get("区域", [])}
    pos_rids = {r.region_id for r in parsed.region_relations if r.relation != "not_pass_through" and r.region_id in region_by_id}
    neg_rids = {r.region_id for r in parsed.region_relations if r.relation == "not_pass_through" and r.region_id in region_by_id}

    # Step 1: Date index pre-filter
    if parsed.date_iso is not None:
        date_pool = corpus.date_to_indices.get(parsed.date_iso, [])
    else:
        date_pool = all_indices

    # Step 2: BBox pre-filter on positive regions
    pool_set = set(date_pool)
    for rid in pos_rids:
        bbox_hits = set(int(i) for i in corpus.spatial_index.query_polygon_candidates(region_by_id[rid]))
        pool_set &= bbox_hits

    # Compute exact polygon intervals for pool_set
    dwell_cache: dict[str, dict[int, list[tuple[float, float, bool]]]] = {}
    for rid in sorted(pos_rids | neg_rids):
        dwell_cache[rid] = corpus.get_polygon_intervals_for_candidates(pool_set, region_by_id[rid])

    strict_pool = [
        idx for idx in pool_set
        if all(len(dwell_cache[rid].get(idx, ())) > 0 for rid in pos_rids)
        and all(len(dwell_cache[rid].get(idx, ())) == 0 for rid in neg_rids)
    ]

    # Graceful relaxation ladder if strict pool < min_pool
    selected = list(strict_pool)
    if len(selected) < min_pool or (parsed.date_iso and sum(
            _time_hard_ok(parsed, _score_time(corpus, i, parsed, graded=True)) for i in selected) < min_pool):
        # Tier 1: Same date (relaxing positive/negative polygon strictness)
        seen = set(selected)
        extra = [idx for idx in date_pool if idx not in seen]
        selected.extend(extra)

    if len(selected) < min_pool:
        # Tier 2: Positive polygon bbox hits ignoring date
        pos_bbox_pool: set[int] = set(all_indices)
        for rid in pos_rids:
            pos_bbox_pool &= set(int(i) for i in corpus.spatial_index.query_polygon_candidates(region_by_id[rid]))
        seen = set(selected)
        extra2 = sorted(pos_bbox_pool - seen)
        selected.extend(extra2)

    if len(selected) < min_pool:
        seen = set(selected)
        selected.extend([idx for idx in all_indices if idx not in seen][:min_pool - len(selected)])

    for rid, cache in dwell_cache.items():
        missing = [idx for idx in selected if idx not in cache]
        if missing:
            cache.update(corpus.get_polygon_intervals_for_candidates(missing, region_by_id[rid]))

    return sorted(selected), dwell_cache


def _rerank_messages(corpus, shortlist, query_text, parsed, top_k, *, short_indices=True):
    """Fit comparable scores for every candidate and enrich rows within the byte budget."""
    evidence_keys = []
    event_columns = []
    for ev in parsed.events:
        keys = []
        mods = set(ev.modifiers)
        if mods & _SPEED_MODIFIERS:
            keys.append("mean_spd")
        staircase = ev.canonical_label.startswith("阶梯型")
        if (mods - _SPEED_MODIFIERS or staircase) and ev.layer in ("alt", "spd"):
            rate = "climb_rate" if ev.layer == "alt" else "accel"
            keys.extend((rate + "_mean", rate + "_active_p85", "delta_" + ev.layer, "max_step_jump_" + ev.layer,
                         "plateau_frac_" + ev.layer, "longest_plateau_s_" + ev.layer, "step_count_" + ev.layer))
            if ev.layer == "alt" and "大仰角" in mods:
                keys.append("climb_angle_p85_deg")
        purity_key = "staircase_purity_" + ev.layer
        if (mods or staircase) and any(purity_key in item["kinematics"].get(ev.event_id, {}) for item in shortlist):
            keys.append(purity_key)
        if (ev.layer in ("alt", "spd") and ev.canonical_label in (
                "爬升", "下降", "加速", "减速", "阶梯型上升", "阶梯型下降", "阶梯型加速", "阶梯型减速")
                and "delta_" + ev.layer not in keys):
            keys.append("delta_" + ev.layer)
        if ev.layer == "planar" and "精准" in mods:
            keys.append("straightness")
        evidence_keys.append(keys)
        extra_columns = (["局部范围得分"] if _has_during_range(ev) else []) + keys
        event_columns.append(f"{ev.canonical_label}({','.join(extra_columns)})" if extra_columns else ev.canonical_label)

    stat_columns = "高度P05/P95、速度P05/P95"
    stats = (corpus.alt_p05, corpus.alt_p95, corpus.spd_p05, corpus.spd_p95)
    if parsed.speed_modifier:
        stat_columns += "、速度中位数"
        stats += (corpus.spd_median,)
    header = (f"查询：{query_text}\ntop_k={top_k}。列为编号、Stage B得分（越高越好）、硬约束、关系门槛、"
              f"时间/区域/停留/行为/时序/范围/修饰得分及物理可行、主标签齐全且时长与局部范围达标标记、各区最长单访分钟数。不可用软分跨越硬约束或可行性分组。可选列依次为UTC开始、全局统计（{stat_columns}）、"
              "事件证据、region_presence、停留证据。"
              "事件列含相对起止、匹配度及对应附加列。事件顺序：" + "、".join(event_columns))
    if short_indices:
        header += ("。编号是从1起的整数索引，只输出索引。第五列最后3项之前追加"
                   "[[日期,钟点,区域,高度,速度,事件范围违规数],逐事件[主标签1/次标签0/组合2,时长比,局部范围分,点数,缺高,缺速,观测覆盖率,弱置信帧占比,覆盖折扣置信度,分窗支持]，长缺测的插值不可作为持续观测,"
                   "转移间隔秒,重叠不足秒,平面物理支持]。未要求或缺测为null。")
    rows, details = [], []
    for serial,item in enumerate(shortlist,1):
        idx = item["track_idx"]
        brief = []
        if short_indices:
            brief = [_alignment_evidence(item, parsed, corpus.tracks[idx],corpus.semantics[idx].get("window_segments")) + [item.get("planar_support",[])]]
        rows.append([serial if short_indices else item["track_id"], round(item["stage_b_score"], 5), int(item["hard_ok"]), int(item["relation_ok"]),
                     [item["subscores"][k] for k in ("time", "region", "dwell", "behavior", "relation", "range", "modifier")]
                     + brief + [int(item["feasible"]), int(item["complete"]),
                        {rid: round(val/60., 2) for rid, val in item["max_visit_s"].items()}]])
        events = []
        for ev, keys in zip(parsed.events, evidence_keys):
            seg = item["assigned"].get(ev.event_id)
            if seg is None:
                events.append(None)
                continue
            row = [round(seg["start_rel_t"] / 60, 2), round(seg["end_rel_t"] / 60, 2),
                   round(seg["match_weight"], 2)]
            if _has_during_range(ev):
                row.append(item["event_ranges"].get(ev.event_id))
            kin = item["kinematics"].get(ev.event_id, {})
            if not kin and "delta_" + ev.layer in keys and serial <= 32:
                kin = compute_segment_kinematics(corpus.tracks[idx], seg["start_rel_t"], seg["end_rel_t"])
            row.extend(round(value, 2) if (value := kin.get(key)) is not None else None for key in keys)
            events.append(row)
        epoch = corpus.tracks[idx].start_epoch
        utc = datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%d %H:%M:%S") if corpus.start_date[idx] else None
        region_evidence = sorted(item["region_presence"].items())
        details.append([utc, [round(float(col[idx]), 1) if np.isfinite(col[idx]) else None for col in stats],
                        events, region_evidence, item["region_detail"]])

    def encode(row):
        """Encode one UTF-8 evidence row without non-JSON numeric values."""
        return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    lines = [encode(row) for row in rows]
    system = _RERANK_SYSTEM_PROMPT+f"从1到{len(shortlist)}中选择恰好{top_k}个不同整数，输出到该数组。"
    context = int(os.getenv("B01_CONTEXT_TOKENS", "24576"))
    budget = min(14848 if short_indices else 9500, max(0,context-2816)) - len(system.encode()) - len(header.encode())
    remaining = budget - sum(len(line.encode()) + 1 for line in lines)
    if remaining < 0:
        return []
    # Give event evidence priority across the shortlist before spending
    # leftover bytes on optional region descriptions and global statistics.
    for event_only in (True, False):
        for i, (row, extra) in enumerate(zip(rows, details)):
            if event_only and not parsed.events:
                continue
            rich = encode([*row, None, None, extra[2]] if event_only else [*row, *extra])
            cost = len(rich.encode()) - len(lines[i].encode())
            if cost <= remaining:
                lines[i] = rich
                remaining -= cost
    content = "\n".join([header, *lines])
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def _ranking_error(obj, offered, top_k):
    """Diagnose structural errors without inspecting or retaining generated reasoning."""
    if not isinstance(obj,dict) or "ranked_indices" not in obj:
        return "missing_key"
    if set(obj)!={"ranked_indices"}:
        return "extra_keys"
    raw=obj["ranked_indices"]
    if not isinstance(raw,list) or any(type(x) is not int for x in raw):
        return "type"
    if len(raw)!=top_k:
        return "length"
    if len(set(raw))!=top_k:
        return "duplicate"
    if any(x<1 or x>offered for x in raw):
        return "out_of_range"
    return ""


def _validated_indexes(raw, offered, top_k):
    """No coercion, padding, skipping or inferred offsets."""
    return [] if _ranking_error({"ranked_indices":raw},offered,top_k) else [i-1 for i in raw]


def _should_think_rerank(parsed, shortlist, top_k):
    """Spend reasoning tokens on complex constraints and uncertain selection boundaries."""
    if (parsed.speed_modifier or len(parsed.events) >= 3 or parsed.overlaps
            or any(e.modifiers or e.canonical_label == "跑道巡逻" for e in parsed.events)
            or any(r.relation not in ("pass_through", "not_pass_through") for r in parsed.region_relations)):
        return True
    exact_count = sum(not _quality_groups(item)[0] for item in shortlist)
    boundary = min(10, top_k)
    return (exact_count < top_k or (len(shortlist) > boundary and
            shortlist[boundary-1]["stage_b_score"] - shortlist[boundary]["stage_b_score"] < .06))


def _ask_ranking(messages, sid, shortlist, offered, top_k, simulate, *, think=False,
                 max_tokens=2560, timeout=240, deadline=None, fallback_budget_s=None, run_deadline=None):
    """One constrained request plus at most one fresh, error-specific repair."""
    primary_deadline = min(time.monotonic() + 300., deadline if deadline is not None else math.inf)
    errors=[]
    last_exc = None
    reasons={"missing_key":"缺少指定字段","extra_keys":"存在多余字段","type":"索引必须是整数数组",
             "length":"数组长度不正确","duplicate":"索引有重复","out_of_range":"编号超界",
             "json":"不是单个合法 JSON","empty":"未给出最终结果","truncated":"输出被截断",
             "unsupported":"请使用纯 JSON","duplicate_key":"字段有重复"}
    for attempt in range(2):
        reasoning = think and attempt == 0
        if attempt == 0:
            attempt_deadline = primary_deadline
        else:
            attempt_deadline = primary_deadline
            if think and fallback_budget_s is not None:
                fb = time.monotonic() + float(fallback_budget_s)
                if run_deadline is not None:
                    fb = min(fb, run_deadline)
                attempt_deadline = max(primary_deadline, fb)
                if run_deadline is not None:
                    attempt_deadline = min(attempt_deadline, run_deadline)
        if time.monotonic()>=attempt_deadline:
            break
        request=list(messages)
        if attempt:
            reason=reasons.get(errors[-1],"上一次请求未成功")
            request[-1]=dict(request[-1],content=request[-1]["content"]+
                f"\n重新排序。{reason}。按相关性从高到低只返回 ranked_indices 字段，恰好 {top_k} 个互不相同的整数，每个编号至多出现一次，取值 1 至 {offered}。")
        try:
            obj=call_llm_json(request,sample_id=f"{sid}:rank-{attempt+1}",max_tokens=max_tokens if reasoning else 192,
                              timeout=timeout if reasoning else (45 if think and fallback_budget_s is not None else 145),
                              enable_thinking=reasoning, simulate=simulate,allow_repair=False,deadline=attempt_deadline,
                              ranking=(offered,top_k),use_schema="unsupported" not in errors)
            if isinstance(obj,dict) and obj.get("simulated") is True and (
                    simulate or (simulate is None and os.getenv("LLM_SIMULATE")=="1")):
                return [],["simulated"]
            error=_ranking_error(obj,offered,top_k)
            if not error:
                return [shortlist[i-1]["track_id"] for i in obj["ranked_indices"]],errors
        except (RuntimeError,ValueError,TimeoutError,TypeError) as exc:
            last_exc = exc
            error=failure_kind(exc)
        errors.append(error)
    if (not simulate and os.getenv("B01_STRICT_NO_FALLBACK") == "1"
            and len(errors) >= 2 and all(e == "transport" for e in errors)):
        raise RuntimeError(f"[{sid}] Hub 服务连接连续中断 (transport)，中止以防静默降级为纯 Stage B") from last_exc
    return [],errors


def _fusion_bonus(sb,rank,count,margin,adaptive=False, *, think=False, spread=.06):
    """Apply only a bounded soft vote after non-negotiable ordering constraints."""
    limit=min(.18, max(.04, .35 * spread)) if think else min(.07,.15*sb)
    if adaptive:
        limit*=.35+.65*math.exp(-max(0.,margin)/.03)
    return limit*(1.-rank/max(1,count-1))


def _focused_messages(corpus, items, text, parsed):
    """Give the second pass full compact measured evidence for every event, region dwell, and global bound."""
    count = len(items)
    has_regions = bool(parsed.region_relations)
    has_global = any(v is not None for v in (parsed.global_alt_min, parsed.global_alt_max,
                                             parsed.global_spd_min, parsed.global_spd_max)) or bool(parsed.speed_modifier)
    system = _RERANK_SYSTEM_PROMPT + f"复核同组候选。输出1至{count}的完整排列。"
    lines = [f"查询：{text}\ntop_k={count}。列为索引、Stage B、[time_score,region,dwell,behavior,relation,range,modifier]分、"
             "planar_support、区域停留详情(无则null)、全局[alt_p05,alt_p95,spd_p05,spd_p95](无则null)、逐事件证据。"
             "事件列为start_s,end_s,match_weight,primary,delta_alt,delta_spd,step_count,purity,max_jump,"
             "rate_active_p85,plateau_frac,longest_plateau_s,climb_angle_p85_deg,obs_frac,event_range,"
             "straightness,net_turn_deg,abs_turn_deg,mean_spd。阶梯指标按事件维度。事件顺序："
             + "、".join(e.canonical_label for e in parsed.events)]
    for i, item in enumerate(items, 1):
        idx = item["track_idx"]
        events = []
        for event in parsed.events:
            seg = item["assigned"].get(event.event_id)
            if not seg:
                events.append(None)
                continue
            a, b = seg["start_rel_t"], seg["end_rel_t"]
            kin = item["kinematics"].get(event.event_id) or compute_segment_kinematics(
                corpus.tracks[idx], a, b)
            rate_key = "climb_rate_active_p85" if event.layer == "alt" else "accel_active_p85"
            front_keys = ("delta_alt", "delta_spd", "step_count_" + event.layer, "staircase_purity_" + event.layer,
                          "max_step_jump_" + event.layer, rate_key, "plateau_frac_" + event.layer,
                          "longest_plateau_s_" + event.layer, "climb_angle_p85_deg" if event.layer == "alt" else "")
            tail_keys = ("straightness", "net_turn_deg", "abs_turn_deg", "mean_spd")
            obs_frac = seg.get("observed_fraction")
            ev_range = item["event_ranges"].get(event.event_id) if _has_during_range(event) else None
            events.append([round(a, 2), round(b, 2), round(seg["match_weight"], 3), int(seg["primary_match"]),
                           *(round(float(v), 3) if k and (v := kin.get(k)) is not None and math.isfinite(v) else None
                             for k in front_keys),
                           round(float(obs_frac), 3) if obs_frac is not None else None, ev_range,
                           *(round(float(v), 3) if (v := kin.get(k)) is not None and math.isfinite(v) else None
                             for k in tail_keys)])
        sub = [item["subscores"][k] for k in ("time", "region", "dwell", "behavior", "relation", "range", "modifier")]
        reg_det = item.get("region_detail") if has_regions else None
        glob_stats = ([round(float(col[idx]), 1) if np.isfinite(col[idx]) else None
                       for col in (corpus.alt_p05, corpus.alt_p95, corpus.spd_p05, corpus.spd_p95)]
                      if has_global else None)
        row = [i, round(item["stage_b_score"], 5), sub, item["planar_support"], reg_det, glob_stats, events]
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    content = "\n".join(lines)
    if len((system + content).encode()) + 1792 > int(os.getenv("B01_CONTEXT_TOKENS", "24576")):
        return []
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def _run_epoch_deadline():
    """Return global run deadline in monotonic seconds, or None if unset."""
    run_epoch = os.getenv("B01_RUN_DEADLINE_EPOCH", "").strip()
    if not run_epoch:
        return None
    try:
        return time.monotonic() + (float(run_epoch) - time.time())
    except ValueError:
        return None


def _shared_think_deadline(think_deadline):
    """Enforce run-wide wall-clock cap, Task 2 think budget, and optional Pass 2 cutoff."""
    deadline = think_deadline
    if deadline is None:
        budget_s = os.getenv("B01_TASK2_THINK_BUDGET_S") or os.getenv("B01_RANK_THINK_BUDGET_S") or "5400"
        try:
            deadline = time.monotonic() + float(budget_s)
        except ValueError:
            deadline = time.monotonic() + 5400.
    run_epoch = os.getenv("B01_RUN_DEADLINE_EPOCH")
    if run_epoch:
        try:
            deadline = min(deadline, time.monotonic() + (float(run_epoch) - time.time()))
        except ValueError:
            pass
    return deadline


def _pass2_deadline(think_deadline):
    """Respect both the shared reasoning cutoff and an optional earlier verification cutoff."""
    deadline = _shared_think_deadline(think_deadline)
    cutoff = os.getenv("B01_TASK2_PASS2_DEADLINE")
    if cutoff:
        try:
            deadline = min(deadline, float(cutoff))
        except ValueError:
            return 0.
    return deadline


def retrieve_for_question(
    question: dict,
    corpus: TrackCorpusIndex,
    *,
    simulate: bool | None = None,
    think_deadline: float | None = None,
) -> dict:
    """Execute full Stage A (parse) -> Stage B (neural/Allen score) -> Stage C (LLM rerank) for one query."""
    sid = question["样本编号"]
    top_k = int(question["top_k"])
    if not 1 <= top_k <= len(corpus.valid_track_ids):
        raise ValueError("top_k must be positive and cannot exceed the number of distinct tracks")
    query_text = get_query_text(question)
    if simulate is None:
        simulate = os.getenv("LLM_SIMULATE") == "1"
    pass2_deadline = _pass2_deadline(think_deadline)

    # Stage A: Hub LLM structured query parsing
    parsed = parse_retrieval_query(question, simulate=simulate)

    # Stage B: Candidate pre-selection + neural/Allen continuous soft scoring
    min_pool = max(25, top_k + 12)
    cand_indices, dwell_cache = _select_candidate_pool(corpus, question, parsed, min_pool=min_pool)
    duration_ranking = parsed.rank_by_union_duration and bool(parsed.events)
    duration_only = (duration_ranking and not (parsed.transitions or parsed.overlaps or parsed.speed_modifier)
                     and all(r.relation in ("pass_through", "not_pass_through") for r in parsed.region_relations)
                     and all(v is None for v in (parsed.global_alt_min, parsed.global_alt_max,
                                                 parsed.global_spd_min, parsed.global_spd_max))
                     and not any(e.modifiers or e.min_duration_s or _has_during_range(e) for e in parsed.events)
    )
    if duration_only:
        def duration_key(idx: int) -> tuple:
            """Order eligible tracks by the stated union duration and deterministic ID tie-break."""
            spatial_ok = all(bool(dwell_cache.get(r.region_id, {}).get(idx)) == (r.relation != "not_pass_through")
                             for r in parsed.region_relations)
            time_score = _score_time(corpus, idx, parsed, graded=True)
            return (not (spatial_ok and _time_hard_ok(parsed, time_score)), -time_score,
                    -_matched_union_seconds(corpus.semantics[idx], parsed.events), corpus.track_ids[idx])

        selected = heapq.nsmallest(top_k, cand_indices, key=duration_key)
        return {"样本编号": sid, "结果": [{"序号": rank, "航迹编号": corpus.track_ids[i]}
                                      for rank, i in enumerate(selected, 1)]}

    # Once all objective constraints are met, explicit duration order outranks soft scores.
    use_duration = duration_ranking and not (parsed.speed_modifier or any(e.modifiers for e in parsed.events))

    def rank_key(item, score):
        """Share eligibility, duration order and deterministic tie breaks across both ranking stages."""
        duration = item["union_duration"] if use_duration and item["complete"] else 0.
        return (*_quality_groups(item), -duration, -score, -item["stage_b_score"], -item["union_duration"], item["track_id"])

    def score_candidates():
        """Evaluate all eligible tracks while retaining only shortlist evidence."""
        for idx in cand_indices:
            t_sc = _score_time(corpus, idx, parsed, graded=True)
            reg_d = {rid: cmap.get(idx, []) for rid, cmap in dwell_cache.items()}
            item = _evaluate_track_against_query(corpus, idx, parsed, reg_d, t_sc)
            item["union_duration"] = 0.0
            if (duration_ranking and item["hard_ok"] and item["relation_ok"]
                    and all(item["assigned"].get(e.event_id) is not None for e in parsed.events)):
                item["union_duration"] = _matched_union_seconds(corpus.semantics[idx], parsed.events)
            item["stage_b_score"] = _refine_score(item, parsed)
            yield item

    candidates = _candidate_union(score_candidates(),rank_key,max(96,top_k))
    for item in candidates:
        item["planar_support"] = _physical_support(item, parsed, corpus.tracks[item["track_idx"]])
        if parsed.transitions:
            item["stage_b_score"] *= .82+.18*_handoff_support(
                corpus.tracks[item["track_idx"]],parsed,item["assigned"])
        if item["planar_support"]:
            item["stage_b_score"] *= .96+.04*min(item["planar_support"])
    shortlist = heapq.nsmallest(max(32,top_k), candidates, key=lambda x:rank_key(x,x["stage_b_score"]))

    # Stage C: Hub LLM Listwise Semantic Reranking + calibrated score fusion
    llm_order: list[str] = []
    messages = []
    offered = len(shortlist)
    think = _should_think_rerank(parsed, shortlist, top_k)
    if think and use_duration:
        # Distinct hard groups and explicit union durations already fix the
        # order. Reasoning can only affect candidates tied on both keys.
        groups = [(_quality_groups(item), item["union_duration"] if item["complete"] else 0.)
                  for item in shortlist]
        think = len(set(groups)) < len(groups)
    if shortlist and not simulate:
        messages = _rerank_messages(corpus,shortlist,query_text,parsed,top_k,short_indices=True)
        if not messages and len(shortlist)>top_k:
            offered = top_k
            messages = _rerank_messages(corpus,shortlist[:offered],query_text,parsed,top_k,short_indices=True)
    errors=[]
    run_dl = _run_epoch_deadline()
    shared_deadline = (_shared_think_deadline(think_deadline)
                       if think_deadline is not None or os.getenv("B01_RUN_DEADLINE_EPOCH")
                       or os.getenv("B01_TASK2_THINK_BUDGET_S") or os.getenv("B01_RANK_THINK_BUDGET_S") else None)
    if messages:
        now = time.monotonic()
        if run_dl is not None and run_dl - now < 10.:
            errors = ["deadline"]
        else:
            if shared_deadline is not None and shared_deadline - now < 45.:
                think = False
            if think:
                p1_deadline = min(now + 300., shared_deadline) if shared_deadline is not None else None
            else:
                p1_deadline = min(now + 60., run_dl) if run_dl is not None else (now + 60.)
            llm_order,errors=_ask_ranking(messages,sid,shortlist,offered,top_k,simulate,think=think,
                                          deadline=p1_deadline,fallback_budget_s=45.,run_deadline=run_dl)
    elif not simulate:
        errors=["budget"]
    boundary=min(top_k,10)-1
    if len(shortlist)>boundary+1 and _quality_groups(shortlist[boundary])==_quality_groups(shortlist[boundary+1]):
        margin=shortlist[boundary]["stage_b_score"]-shortlist[boundary+1]["stage_b_score"]
    else:
        margin=0.
    llm_rank_map = {tid: rank for rank, tid in enumerate(llm_order)}
    bonuses = {}
    spread_by_group = {}
    for qg, group in itertools.groupby(shortlist, key=_quality_groups):
        peers = list(group)
        scores = [x["stage_b_score"] for x in peers]
        spread = min(.25, max(.06, max(scores) - min(scores)))
        spread_by_group[qg] = spread
        for item in peers:
            tid = item["track_id"]
            bonuses[tid] = (_fusion_bonus(item["stage_b_score"], llm_rank_map[tid], len(llm_order), margin,
                                          adaptive=True, think=think, spread=spread)
                            if tid in llm_rank_map else 0.)

    def fused_key(item):
        return rank_key(item, item["stage_b_score"] + bonuses[item["track_id"]])

    pass1_ranked = sorted(shortlist, key=fused_key)
    leading_group = _quality_groups(pass1_ranked[0])
    leading = [x for x in pass1_ranked if _quality_groups(x) == leading_group]
    spread = spread_by_group[leading_group]
    first = pass1_ranked[0]["track_id"]
    pass2_used = False
    pass2_errors = []
    # A requested duration order is also immutable. Only verify ties at its leading edge.
    if use_duration and leading[0]["complete"]:
        leading = [x for x in leading if x["union_duration"] == leading[0]["union_duration"]]
    # Require real event evidence and uncertainty before launching focused Pass 2.
    # Reorder STRICTLY inside the leading focus slots so non-focused candidates can never shift.
    if (not simulate and think and bool(parsed.events) and len(leading) >= 2
            and pass2_deadline - time.monotonic() >= 45.
            and (leading[0]["stage_b_score"] - leading[1]["stage_b_score"] < .055
                 or sum(not _quality_groups(x)[0] for x in shortlist) < 3
                 or parsed.overlaps or len(parsed.events) >= 3
                 or any(e.modifiers for e in parsed.events))):
        focus = leading[:6]
        count = len(focus)
        verify = _focused_messages(corpus, focus, query_text, parsed)
        if verify and pass2_deadline - time.monotonic() >= 45.:
            order, pass2_errors = _ask_ranking(verify, f"{sid}:pass2", focus, count, count, simulate,
                                               think=True, max_tokens=1536, timeout=180, deadline=pass2_deadline)
            if len(order) == count and set(order) == {x["track_id"] for x in focus}:
                pass2_used = True
                # Strictly local blend within `focus`: map Pass 1 rank inside `focus` (0..count-1)
                # and Pass 2 rank (0..count-1) onto the same scale, then replace ONLY `focus` slots.
                p2_ranks = {tid: i for i, tid in enumerate(order)}
                p1_ranks = {x["track_id"]: i for i, x in enumerate(focus)}
                focus_scores = [x["stage_b_score"] for x in focus]
                focus_spread = min(.25, max(.06, max(focus_scores) - min(focus_scores)))
                def focus_key(item):
                    tid = item["track_id"]
                    v1 = _fusion_bonus(item["stage_b_score"], p1_ranks[tid], count, 0., think=True, spread=focus_spread)
                    v2 = _fusion_bonus(item["stage_b_score"], p2_ranks[tid], count, 0., think=True, spread=focus_spread)
                    blend = .45 * v1 + .55 * v2 if llm_order else v2
                    return rank_key(item, item["stage_b_score"] + blend)
                reordered_focus = sorted(focus, key=focus_key)
                focus_ids = {x["track_id"] for x in focus}
                slot_indices = [idx for idx, x in enumerate(pass1_ranked) if x["track_id"] in focus_ids]
                for slot_idx, item in zip(slot_indices, reordered_focus, strict=True):
                    pass1_ranked[slot_idx] = item

    # Deduplicate, validate against corpus, and guarantee exact top_k length
    final_ids: list[str] = []
    seen = set()
    for item in pass1_ranked:
        tid = item["track_id"]
        if tid in corpus.valid_track_ids and tid not in seen:
            final_ids.append(tid)
            seen.add(tid)
            if len(final_ids) == top_k:
                break
    if len(final_ids) < top_k:
        raise RuntimeError("Insufficient distinct scored candidates")
    before=[x["track_id"] for x in shortlist[:min(10,top_k)]]
    if not simulate and errors!=["simulated"]:
        metric=dict(stage="rank",sample=sid,offered=offered,k=top_k,think=think,attempted=bool(messages),
                    pass2_used=pass2_used,pass2_top1_changed=first!=final_ids[0],pass2_errors=pass2_errors,
                    errors=errors,valid=bool(llm_order),repaired=bool(errors and llm_order),
                    top1_changed=before[0]!=final_ids[0],order_changed=before!=final_ids[:10],
                    replaced=len(set(before)-set(final_ids[:10])))
        emit_line("[METRIC] "+json.dumps(metric,ensure_ascii=False))

    return {
        "样本编号": sid,
        "结果": [{"序号": rank, "航迹编号": tid} for rank, tid in enumerate(final_ids[:top_k], 1)],
    }


def solve_task2_dataset(
    questions: list[dict],
    csv_path: Path | str,
    segmenter: TrajectorySegmenter,
    *,
    corpus: TrackCorpusIndex | None = None,
    max_workers: int | None = None,
    simulate: bool | None = None,
    on_result=None,
) -> list[dict]:
    """Precompute the 15k track corpus index once and concurrently solve all Task 2 queries."""
    if not questions:
        return []
    think_deadline = _shared_think_deadline(None)
    idx_corpus = corpus if corpus is not None else TrackCorpusIndex.from_csv(csv_path, segmenter)

    def _worker(q: dict) -> dict:
        """Run one query against the shared read-only track features and polygon cache."""
        result=retrieve_for_question(q, idx_corpus, simulate=simulate, think_deadline=think_deadline)
        if on_result is not None:
            on_result(result)
        return result

    return batch_execute(questions, _worker, max_workers=max_workers)
