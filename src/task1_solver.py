"""Build Task 1 evidence from cleaned observations and delegate the choice to the Hub."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime, timedelta
from itertools import combinations
from math import isclose
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

if __package__:
    from . import geo_engine, neural_segmenter, physics_segmenter, prompts
    from .common import PRINT_LOCK as _PRINT_LOCK, emit_line, get_query_text
    from .llm_client import batch_execute, call_llm_json, failure_kind
    from .track_cleaner import CleanTrack, _ground_fixes, clean_track_from_json
else:
    import geo_engine
    import neural_segmenter
    import physics_segmenter
    import prompts
    from common import PRINT_LOCK as _PRINT_LOCK, emit_line, get_query_text
    from llm_client import batch_execute, call_llm_json, failure_kind
    from track_cleaner import CleanTrack, _ground_fixes, clean_track_from_json

if TYPE_CHECKING:
    if __package__:
        from .adsb_phase_net import ADSBPhaseSegmenter
        from .neural_segmenter import TrajectorySegmenter
    else:
        from adsb_phase_net import ADSBPhaseSegmenter
        from neural_segmenter import TrajectorySegmenter


_LOG = logging.getLogger(__name__)
_THINKING_TOKENS = 3072
_OPTIONS = re.compile(r"(?m)^[ \t]*([A-D])[.．、:：)）][ \t]*")
_NUM = r"-?\d+(?:\.\d+)?"
_CLOCK = re.compile(r"(?:(\d{1,2})日)?(\d{1,2})时(\d{1,2})分(?:(\d+(?:\.\d+)?)秒)?")
_STANDALONE_CLOCK_TOL = 30.0
_JOIN = r"(?:至|到|[-–—~～])"
_TRACK_END = r"(?:航迹|轨迹|航程)?(?:终点|结束)"
_REL = re.compile(rf"相对时刻\s*({_NUM})\s*(?:秒?\s*{_JOIN}\s*({_NUM})\s*)?秒")
_HEADS = ("planar", "alt", "spd")
_SEQ_ALIASES = {
    "planar": {"航路巡航": "直线飞行", "巡航": "直线飞行", "直线": "直线飞行", "平飞": "直线飞行",
               "盘旋": "盘旋绕飞", "盘旋机动": "盘旋绕飞", "8字形机动": "八字绕飞",
               "8字绕飞": "八字绕飞", "8字形绕飞": "八字绕飞", "跑道形机动": "跑道巡逻",
               "跑道形巡逻": "跑道巡逻", "跑道机动": "跑道巡逻"},
    "alt": {"定高": "巡航保持", "平飞": "巡航保持", "高度稳定": "巡航保持",
            "阶梯上升": "阶梯型上升", "阶梯下降": "阶梯型下降"},
    "spd": {"定速": "速度保持", "匀速": "速度保持", "等速": "速度保持", "恒速": "速度保持",
            "速度稳定": "速度保持", "阶梯加速": "阶梯型加速", "阶梯减速": "阶梯型减速"},
}
_SEQ_COARSE = {"阶梯型上升": "爬升", "阶梯型下降": "下降", "阶梯型加速": "加速", "阶梯型减速": "减速"}
_SEQ_WORDS = re.compile("|".join(map(re.escape, sorted(
    {term for head in _HEADS for term in (*neural_segmenter.HEADS[head], *_SEQ_ALIASES[head])},
    key=lambda term: (-len(term), term)))))
_SEQ_BREAK = re.compile(r"阶段\s*\d+\s*[：:]|->|[→—–；;、，,]|(?:随后|接着|最后|然后|再)")
_SEQ_AXES = {
    "planar": r"平面|轨迹层|飞行形态|飞行方式|航迹形态|机动过程",
    "alt": r"高度|垂直|升降",
    "spd": r"速度",
}
_SEQ_KINEMATICS = {
    "planar": ("straightness", "net_turn_deg", "abs_turn_deg"),
    "alt": ("delta_alt", "step_count_alt"),
    "spd": ("delta_spd", "step_count_spd"),
}
_BUILDERS = {
    "1A": prompts.build_task1_narrative_messages, "1B": prompts.build_task1_seq_messages,
    "1C": prompts.build_task1_region_rules_messages, "1D": prompts.build_task1_region_messages,
}


def _split_question(text: str) -> tuple[str, dict[str, str]]:
    """Separate the stem before looking for region names or option timestamps."""
    parts = _OPTIONS.split(text)
    options = dict(zip(parts[1::2], parts[2::2], strict=True))
    if set(options) != set("ABCD"):
        raise ValueError("Task 1 requires four labeled options")
    return parts[0], options


def _targets(regions: list[dict], stem: str) -> list[dict]:
    """Keep explicitly named polygons in their original tie-breaking order."""
    selected = []
    for region in regions:
        name = re.sub(r"^区域\s*", "", region["区域编号"])
        if re.search(rf"区域\s*{re.escape(name)}(?![A-Za-z0-9_])", stem, re.I):
            selected.append(region)
    return selected or regions


def _utc(track: CleanTrack, t: float) -> str:
    """Display UTC day and time without losing the questions' fractional seconds."""
    stamp = datetime.fromtimestamp(track.start_epoch + t, UTC)
    return stamp.strftime("%d日%H:%M:%S.%f").rstrip("0").rstrip(".")


def _resolve_clock(match, track: CleanTrack, after: float | None = None) -> float:
    """Choose the nearest matching calendar date to the observed UTC span."""
    day, hour, minute, second = match.groups()
    clock = int(hour) * 3600 + int(minute) * 60 + float(second or 0)
    start = datetime.fromtimestamp(track.start_epoch, UTC)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    lo, hi = (track.rel_t[[0, -1]] if track.rel_t.size else (0., 0.))
    # Adjacent months handle month/year rollover and explicitly named out-of-span days.
    margin = 32 if day else 1
    candidates = []
    for offset in range(int(lo // 86400) - margin, int(hi // 86400) + margin + 1):
        date = midnight + timedelta(days=offset)
        if day and date.day != int(day):
            continue
        t = round((date - start).total_seconds() + clock, 6)
        candidates.append(t)
    if not candidates:
        raise ValueError(f"Invalid UTC day in {match[0]}")
    return min(candidates, key=lambda t: (max(lo - t, t - hi, 0),
                                          after is not None and t < after,
                                          abs(t - (after if after is not None else lo))))


def _clock_tol(match) -> float:
    """Half-width rounding tolerance matching the displayed second precision."""
    sec = match.group(4)
    if not sec or "." not in sec:
        return 0.5
    decimals = len(sec.split(".", 1)[1])
    return 0.5 * (10.0 ** -decimals)


def _mentioned_windows(options: dict, track: CleanTrack) -> list[tuple[float, float, float, float]]:
    """Collect explicit ranges, chronological prose links and unpaired clocks."""
    if not track.rel_t.size:
        return []
    lo, hi = map(float, track.rel_t[[0, -1]])
    explicit, implied, clocks_seen = {}, {}, {}
    for option in options.values():
        clocks = [m for m in _CLOCK.finditer(option) if not re.search(
            r"(?:持续|累计|共计|耗时|用时|时长为)\s*(?:约)?\s*$", option[max(0, m.start()-12):m.start()])]
        previous = None
        range_start = None
        for i, m in enumerate(clocks):
            t, tol = _resolve_clock(m, track), _clock_tol(m)
            current_range_start = None
            if previous is not None:
                prev_match, prev_t, prev_tol = previous
                link = option[prev_match.end():m.start()]
                if (range_start is not None and re.fullmatch(r"\s*约\s*", link)
                        and abs(t - (prev_t - range_start)) <= 5.0):
                    continue
                if "。" not in link:
                    t = _resolve_clock(m, track, after=prev_t)
                    if re.fullmatch(rf"\s*{_JOIN}\s*(?:约)?\s*", link):
                        if prev_t <= t:
                            explicit[prev_t, t] = (prev_tol, tol)
                            current_range_start = prev_t
                    elif prev_t < t:
                        implied[prev_t, t] = (prev_tol, tol)
            prefix = option[:m.start()]
            if rel := re.search(rf"(?<![\d.分时])({_NUM})\s*秒?\s*{_JOIN}\s*(?:约)?$", prefix):
                # Some options mix a bare relative second with a UTC endpoint.
                if not any(c.end() > rel.start(1) for c in clocks[:i]):
                    a = float(rel[1])
                    if a <= t:
                        explicit[a, t] = (0.05, tol)
                        current_range_start = a
            next_clock = clocks[i + 1].start() if i + 1 < len(clocks) else len(option)
            if t <= hi and re.match(rf"[^；;。\n]*?{_JOIN}\s*{_TRACK_END}", option[m.end():next_clock]):
                explicit[t, hi] = (tol, 0.05)
            clocks_seen[t] = min(tol, clocks_seen.get(t, tol))
            previous = m, t, tol
            range_start = current_range_start
    ranges = explicit.copy()
    for bounds, tolerance in implied.items():
        ranges.setdefault(bounds, tolerance)
    covered = {t for bounds in ranges for t in bounds}
    valid_t = track.rel_t[~track.pos_outlier]
    for t, tol in clocks_seen.items():
        if t in covered:
            continue
        if t < lo - _STANDALONE_CLOCK_TOL or t > hi + _STANDALONE_CLOCK_TOL:
            ranges.setdefault((t, t), (tol, tol))
            continue
        center = float(np.clip(t, lo, hi))
        left = valid_t.searchsorted(center - 15.0, side="left")
        right = valid_t.searchsorted(center + 15.0, side="right")
        half_width = 30.0 if right - left < 2 else 15.0
        ranges.setdefault((max(lo, center - half_width), min(hi, center + half_width)), (tol, tol))
    return [(a, b, *ranges[a, b]) for a, b in list(ranges)[:24]]


def _labels(summary: dict) -> dict:
    """Return duration-dominant neural labels in a fixed layer order."""
    return {head: summary[head]["dominant_label"] for head in _HEADS}


def _joint(sem: dict, start: float, end: float) -> list[dict]:
    """Split at every clipped neural boundary and retain simultaneous layer states."""
    clipped = neural_segmenter.summarize_window_semantics(sem, start, end)
    edges = {start, end}
    for head in _HEADS:
        for row in clipped[head]["intervals"]:
            edges.update((row["start_rel_t"], row["end_rel_t"]))
    timeline = []
    edges = sorted(edges)
    for a, b in zip(edges, edges[1:] if start < end else edges):
        middle = (a + b) / 2
        active = [_segment_at(clipped[head]["intervals"], middle) or {} for head in _HEADS]
        states = {head: row.get("label") for head, row in zip(_HEADS, active, strict=True)}
        if a < b or any(states.values()):
            timeline.append(dict(start_rel_t=a, end_rel_t=b, **states, second_choices=[
                (row.get("second_label"), row.get("second_prob", 0.0)) for row in active
            ]))
    return timeline


def _merge_joint_pair(rows: list[dict], left: int) -> None:
    """Represent two adjacent rows by the longer observed state over their full span."""
    first, second = rows[left:left + 2]
    dominant = max((first, second), key=lambda row: row["end_rel_t"] - row["start_rel_t"])
    rows[left:left + 2] = [dict(dominant, start_rel_t=first["start_rel_t"], end_rel_t=second["end_rel_t"])]


def _smooth_joint(rows: list[dict]) -> list[dict]:
    """Absorb short transition slivers and join newly adjacent identical states."""
    rows = list(rows)
    while len(rows) > 1:
        durations = [row["end_rel_t"] - row["start_rel_t"] for row in rows]
        i = min(range(len(rows)), key=durations.__getitem__)
        if durations[i] >= 30.0:
            break
        neighbors = range(max(0, i - 1), min(len(rows), i + 2))
        neighbor = max((j for j in neighbors if j != i), key=durations.__getitem__)
        _merge_joint_pair(rows, min(i, neighbor))
    merged: list[dict] = []
    for row in rows:
        merged.append(row)
        if len(merged) > 1 and all(merged[-2][head] == row[head] for head in _HEADS):
            _merge_joint_pair(merged, len(merged) - 2)
    return merged


def _compact_joint_timeline(timeline: list[dict], max_rows: int = 12) -> list[dict]:
    """Fit the prompt by merging short adjacent spans without dropping elapsed time."""
    rows = list(timeline)
    while len(rows) > max_rows:
        left = min(range(len(rows) - 1), key=lambda i: rows[i + 1]["end_rel_t"] - rows[i]["start_rel_t"])
        _merge_joint_pair(rows, left)
    return rows


def _sequence_head(stem: str, options: dict[str, str]) -> str | None:
    """Identify the requested axis from the stem, then use unambiguous option labels."""
    if re.search(r"联合|三个维度|三层", stem):
        return None
    explicit = [head for head, pattern in _SEQ_AXES.items() if re.search(pattern, stem)]
    if explicit:
        return explicit[0] if len(explicit) == 1 else None
    terms = set(_SEQ_WORDS.findall(" ".join(options.values())))
    compatible = [
        head for head in _HEADS
        if terms and terms <= (set(neural_segmenter.HEADS[head]) | _SEQ_ALIASES[head].keys())
    ]
    return compatible[0] if len(compatible) == 1 else None


def _motion_metrics(track: CleanTrack, ix: np.ndarray, *, smooth_positions: bool = False, spans=None) -> dict:
    """Measure within-window motion with clockwise-positive turns on moving fixes."""
    x, y = track.x_m[ix], track.y_m[ix]
    if smooth_positions:
        x[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
        y[1:-1] = 0.25 * y[:-2] + 0.5 * y[1:-1] + 0.25 * y[2:]
    dx, dy = np.diff(x), np.diff(y)
    lengths = np.hypot(dx, dy)
    path = float(lengths.sum())
    displacement = float(np.hypot(dx.sum(), dy.sum()))
    fast = track.spd_valid[ix] & (track.spd[ix] > 1.0)
    step_motion = (lengths > 3.0) | fast[1:]
    directions = np.degrees(np.arctan2(dx, dy)) % 360.0
    if spans is not None:
        # Share interior chords across DP intervals, restoring each unsmoothed endpoint.
        angles = np.where(step_motion & (lengths > 0.), directions, np.nan)
        return _span_motion(track, ix, spans, x, y, lengths, angles, fast)
    headings = np.r_[np.nan, np.where(step_motion & (lengths > 0.0), directions, np.nan)][:ix.size]
    if not smooth_positions:
        moving = np.r_[False, step_motion][:ix.size] | fast
        measured = track.hdg_valid[ix] & moving
        headings[measured] = track.hdg[ix[measured]] % 360.0
    changes = (np.diff(headings) + 180.0) % 360.0 - 180.0
    turns = changes[np.isfinite(changes)]
    headings = headings[np.isfinite(headings)]
    east, north = np.sin(np.radians(headings)).sum(), np.cos(np.radians(headings)).sum()
    return {
        "path_dist_km": path / 1000.0 if ix.size else None,
        "displacement_km": displacement / 1000.0 if ix.size else None,
        "span_km": float(np.hypot(np.ptp(x), np.ptp(y))) / 1000.0 if ix.size else None,
        "max_ground_speed_ms": float(np.max(lengths / np.diff(track.rel_t[ix]))) if lengths.size else None,
        "straightness": displacement / path if path else 0.0,
        "hdg_start": float(headings[0]) if headings.size else None,
        "hdg_end": float(headings[-1]) if headings.size else None,
        "mean_heading_deg": float(np.degrees(np.arctan2(east, north)) % 360.0) if np.hypot(east, north) > 1e-8 else None,
        "net_turn_deg": float(turns.sum()),
        "abs_turn_deg": float(np.abs(turns).sum()),
        "pos_turn_deg": float(turns[turns > 0.0].sum()),
        "neg_turn_deg": float(turns[turns < 0.0].sum()),
    }


def _block_summaries(track: CleanTrack, ix: np.ndarray, cuts: np.ndarray) -> list[dict]:
    """Summarize observed end medians, fitted trends, and smoothed planar geometry."""
    blocks = []
    for a_i, b_i in zip(cuts[:-1], cuts[1:]):
        sub = ix[a_i:b_i + 1]
        t0, t1 = map(float, track.rel_t[sub[[0, -1]]])
        kin = _motion_metrics(track, sub, smooth_positions=True)
        block = {
            "t0": t0, "t1": t1, "n_pts": sub.size,
            "straightness": kin["straightness"],
            "net_turn_deg": kin["net_turn_deg"],
            "abs_turn_deg": kin["abs_turn_deg"],
        }
        for name, slope_key in (("alt", "alt_slope_ms"), ("spd", "spd_slope_ms2")):
            valid = sub[getattr(track, f"{name}_valid")[sub]]
            observed = getattr(track, name)[valid]
            edge_count = min(3, (observed.size + 1) // 2)
            block[f"{name}_start"] = float(np.median(observed[:edge_count])) if edge_count else None
            block[f"{name}_end"] = float(np.median(observed[-edge_count:])) if edge_count else None
            slope = None
            if observed.size >= 2:
                t = track.rel_t[valid]
                centered = t - t.mean()
                slope = float(np.dot(centered, observed - observed.mean()) / np.dot(centered, centered))
            block[slope_key] = slope
        blocks.append(block)
    return blocks


def _point_blocks(track: CleanTrack, n_blocks: int) -> list[dict]:
    """Summarize equal-point-count blocks so dense early fixes stay represented."""
    ix = np.flatnonzero(~track.pos_outlier)
    if ix.size < 2:
        return []
    cuts = np.linspace(0, ix.size - 1, min(n_blocks, ix.size - 1) + 1, dtype=int)
    return _block_summaries(track, ix, cuts)


def _early_time_blocks(track: CleanTrack, frac: float = 0.35, n_blocks: int = 4) -> list[dict]:
    """Summarize fine elapsed-time windows over the early portion of the track for joint 1B."""
    ix = np.flatnonzero(~track.pos_outlier)
    if ix.size < 4:
        return []
    t_start, t_end = float(track.rel_t[ix[0]]), float(track.rel_t[ix[-1]])
    span = t_end - t_start
    if span <= 0:
        return []
    early_end = t_start + span * frac
    early_ix = ix[track.rel_t[ix] <= early_end + 1e-6]
    if early_ix.size < 2:
        early_ix = ix[:4]
    n_cuts = min(n_blocks, early_ix.size - 1) + 1
    targets = np.linspace(t_start, early_end, n_cuts)
    cuts = np.searchsorted(track.rel_t[early_ix], targets).clip(max=early_ix.size - 1)
    cuts[-1] = early_ix.size - 1
    # Empty elapsed-time bins carry no observation. Keep the remaining time
    # boundaries distinct from the equal-point grid on irregular tracks.
    cuts = np.unique(cuts)
    return _block_summaries(track, early_ix, cuts)


def _distinguish_planar_cruise(options: dict[str, str] | None) -> bool:
    """Return True when options explicitly contrast standalone '巡航' with '直线飞行'."""
    return any({"巡航", "直线飞行"} <= set(_SEQ_WORDS.findall(option)) for option in (options or {}).values())


def _local_vertical_rates(t: np.ndarray, alt: np.ndarray, half_win_s: float = 45.0) -> np.ndarray:
    """Compute local vertical rates (m/s) without bridging time gaps or plateau ground jumps."""
    n = int(t.size)
    vr = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return vr
    # Split into contiguous blocks without >120s time gaps or abrupt >400m ADS-B ground-flag jumps.
    dt = np.diff(t)
    da = np.abs(np.diff(alt))
    ground_jump = (dt <= 30.0) & (da > 400.0) & (np.minimum(alt[:-1], alt[1:]) <= 50.0)
    breaks = np.flatnonzero((dt > 120.0) | ground_jump) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n]
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        tb, ab = t[s:e], alt[s:e]
        for k in range(e - s):
            tk = tb[k]
            lo = int(np.searchsorted(tb, tk - half_win_s, side="left"))
            hi = int(np.searchsorted(tb, tk + half_win_s, side="right")) - 1
            if hi <= lo:
                lo = max(0, k - 1)
                hi = min(e - s - 1, k + 1)
            span = tb[hi] - tb[lo]
            if span > 0:
                vr[s + k] = (ab[hi] - ab[lo]) / span
    return vr


def _observed_profile(track: CleanTrack, a: float, b: float, max_pts: int = 10) -> list[list[float | None]]:
    """Return compact [t_rel, alt_m, spd_ms, vr_ms] observations inside [a, b]."""
    ix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= a - 1e-6) & (track.rel_t <= b + 1e-6))
    if not ix.size:
        return []
    alt_ix = ix[track.alt_valid[ix]]
    vr_by_idx: dict[int, float] = {}
    if alt_ix.size >= 2:
        vrs = _local_vertical_rates(track.rel_t[alt_ix], track.alt[alt_ix])
        for idx_i, rate in zip(alt_ix, vrs):
            if np.isfinite(rate):
                vr_by_idx[int(idx_i)] = float(rate)
    anchors = {int(ix[0]), int(ix[-1])}
    if alt_ix.size:
        anchors.add(int(alt_ix[int(np.argmin(track.alt[alt_ix]))]))
        anchors.add(int(alt_ix[int(np.argmax(track.alt[alt_ix]))]))
    spd_ix = ix[track.spd_valid[ix]]
    if spd_ix.size:
        anchors.add(int(spd_ix[int(np.argmin(track.spd[spd_ix]))]))
        anchors.add(int(spd_ix[int(np.argmax(track.spd[spd_ix]))]))
    even = [int(ix[j]) for j in np.linspace(0, ix.size - 1, min(max_pts, ix.size), dtype=int)]
    chosen = sorted(anchors)
    for idx_i in even:
        if len(chosen) >= max_pts:
            break
        if idx_i not in anchors:
            chosen.append(idx_i)
            anchors.add(idx_i)
    chosen = sorted(chosen)
    if len(chosen) > max_pts:
        # Keep endpoints plus evenly distributed anchors within budget.
        keep = [chosen[0], chosen[-1]]
        mid = chosen[1:-1]
        picks = np.linspace(0, len(mid) - 1, max_pts - 2, dtype=int)
        chosen = sorted({*keep, *(mid[p] for p in picks)})
    rows = []
    for i in chosen:
        rows.append([
            round(float(track.rel_t[i]), 1),
            round(float(track.alt[i]), 1) if track.alt_valid[i] else None,
            round(float(track.spd[i]), 1) if track.spd_valid[i] else None,
            round(vr_by_idx[i], 2) if i in vr_by_idx else None,
        ])
    return rows


_STRAIGHT = {"直线飞行", "巡航"}
_MANEUVERS = {"八字绕飞", "跑道巡逻", "盘旋绕飞", "往返巡航"}


def _span(row, a, b):
    return dict(row, start_rel_t=float(a), end_rel_t=float(b), duration_s=float(b-a))


def _merge_stages(rows):
    merged = []
    for row in rows:
        if (merged and merged[-1]["label"] == row["label"]
                and row["start_rel_t"] <= merged[-1]["end_rel_t"] + 1e-6):
            merged[-1] = _span(merged[-1], merged[-1]["start_rel_t"], row["end_rel_t"])
        else:
            merged.append(row)
    return merged


def _overlay_stages(ranked, *, track=None, head=None):
    """Resolve competing intervals by priority at each boundary, preserving gaps."""
    events = {}
    for i, (_, row) in enumerate(ranked):
        a, b = row["start_rel_t"], row["end_rel_t"]
        if b > a:
            events.setdefault(a, []).append(i)
            events.setdefault(b, []).append(i)
    active, rows = set(), []
    clipped_holds = set()
    edges = sorted(events)
    for a, b in zip(edges, edges[1:]):
        active.symmetric_difference_update(events[a])
        if active:
            i = max(active, key=lambda j: (ranked[j][0], ranked[j][1].get("confidence", 0.), -j))
            source = ranked[i][1]
            if (source["label"] in ("速度保持", "巡航保持") and source["start_rel_t"] < a
                    and rows and rows[-1]["end_rel_t"] == a
                    and rows[-1]["label"] in ("加速", "减速", "爬升", "下降")):
                clipped_holds.add(a)
            rows.append(_span(source, a, b))
    rows = _merge_stages(rows)
    if not clipped_holds or track is None or head not in ("alt", "spd"):
        return rows
    valid_t = track.rel_t[~track.pos_outlier & getattr(track, head+"_valid")]
    minimum = max(45., .04 * np.ptp(track.rel_t))
    return [r for r in rows if r["start_rel_t"] not in clipped_holds or (
        r["duration_s"] >= minimum and
        valid_t.searchsorted(r["end_rel_t"], "right") - valid_t.searchsorted(r["start_rel_t"]) >= 4)]


def _split_straight_for_cruise(track: CleanTrack, seg: dict, alt_segments: list[dict]) -> list[dict]:
    """Classify sustained motion on either scalar channel using native time edges."""
    a, b = seg["start_rel_t"], seg["end_rel_t"]
    ix = np.flatnonzero(~track.pos_outlier & track.alt_valid & track.spd_valid
                        & (track.rel_t >= a) & (track.rel_t <= b))
    if len(ix) < 2:
        return [dict(seg)]
    t, h, v = track.rel_t[ix], track.alt[ix], track.spd[ix]
    dt = np.diff(t)
    moving = np.zeros_like(dt, dtype=bool)
    for values, rate, threshold in ((h, .35, 100.), (v, .055, 6.)):
        dy = np.diff(values)
        # Estimate jitter from departures from a local linear trend. Use longer
        # chords for noisy fixes so noise alone cannot make a whole leg active.
        residual = (dy[:-1]*dt[1:] - dy[1:]*dt[:-1])/(dt[:-1]+dt[1:])
        noise = float(np.median(abs(residual))) if len(residual) >= 5 else 0.
        if np.median(dt) < 12.5 and noise > rate*np.median(dt):
            mid = (t[1:]+t[:-1])/2
            left = np.maximum(0, t.searchsorted(mid-12.5, side="right")-1)
            right = np.minimum(len(t)-1, t.searchsorted(mid+12.5))
            moving |= abs(values[right]-values[left]) >= np.maximum(
                rate*(t[right]-t[left]), max(.5*threshold, 5*noise))
        else:
            moving |= abs(dy) > rate*dt
    # Bridge short glitches only between like regimes. A staircase's internal
    # shelves are part of one maneuver, not independent cruise legs.
    for row in alt_segments:
        if row["label"].startswith("阶梯型"):
            inside = (t[:-1] >= row["start_rel_t"]) & (t[1:] <= row["end_rel_t"])
            jumps = np.flatnonzero(inside & (abs(np.diff(h)) >= 120.))
            if len(jumps) >= 2 and abs(h[jumps[-1]+1]-h[jumps[0]]) >= 240.:
                moving[jumps[0]:jumps[-1]+1] = True
                if t[jumps[0]]-t[0] < 60. and t[-1]-t[jumps[-1]+1] < 60.:
                    return [dict(seg, label="直线飞行")]
    for state in (True, False):
        for i, j in _true_runs(moving == state):
            if i and j < len(dt) and t[j]-t[i] < 12.:
                moving[i:j] = moving[i-1]
    runs = []
    for i, j in _true_runs(moving):
        if t[j]-t[i] >= 25. and (abs(h[j]-h[i]) >= 100. or abs(v[j]-v[i]) >= 6.):
            runs.append((i, j, "直线飞行"))
    for i, j in _true_runs(~moving):
        if t[j]-t[i] >= 25. and np.ptp(h[i:j+1]) < 120. and np.ptp(v[i:j+1]) < 8.:
            runs.append((i, j, "巡航"))
    if len({label for _, _, label in runs}) < 2:
        label = physics_segmenter.classify_straight_vs_cruise(track, a, b)
        if any(label_ == "直线飞行" for _, _, label_ in runs):
            label = "直线飞行"
        return [dict(seg, label=label)]
    runs.sort()
    edges = [a, *[(t[left[1]]+t[right[0]])/2 for left, right in zip(runs, runs[1:])], b]
    return _merge_stages([_span(dict(seg, label=label), edges[k], edges[k+1])
                          for k, (_, _, label) in enumerate(runs)])


def _edge_ramps(track, head):
    """Recover monotone changes touching a track end without crossing a shelf or gap."""
    good = ~track.pos_outlier & getattr(track, head+"_valid")
    t, y = track.rel_t[good], getattr(track, head)[good]
    if len(t) < 3:
        return
    threshold, rate, up, down = ((120., .35, "爬升", "下降") if head == "alt"
                                 else (8., .055, "加速", "减速"))
    limit = max(35., 3*np.median(np.diff(t)))
    for step in (1, -1):
        times, values = t[::step], y[::step]
        elapsed = abs(times-times[0])
        stop = elapsed.searchsorted(450., side="right")
        dt, dy = np.diff(elapsed[:stop]), np.diff(values[:stop])
        moving = np.flatnonzero(abs(dy) > rate*dt)
        if not len(moving) and len(dy) and abs(dy.sum()) >= threshold:
            moving = np.flatnonzero(dy)
        if not len(moving) or elapsed[moving[0]] >= 15.:
            continue
        sign = np.sign(dy[moving[0]])
        last = 0
        for i in moving:
            if elapsed[i]-elapsed[last] >= 15. or dy[i]*sign < 0 or dt[i] > limit:
                break
            last = i+1
        change = values[last]-values[0]
        strong_short = elapsed[last] >= 8. and abs(change) >= 1.25*threshold
        if (last >= 2 and (elapsed[last] >= 15. or strong_short) and abs(change) >= threshold
                and abs(dy[:last]).sum() <= 1.2*abs(change) and max(dt[:last]) <= limit):
            a, b = sorted((times[0], times[last]))
            yield _span({"label": up if change*step > 0 else down, "edge_ramp": True}, a, b)


def _planar_priority(track, row, measured):
    """Reject unsupported reversals and prefer coherent loops over shuttle windows."""
    label = row["label"]
    if label in _STRAIGHT:
        if not measured:
            # A whole-track loop window can extend far past the last turn.
            ix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= row["start_rel_t"])
                                & (track.rel_t <= row["end_rel_t"]))
            if len(ix) >= 4 and _motion_metrics(track, ix, smooth_positions=True)["straightness"] >= .96:
                return 7
        return 2 if measured else 1
    if label not in _MANEUVERS:
        return 5 if label in neural_segmenter.PHASE_CLASSES else 1
    ix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= row["start_rel_t"])
                        & (track.rel_t <= row["end_rel_t"]))
    if len(ix) < 4:
        return 0
    motion = _motion_metrics(track, ix, smooth_positions=True)
    net, total = abs(motion["net_turn_deg"]), motion["abs_turn_deg"]
    if motion["straightness"] > .94 or total < 100.:
        return 0
    if label == "往返巡航":
        if net > .65*total and total >= 240.:
            return 0
        return 3
    supported = (total-net >= 260. if label == "八字绕飞" else net >= 210.)
    return (6 if measured else 4) if supported else 1


def _physics_chronological_sequence(track, sem, head, *, distinguish_cruise=False) -> list[dict]:
    """Build a disjoint measured timeline without modifying cached segmenter output."""
    key = head+"_segments"
    physics = sem.get("physics_segments") or {}
    if key not in physics:
        physics = physics_segmenter.analyze_track_physics(track)
    raw = physics[key]
    ranked = []
    if head == "planar":
        local = (sem.get("window_segments") or {}).get(head) or sem.get(key, [])
        for rows, measured in ((raw, True), (local, False)):
            for row in rows:
                priority = _planar_priority(track, row, measured)
                if priority:
                    ranked.append((priority, row))
                elif row["label"] in _MANEUVERS:
                    ranked.append((0, dict(row, label="直线飞行")))
    else:
        composite = [r for r in raw if r["label"].startswith("阶梯型") or r["label"].endswith("周期波动")]
        for row in raw:
            a, b = row["start_rel_t"], row["end_rel_t"]
            if row["label"].endswith("保持") and any(
                min(b, c["end_rel_t"])-max(a, c["start_rel_t"]) >= .8*(b-a) for c in composite
            ):
                continue
            ranked.append((4 if row in composite else 1 if row["label"].endswith("保持") else 2, row))
        for ramp in _edge_ramps(track, head):
            if not any(min(ramp["end_rel_t"], c["end_rel_t"]) > max(ramp["start_rel_t"], c["start_rel_t"])
                       for c in composite):
                ranked.append((3, ramp))
    stages = [r for r in _overlay_stages(ranked, track=track, head=head)
              if r["duration_s"] >= 15. or (r.get("edge_ramp") and r["duration_s"] >= 8.)]
    if head == "planar":
        return _expand_straights(track, stages, physics.get("alt_segments", []), distinguish_cruise)
    # Brief unclassified gaps between identical shelves are not new stages.
    # Keep the missing seconds out of the coverage used for fusion.
    merged = []
    for row in stages:
        if merged and merged[-1]["label"] == row["label"]:
            prev = merged[-1]
            covered = prev.get("covered_s", prev["duration_s"]) + row["duration_s"]
            merged[-1] = dict(_span(prev, prev["start_rel_t"], row["end_rel_t"]), covered_s=covered)
        else:
            merged.append(row)
    return merged


def _expand_straights(track, rows, alt, distinguish):
    expanded = []
    for row in rows:
        if row["label"] in _STRAIGHT:
            if distinguish:
                expanded.extend(_split_straight_for_cruise(track, row, alt))
            else:
                expanded.append(dict(row, label="直线飞行"))
        else:
            expanded.append(row)
    return _merge_stages(expanded)


def _joint_scalar_sign(track, axis, row):
    """Correct an inverted fallback trend only when multiple observed chords agree."""
    up, down, minimum = ("爬升", "下降", 120.) if axis == "alt" else ("加速", "减速", 8.)
    label = _SEQ_COARSE.get(row["label"], row["label"])
    if label not in (up, down):
        return row
    inside = (track.rel_t >= row["start_rel_t"]) & (track.rel_t <= row["end_rel_t"])
    ix = np.flatnonzero(inside & ~track.pos_outlier & getattr(track, axis+"_valid"))
    if len(ix) < 4:
        return row
    times = track.rel_t[ix]
    dy = np.diff(getattr(track, axis)[ix])[np.diff(times) <= 90.]
    change = dy.sum()
    if (len(dy) >= 3 and abs(change) >= minimum and abs(dy).sum() < 1.25*abs(change)
            and (change > 0) != (label == up)):
        return dict(row, label=up if change > 0 else down, second_label=None, second_prob=0.)
    return row


def _joint_speed_trend(track, row):
    """Recover gradual ramps hidden by a broad speed hold on a joint stage."""
    if row["spd"] != "速度保持":
        return row
    ix = np.flatnonzero(~track.pos_outlier & track.spd_valid
                        & (track.rel_t >= row["start_rel_t"]) & (track.rel_t <= row["end_rel_t"]))
    if len(ix) < 8:
        return row
    t, speed = track.rel_t[ix], track.spd[ix]
    centered = t - t.mean()
    delta = np.ptp(t) * np.dot(centered, speed - speed.mean()) / np.dot(centered, centered)
    if abs(delta) < 5. - 1e-9:
        return row
    levels = [np.median(part) for part in np.array_split(speed, 4)]
    if np.all(np.diff(levels) * np.sign(delta) >= 0.) and abs(levels[-1]-levels[0]) >= .6*abs(delta):
        return dict(row, spd="加速" if delta > 0 else "减速")
    return row


def _sequence(
    track: CleanTrack, sem: dict, head: str | None, *, distinguish_cruise: bool = False,
) -> dict:
    """Show raw observations, edge fixes, and segment kinematics for the requested axis."""
    if not sem.get("physics_segments"):
        sem = dict(sem, physics_segments=physics_segmenter.analyze_track_physics(track))
    if head is None:
        corrected = dict(sem)
        for axis in _HEADS:
            key = axis + "_segments"
            measured = _physics_chronological_sequence(track, sem, axis)
            fallback = (sem.get("window_segments") or {}).get(axis) or sem.get(key, [])
            if axis != "planar":
                fallback = [_joint_scalar_sign(track, axis, r) for r in fallback]
            corrected[key] = _overlay_stages([(2, r) for r in measured] + [(1, r) for r in fallback])
        timeline = _joint(corrected, *track.rel_t[[0, -1]]) if track.rel_t.size else []
        raw_timeline = [_joint_speed_trend(track, row) for row in _smooth_joint(timeline)]
        timeline = []
        for row in raw_timeline:
            timeline.append(row)
            if len(timeline) > 1 and all(timeline[-2][axis] == row[axis] for axis in _HEADS):
                _merge_joint_pair(timeline, len(timeline) - 2)
        return {"joint_timeline": timeline, "blocks_8": _point_blocks(track, 8),
                "time_blocks_12": _early_time_blocks(track, frac=1., n_blocks=12),
                "early_blocks_4": _early_time_blocks(track)}
    base_segs = list(sem.get(head + "_segments", ()))
    measured = _physics_chronological_sequence(track, sem, head, distinguish_cruise=distinguish_cruise)
    if head == "planar" and distinguish_cruise:
        alt = sem["physics_segments"].get("alt_segments") or sem.get("alt_segments", [])
        base_segs = _expand_straights(track, base_segs, alt, True)
    rows = []
    for row in base_segs:
        stats = neural_segmenter.compute_segment_kinematics(track, row["start_rel_t"], row["end_rel_t"])
        item = {**row, **{key: stats[key] for key in _SEQ_KINEMATICS[head]}}
        if head == "planar":
            seg_ix = np.flatnonzero(
                ~track.pos_outlier & track.alt_valid
                & (track.rel_t >= row["start_rel_t"] - 1e-6)
                & (track.rel_t <= row["end_rel_t"] + 1e-6)
            )
            if seg_ix.size:
                item["alt_start"] = float(track.alt[seg_ix[0]])
                item["alt_end"] = float(track.alt[seg_ix[-1]])
        rows.append(item)
    valid = ~track.pos_outlier
    if head != "planar":
        valid &= getattr(track, head + "_valid")
    indices = np.flatnonzero(valid)
    picks = indices[np.linspace(0, len(indices) - 1, min(10, len(indices)), dtype=int)]
    fields = ("x_m", "y_m") if head == "planar" else (head,)
    profile = [
        {"t": float(track.rel_t[i]), **{field: float(getattr(track, field)[i]) for field in fields}}
        for i in picks
    ]
    out = {
        "predicted_sequence": [r["label"] for r in rows],
        head + "_segments": rows,
        "profile_10pts": profile,
    }
    if measured and track.rel_t.size:
        duration = float(track.rel_t[-1]-track.rel_t[0])
        out["physics_sequence"] = [{k: r[k] for k in ("label", "start_rel_t", "end_rel_t", "duration_s")}
                                   for r in measured]
        out["physics_coverage"] = sum(r.get("covered_s", r["duration_s"]) for r in measured) / max(duration, 1e-6)
    if head in ("alt", "spd") and indices.size > 10:
        out["edge_fixes"] = {
            "first_5": [{"t": float(track.rel_t[i]), head: float(getattr(track, head)[i])} for i in indices[:5]],
            "last_5": [{"t": float(track.rel_t[i]), head: float(getattr(track, head)[i])} for i in indices[-5:]],
        }
    elif head == "planar" and indices.size >= 10:
        out["blocks_5"] = _point_blocks(track, 5)
    return out


def _anchor_relation(track: CleanTrack, ix: np.ndarray, anchor: tuple) -> list:
    """Measure radial distance and bearing from an airport to the window's fixes."""
    lat = np.radians(track.lat[ix])
    origin = np.radians(anchor[1])
    lon_delta = np.radians(track.lon[ix] - anchor[0])
    east = np.sin(lon_delta) * np.cos(lat)
    north = np.cos(origin)*np.sin(lat) - np.sin(origin)*np.cos(lat)*np.cos(lon_delta)
    dot = np.sin(origin)*np.sin(lat) + np.cos(origin)*np.cos(lat)*np.cos(lon_delta)
    distance = 6371.0088 * np.arctan2(np.hypot(east, north), dot)
    bearings = np.degrees(np.arctan2(east, north)) % 360
    ex, ny = east.mean(), north.mean()
    centroid_bearing = float(np.degrees(np.arctan2(ex, ny)) % 360) if np.hypot(ex, ny) > 1e-12 else None
    return [float(bearings[i]) if distance[i] > 1e-8 else None for i in (0, -1)] + [
        float(distance[0]), float(distance[-1]), float(distance[-1] - distance[0]),
        float(distance.min()), float(distance.max()), centroid_bearing,
    ]


def _window_card(
    track: CleanTrack, sem: dict, phases: list[dict], a: float, b: float,
    tol_a: float = 1e-6, tol_b: float = 1e-6,
) -> dict:
    """Measure only fixes inside this inclusive window; never fill missing scalar data."""
    if a == b and track.rel_t.size and (
        a < track.rel_t[0] - _STANDALONE_CLOCK_TOL or a > track.rel_t[-1] + _STANDALONE_CLOCK_TOL
    ):
        return {"n_points": 0, "out_of_track": True, "cited_utc": _utc(track, a)}
    # Account for both floating-point jitter and the rounding precision of displayed option clocks.
    lo, hi = a - tol_a - 1e-6, b + tol_b + 1e-6
    in_window = (track.rel_t >= lo) & (track.rel_t <= hi)
    ix = np.flatnonzero(~track.pos_outlier & in_window)
    card = dict(window_utc=[_utc(track, a), _utc(track, b)], duration_s=b - a, n_valid_points=len(ix))
    for name in ("pos", "alt", "spd"):
        card[f"outlier_{name}_count"] = int(np.count_nonzero(in_window & getattr(track, f"{name}_outlier")))
    card["spd_outlier_count"] = card["outlier_spd_count"]
    for name, quantity, rate in (("alt", "altitude", "mean_climb_rate_ms"), ("spd", "speed", "mean_accel_ms2")):
        values = getattr(track, name)
        valid = getattr(track, name+"_valid")[ix]
        valid_ix = ix[valid]
        card["missing_"+name+"_count"] = int(np.count_nonzero(~getattr(track, name+"_raw_valid")[ix]))
        observed = values[valid_ix]
        card[name+"_start"] = float(observed[0]) if observed.size else None
        card[name+"_end"] = float(observed[-1]) if observed.size else None
        card[f"delta_{name}"] = float(observed[-1] - observed[0]) if observed.size else None
        # Pair only adjacent, valid original observations for mean rates.
        paired = valid[1:] & valid[:-1] & (np.diff(ix) == 1)
        card[rate] = (float(np.diff(values[ix])[paired].sum() / np.diff(track.rel_t[ix])[paired].sum())
                      if paired.any() else None)
        for field, op in (("min", np.argmin), ("max", np.argmax)):
            extremum = None
            if observed.size:
                i = valid_ix[op(observed)]
                t = float(track.rel_t[i])
                extremum = {"value": float(values[i]), "time_rel": t, "time_utc": _utc(track, t),
                            **_phase_at(phases, sem.get("planar_segments", []), t)}
            card[f"{quantity}_{field}"] = extremum
        if name == "spd":
            speeds = (observed[0], observed[-1], observed.min(), observed.max()) if observed.size else (None,) * 4
            for field, value in zip(("start", "end", "min", "max"), speeds, strict=True):
                card[f"spd_kmh_{field}"] = 3.6 * float(value) if value is not None else None
    card.update(_motion_metrics(track, ix))
    heading = card["mean_heading_deg"]
    compass = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")
    card["compass_direction"] = compass[int((heading+22.5)//45) % 8] if heading is not None else None
    card["relative_to_anchors"] = {
        key: _anchor_relation(track, ix, anchor)
        for key, anchor in (("takeoff", track.takeoff_anchor), ("landing", track.landing_anchor))
        if anchor is not None and ix.size
    }
    clipped = neural_segmenter.summarize_window_semantics(sem, a, b)
    overlap = _clip_phases(phases, a, b)
    phase = clipped["phase"]["dominant_label"] if not sem.get("adsb_phase_segments") else None
    if overlap:
        phase = max(overlap, key=lambda row: row["duration_s"])["label"]
    card["neural_labels"] = dict(_labels(clipped), flight_phase=phase, maneuver=clipped["planar"]["dominant_label"])
    return card


def _true_runs(mask: np.ndarray) -> np.ndarray:
    """Return half-open index ranges where the mask stays true."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _ground_milestones(track: CleanTrack) -> dict:
    """Estimate ground runs and bracket observed ground/air transitions in relative seconds."""
    result = {"park": [], "taxi": [], "liftoff": None, "touchdown": None}
    usable = ~track.pos_outlier & track.alt_valid
    ix = np.flatnonzero(usable)
    if not ix.size:
        return result
    ground, ceiling = _ground_fixes(track.alt, track.spd, track.spd_valid, usable, allow_elevated=True)
    ground = ground[ix]
    if not ground.any():
        return result
    times = track.rel_t[ix]
    alt, spd = track.alt[ix], track.spd[ix]
    high = alt >= ceiling + 80.0
    for a, b in _true_runs(~ground):
        if a > 0 and b < times.size and times[b] - times[a - 1] < 15.0 and not high[a:b].any():
            ground[a:b] = True
    air = [(a, b) for a, b in _true_runs(~ground)
           if high[a:b].any() or (times[b - 1] - times[a] >= 60.0 and (alt[a:b] > ceiling).any())]
    if air:
        first_air, last_air = air[0][0], air[-1][1]
        if first_air > 0:
            result["liftoff"] = times[first_air - 1:first_air + 1].tolist()
        if last_air < times.size:
            result["touchdown"] = times[last_air - 1:last_air + 1].tolist()
    modes = np.zeros(times.size, dtype=np.int8)
    moving_on_ground = ground & track.spd_valid[ix]
    modes[moving_on_ground & (spd <= 1.0)] = 1
    modes[moving_on_ground & (spd > 1.0) & (spd <= 50.0)] = 2
    edges = np.r_[0, np.flatnonzero(np.diff(modes)) + 1, times.size]
    for a, b in zip(edges[1:-1], edges[2:-1]):
        if modes[a - 1] and modes[a - 1] == modes[b] and times[b] - times[a - 1] < 15.0 and ground[a:b].all():
            modes[a:b] = modes[b]
    for mode, label in enumerate(("park", "taxi"), 1):
        result[label] = [[float(times[a]), float(times[b - 1])] for a, b in _true_runs(modes == mode)
                         if b - a >= 2 and times[b - 1] - times[a] > 1.0]
    return result


def _compact_window(card: dict) -> dict:
    """Compact repeated nested extremum and label dicts inside 1A multi-window tables."""
    def round_measurement(value):
        if isinstance(value, (float, np.floating)):
            return round(float(value), 1)
        if isinstance(value, (list, tuple)):
            return [round_measurement(item) for item in value]
        if isinstance(value, dict):
            return {key: round_measurement(item) for key, item in value.items()}
        return value

    out = {}
    for k, v in card.items():
        if k == "spd_outlier_count" or (k.startswith("outlier_") and k.endswith("_count") and v == 0):
            continue
        if k in ("altitude_min", "altitude_max", "speed_min", "speed_max"):
            v = [v["value"], v["time_rel"], v["time_utc"], v["flight_phase"], v["maneuver"]] if v else None
        elif k == "neural_labels" and isinstance(v, dict):
            v = [v.get("planar"), v.get("alt"), v.get("spd"), v.get("flight_phase")]
        out[k] = round_measurement(v)
    return out


_MEASURE = re.compile(
    rf"(?<![\d.])({_NUM})(?:\s*{_JOIN}\s*(?:约)?({_NUM}))?\s*"
    r"(千米/小时|公里/小时|km/h|m/s|米/秒|米(?![/每])|m(?![a-z/])|°|度(?!分))", re.I)
_BEARINGS = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")


def _claim_spans(text: str, track: CleanTrack):
    """Bind measurements only to explicit UTC endpoints or intervals, never to an entire paragraph."""
    clocks = list(_CLOCK.finditer(text))
    i = 0
    while i < len(clocks):
        m = clocks[i]
        i += 1
        if re.search(r"(?:持续|累计|共计|耗时|用时|时长为)约?$", text[:m.start()]):
            continue
        a = b = _resolve_clock(m, track)
        between = text[m.end():clocks[i].start()] if i < len(clocks) else ""
        bounded = re.fullmatch(r"\s*(?:后|起(?!步)|开始)([^。；;]*?)(?:直至|至|到)\s*约?\s*", between)
        if bounded and bounded[1].strip(" ，,") and not re.search(
                r"随后|接着|继而|之后|然后|转为|并转为|，再|后再|后[，,]|(?:下降|爬升|减速|加速)(?:结束|完成)?后",
                bounded[1]):
            b = _resolve_clock(clocks[i], track, after=a)
            if b > a:
                yield a, b, bounded[1].strip(" ，,")
            # The closing clock can also introduce a separate endpoint reading.
            continue
        if re.fullmatch(rf"\s*{_JOIN}\s*约?\s*", between):
            m = clocks[i]
            i += 1
            b = _resolve_clock(m, track, after=a)
        elif rel := re.search(rf"(?<![\d.时分])({_NUM})\s*秒?\s*{_JOIN}\s*约?$", text[:m.start()]):
            a = float(rel[1])
        stop = clocks[i].start() if i < len(clocks) else len(text)
        tail = re.sub(r"^[，,\\s]*(?:随后|接着|再度|再|继而)", "", text[m.end():stop])
        clause = re.split(r"[；;。]|随后|接着|之后|脱离后|最后|再从|再度|，再|，并在|，后", tail, maxsplit=1)[0]
        if a == b:
            if re.match(rf"\s*{_JOIN}\s*{_TRACK_END}", clause):
                b = float(track.rel_t[-1])
            elif re.match(r"后|起|开始|前|以来", clause):
                continue
            else:
                clause = re.split(r"[，,]|继而|再度|开始|骤降|快速|从此|转入|其后", clause, maxsplit=1)[0]
        if a == b and re.search(r"由|从.+至|逐|持续|缓慢", clause):
            continue
        if a <= b and clause:
            yield a, b, clause


def _numeric_claim(track: CleanTrack, ix: np.ndarray, clause: str, match, point: bool):
    """Compare observed envelopes with a cited quantity, abstaining on gaps and ambiguous units."""
    lower, upper, unit = match.groups()
    prefix = clause[:match.start()]
    if re.search(r"(?:直径|半径|距离|相距|里程|落差|相差|变化量|净升高|净下降|升高了|降低了|增加了|下降了|垂直|升降率|速率|转过|转向|转弯|转角|左转|右转|不超过|至少|未在|不在|非|并非|未处于|不处于)[约为达\s]*$", prefix):
        return None
    if re.match(r"(?:以上|以下|以内|左右后又|左转|右转|/|每)", clause[match.end():]):
        return None
    lo, hi = sorted((float(lower), float(upper or lower)))
    if unit in ("°", "度"):
        if not re.search(r"航向(?:角)?(?:稳定|保持|约|为|在|于|\s)*$", prefix):
            return None
        moving = ix[track.hdg_valid[ix] & track.spd_valid[ix] & (track.spd[ix] > 3)]
        if upper or len(moving) < max(1, len(ix) * .7):
            return None
        delta = (track.hdg[moving] - lo + 180.) % 360. - 180.
        err = float(np.median(np.abs(delta)))
        return ("吻合" if err <= 12 else "矛盾" if err >= 65 and np.min(np.abs(delta)) > 35 else "待核",
                f"航向{lo:g}°偏差中位{err:.0f}°")
    speed = "/" in unit
    if speed and ("米/秒" == unit or re.search(r"爬升|下降|升降|垂直|高度变化|速率", clause)) and "速度" not in prefix[-8:]:
        return None
    if (not speed and not re.search(r"高|升|降|平飞|巡航|海拔", clause)
            and not (point and re.match(r"的约?", clause))):
        return None
    values, valid = (track.spd, track.spd_valid) if speed else (track.alt, track.alt_valid)
    obs = values[ix[valid[ix]]]
    if not len(obs) or len(obs) < .8 * len(ix) or not np.isfinite(obs).all():
        return None
    left, right = float(obs.min()), float(obs.max())
    scales = (3.6,) if speed and unit.lower() not in ("m/s", "米/秒") else ((1., 3.6) if speed else (1.,))
    max_abs = max(abs(left), abs(right))
    tol = max(4. if speed else 40., .06 * max_abs)
    if upper and not speed and max_abs < 500.:
        tol = min(40., max(8., .08 * max_abs))
    # Some speed narratives quote km/h values with an m/s suffix. Select one
    # scale for both endpoints before comparing bounds in the quoted units.
    scale = min(scales, key=lambda k: (max(lo/k-right, left-hi/k, 0.),
                                       max(lo/k-left, right-hi/k, 0.)))
    obs_lo, obs_hi = left*scale, right*scale
    gap = max(lo-obs_hi, obs_lo-hi, 0.)
    tol *= scale
    # A number inside a broad window is evidence of compatibility only, not sustained flight.
    status = "矛盾" if gap > 3 * tol else "待核"
    note = ""
    above = obs_hi > hi + max(15., .08*hi)
    below = obs_lo < lo - max(15., .08*max(lo, 1.))
    if upper and gap > 5.:
        status = "矛盾" if (gap > tol or above or below) else "待核"
        note = "，区间不相交"
    elif upper and (above or below):
        status = "矛盾"
    elif speed and not point and right < 1. and gap > tol:
        status = "矛盾"
    elif lo - tol <= obs_lo <= obs_hi <= hi + tol:
        status = "吻合"
    if upper and (above or below):
        note += "，实测超出范围" + ("上下限" if above and below else "上限" if above else "下限")
    observed = f"{left:.1f}~{right:.1f}" if not point else f"{left:.1f}"
    if speed:
        observed += f"m/s或{left*3.6:.0f}~{right*3.6:.0f}km/h"
    return status, f"{match[0]}实测{observed}{note}"


def _post_window_checks(track, usable, text):
    """Bind immediate post-boundary trends to a separate, densely observed look-ahead window."""
    clocks=list(_CLOCK.finditer(text))
    for pos,m in enumerate(clocks):
        tail=text[m.end():clocks[pos+1].start() if pos+1<len(clocks) else len(text)]
        if (pos and re.fullmatch(rf"\s*{_JOIN}\s*约?\s*", text[clocks[pos-1].end():m.start()])
                and not re.match("后|起|之后", tail)):
            continue  # The prose describes the cited interval, not the next five minutes.
        tail=re.split("[。；;]",tail)[0]
        anchored=re.match(r"(?:后|起|之后|左右)?(?:开始|转入|进入)?(?:持续|快速|明显|稳定)?(爬升|下降)",tail)
        if not anchored:
            anchored=re.search(r"随即(?:转入|开始|进入)?(?:持续|快速)?(爬升|下降)",tail)
        if not anchored:
            continue
        start=_resolve_clock(m,track)
        end=start+300.
        if pos+1<len(clocks):
            next_t=_resolve_clock(clocks[pos+1],track,after=start)
            if next_t>start:
                end=min(end,next_t)
        bounds=track.rel_t[usable]
        ix=usable[(bounds>=start-.5)&(bounds<=end+.5)&track.alt_valid[usable]]
        if len(ix)<6 or track.rel_t[ix[0]]-start>20. or np.diff(track.rel_t[ix]).max()>45.:
            continue
        elapsed=track.rel_t[ix[-1]]-track.rel_t[ix[0]]
        if elapsed<120:
            continue
        h=track.alt[ix]
        change=float(np.median(h[-3:])-np.median(h[:3]))
        signed=change if anchored[1]=="爬升" else -change
        state="吻合" if signed>elapsed*.6 else "待核"
        if signed < -elapsed*.8 or (elapsed>=240 and np.ptp(h)<=35 and "持续" in anchored[0]):
            state="矛盾"
        yield state,_utc(track,start),f"{anchored[0]}，后{elapsed:.0f}秒高度变化{change:+.0f}米"


_TURN = re.compile(r"逆时针|顺时针|左转|左向|右转|右向")


def _turn_claim(track, ix, motion, claim, clause=""):
    """Use clockwise-positive ENU turn, checking independent headings if observed."""
    net = motion["net_turn_deg"]
    coherent = abs(net) >= max(60., .65*motion["abs_turn_deg"])
    state, detail = "待核", f"{claim}净转{net:+.0f}°"
    if len(ix) < 5 or not coherent:
        return state, detail
    valid = ix[track.hdg_valid[ix]]
    if len(valid) >= .7*len(ix):
        heading = np.unwrap(np.deg2rad(track.hdg[valid]))
        measured = float(np.rad2deg(heading[-1]-heading[0]))
        detail += f"，航向净转{measured:+.0f}°"
        if abs(measured) >= 45 and net*measured < 0:
            return state, detail
    if (net > 0) == (claim[0] in "顺右"):
        state = "吻合"
        if clause and (ang := re.search(r"(?:左转|右转|左向|右向|转向|转过|转弯)[^，。；;]{0,6}?约?(\d+(?:\.\d+)?)\s*[°度]", clause)):
            claimed_deg = float(ang[1])
            if abs(abs(net) - claimed_deg) > max(45., 0.5 * claimed_deg):
                state = "待核"
    elif abs(net) >= 90 and np.diff(track.rel_t[ix]).max() <= max(45., .15*np.ptp(track.rel_t[ix])):
        state = "矛盾"
    return state, detail


def _dominant_loop(track, usable):
    """Find a coherent near-closed arc, including loops embedded between long legs."""
    if len(usable) < 8:
        return None
    candidates = [usable]
    for row in physics_segmenter.analyze_track_physics(track)["planar_segments"]:
        if row["label"] in {"盘旋绕飞", "跑道巡逻"}:
            times = track.rel_t[usable]
            candidates.append(usable[(times >= row["start_rel_t"]) & (times <= row["end_rel_t"])])
    # Isolate a single loop even when the multiscale windows include entry/exit legs.
    x, y = track.x_m[usable], track.y_m[usable]
    heading = np.unwrap(np.arctan2(np.diff(x), np.diff(y)))
    changes = np.diff(heading)
    for sign in (-1, 1):
        for i, j in _true_runs(sign*changes >= -1e-4):
            active = np.flatnonzero(sign*changes[i:j] > 1e-4)
            if len(active) and abs(heading[j]-heading[i]) >= np.deg2rad(240):
                candidates.append(usable[i+active[0]:i+active[-1]+3])
    loops = []
    for ix in candidates:
        if len(ix) < 8:
            continue
        motion = _motion_metrics(track, ix, smooth_positions=True)
        net = abs(motion["net_turn_deg"])
        if net >= max(240., .75*motion["abs_turn_deg"]) and motion["straightness"] <= .35:
            loops.append((net, ix, motion))
    if not loops:
        return None
    net, ix, motion = max(loops, key=lambda x: x[0])
    if any(n >= .8*net and m["net_turn_deg"]*motion["net_turn_deg"] < 0 for n, _, m in loops):
        return None
    return ix, motion


def _vertical_claim(track, ix, clause):
    neg = r"(?:未|并未|没有|并未出现|未出现|不曾|不再|并非|无|不是|并未呈现|未呈现|未发生|未见)(?:保持|始终|一直|持续|处于|维持|呈现|真正)?\s*$"
    level = re.search(r"平飞|(?:高度|海拔)维持在|(?<!速度)(?<!航向)维持在约?[\d.]+米(?![/每])", clause)
    if level and re.search(neg, clause[max(0, level.start()-12):level.start()]):
        level = None
    trend = re.search(r"(?<!速度)(持续|缓慢)(下降|爬升)", clause)
    if trend and re.search(neg, clause[max(0, trend.start()-12):trend.start()]):
        trend = None
    denial = re.search(r"(?:并未|未|没有)(?:出现|发生)?(?:明显|显著)?的?高度(提升|抬升|上升|爬升|变化)", clause)
    if not (level or trend or denial):
        return None
    good = ix[track.alt_valid[ix]]
    if len(good) < 3 or track.rel_t[good[0]]-track.rel_t[ix[0]] > 15 or track.rel_t[ix[-1]]-track.rel_t[good[-1]] > 15:
        return None
    elapsed = track.rel_t[good[-1]]-track.rel_t[good[0]]
    max_gap = np.diff(track.rel_t[good]).max()
    if elapsed < 55 or max_gap > max(30., .15*elapsed):
        return None
    h = track.alt[good]
    delta = h[-1]-h[0]
    if denial and elapsed >= 60 and max_gap <= 30 and len(good) >= .8*len(ix) and np.isfinite(h).all():
        span = np.ptp(h)
        gain = np.max(h - np.minimum.accumulate(h))
        detail = f"高度实测{h[0]:.0f}→{h[-1]:.0f}m（极差{span:.0f}m）"
        contradicted = span >= 350 if denial[1] == "变化" else delta >= 250 or gain >= 300
        if contradicted:
            return "矛盾", detail + "，存在明显高度变化"
        if span <= 80:
            return "吻合", detail
    if bool(level) == bool(trend):
        return None
    rate = delta/elapsed
    state = "待核"
    if level:
        if abs(delta) > 150:
            state = "矛盾"
        elif np.ptp(h) < 80:
            state = "吻合"
    else:
        signed = delta if trend[2] == "爬升" else -delta
        if (elapsed >= 150 and abs(delta) < 20 and abs(rate) < .10) or signed < -100:
            state = "矛盾"
        elif signed >= 20 and abs(rate) >= .10:
            state = "吻合"
    return state, f"{(level or trend)[0]}实测{h[0]:.0f}→{h[-1]:.0f}m，Δ{delta:+.0f}m，均速{rate:+.2f}m/s"


def _transition_readings(track, ix, clause):
    """Compare signed changes using one physical unit across both observed endpoints."""
    pattern = (rf"(高度|速度)(?:由|从)约?({_NUM})\s*(米/秒|m/s|km/h|千米/小时|米|m)?"
               rf"(?:缓慢|快速|持续|逐步|明显|骤|大幅)?(?:下降|上升|增加|降低|减速|加速|升|降|增|减)?"
               rf"(?:至|到)约?({_NUM})\s*(米/秒|m/s|km/h|千米/小时|米|m)(?![/每])")
    for m in re.finditer(pattern,clause,re.I):
        kind, first, unit, last, end_unit = m.groups()
        if unit and unit.lower()!=end_unit.lower():
            continue
        speed = kind=="速度"
        if speed != ("/" in end_unit):
            continue
        axis = "spd" if speed else "alt"
        valid = ix[getattr(track,axis+"_valid")[ix]]
        if (len(valid)<4 or track.rel_t[valid[0]]-track.rel_t[ix[0]]>10.
                or track.rel_t[ix[-1]]-track.rel_t[valid[-1]]>10.):
            continue
        x,y = getattr(track,axis)[valid[[0,-1]]]
        scales = (1.,) if not speed else ((3.6,) if end_unit.lower() in ("km/h","千米/小时") else (1.,3.6))
        gap = min(max(abs(x-float(first)/k),abs(y-float(last)/k)) for k in scales)
        tol = max(6. if speed else 55., .06*max(abs(x),abs(y)))
        opposite = (float(last)-float(first))*(y-x)<0 and abs(y-x)>3*tol and abs(float(last)-float(first))>3*tol*max(scales)
        state = "吻合" if gap<=tol else "矛盾" if opposite else "待核"
        yield state,f"{kind}端点{x:.1f}→{y:.1f}{'m/s' if speed else '米'}"


def _clause_matrix(options, checks):
    """Keep unsupported clauses visibly unresolved; a verified fragment does not prove the clause."""
    rows = {}
    for key,text in options.items():
        cells = []
        for i,part in enumerate(re.split("[；;。]",text),1):
            if not part.strip():
                continue
            relevant = [x for x in checks[key] if re.match(rf"分句{i}(?!\d)",x)]
            cells.append("冲突" if any("矛盾" in x for x in relevant) else
                         "部分支持" if any("吻合" in x for x in relevant) else "待核")
        rows[key] = cells
    return rows


def _phase_facts(regions):
    """Describe observations by visit and use separate columns for model-derived phase boundaries."""
    facts = {}
    for name,region in regions.items():
        visits=[]
        for v in region["visits"]:
            a,b=v["start_rel_t"],v["end_rel_t"]
            row=[v["visit_index"]+1,round(a,1),round(b,1)]
            for kind in ("speed","altitude"):
                spans=region[kind+"_violation_intervals_rel"]
                seconds=sum(max(0.,min(b,y)-max(a,x)) for x,y in spans)
                row.append(round(seconds,1))
            phases=v["phases"]
            row.append([phases[0]["flight_phase"],phases[-1]["flight_phase"]] if phases else None)
            visits.append(row)
        facts[name]=visits
    return facts


def _axis_alignment(track, evidence, head):
    """Report agreement at multiple time scales and on each axis for ambiguous sequences."""
    scales=[_point_blocks(track,8),_early_time_blocks(track,frac=1.,n_blocks=12)]
    out={}
    for key,seq in evidence["parsed_option_sequences"].items():
        if not seq:
            continue
        states = seq if head is None else [tuple(term if axis==head else None for axis in _HEADS) for term in seq]
        axis_costs=[]
        for i,axis in enumerate(_HEADS):
            if head is not None and axis!=head:
                continue
            labels=[tuple(state[k] if k==i else None for k in range(3)) for state in states]
            values=[round(_observed_joint_cost(labels,blocks),3) for blocks in scales if len(blocks)>=len(labels)]
            if values:
                axis_costs.append([axis,*values])
        out[key]=axis_costs
    return out


def _phase_contrasts(track, sem):
    """Report disagreements with independent coverage and vertical motion, without inventing phases."""
    general=sem.get("phase_segments") or []
    dedicated=sem.get("adsb_phase_segments") or []
    if not general or not dedicated:
        return []
    facts=[]
    for seg in dedicated:
        lo,hi=seg["start_rel_t"],seg["end_rel_t"]
        best=max(general,key=lambda g:min(hi,g["end_rel_t"])-max(lo,g["start_rel_t"]))
        overlap=max(0.,min(hi,best["end_rel_t"])-max(lo,best["start_rel_t"]))
        different=seg["label"]!=best["label"] and overlap>=.5*(hi-lo)
        if not different and seg.get("confidence",1.)>=.7:
            continue
        ix=np.flatnonzero((track.rel_t>=lo)&(track.rel_t<=hi)&track.alt_valid&~track.pos_outlier)
        times=track.rel_t[ix]
        duration=max(hi-lo,.01)
        measured=np.diff(times)
        ok=(measured>0)&(measured<=90.)
        covered=float(measured[ok].sum())
        rate=float(np.diff(track.alt[ix])[ok].sum()/covered) if covered>0 else None
        gap=float(np.diff(np.r_[lo,times,hi]).max())
        facts.append([round(lo),round(hi),seg["label"],round(seg.get("confidence",0.),2),
                      best["label"] if overlap>0 else None,round(best.get("confidence",0.),2),
                      round(covered/duration,2),round(gap),round(rate,2) if rate is not None else None])
    # Show a bounded set of the most uncertain disagreement windows in chronological order.
    return sorted(sorted(facts,key=lambda x:(x[3],-x[6]))[:5],key=lambda x:x[0])


def _remap_evidence(data, mapping):
    """Reindex (and optionally subset-filter) all letter-keyed evidence."""
    inverse={orig:new for new,orig in mapping.items()}
    option_keys = set("ABCD")
    def remap(value):
        """Keep region names and other factual identifiers untouched."""
        if isinstance(value,dict):
            if value and set(value)<=option_keys:
                return {new:remap(value[old]) for new,old in mapping.items() if old in value}
            return {k:remap(v) for k,v in value.items()}
        if isinstance(value,list):
            return [remap(v) for v in value]
        return value
    changed=dict(data)
    for key in ("option_claim_checks","clause_matrix","option_alignment_cost","physics_alignment_cost","parsed_option_sequences",
                "close_alignment","axis_alignment","tied_axis","dp_alignment_cost","stage_physical_profile"):
        if key in data:
            changed[key]=remap(data[key])
    if "min_cost_options" in data:
        changed["min_cost_options"]=sorted(inverse[k] for k in data["min_cost_options"] if k in inverse)
    return changed


def _review_trigger(subtype,evidence,letter):
    """Reserve an independent review for contradictory or genuinely challengeable decisions."""
    if subtype=="1D":
        return False
    if any("矛盾" in fact for fact in evidence.get("option_claim_checks",{}).get(letter,[])):
        return True
    if subtype in ("1A","1C"):
        return any(row[2]!=row[4] and row[6]>.65 and row[3]<.8 and row[5]>.8
                   for row in evidence.get("phase_contrasts",[]))
    if subtype=="1B":
        if evidence.get("min_cost_options") and letter not in evidence["min_cost_options"]:
            return True
        if evidence.get("axis_alignment"):
            cur = _axis_support(evidence, letter)
            others = [_axis_support(evidence, k) for k in evidence["axis_alignment"] if k != letter]
            best_other = min(others, default=float("inf"))
            if np.isfinite(cur) and best_other + .01 < cur:
                return True
            return False
        return len(evidence.get("close_alignment", {})) > 1
    return False


def _axis_support(evidence,key):
    """Compare alternatives on actual multiscale evidence, keeping the initial decision on ties."""
    costs=evidence.get("axis_alignment",{}).get(key,[])
    values=[v for row in costs for v in row[1:] if v is not None]
    if values:
        neural=evidence.get("option_alignment_cost",{}).get(key)
        return float(np.mean(values))+.20*float(neural or 0.)
    return float("inf")


def _review_claims(sample, subtype, evidence, options, initial, deadline):
    """Recheck a conflicted choice once using permuted options and the same deadline."""
    checks = evidence.get("option_claim_checks",{})
    def conflicted(key):
        """An observed contradiction prevents accepting the revised choice."""
        return any("矛盾" in line for line in checks.get(key,[]))
    if not _review_trigger(subtype,evidence,initial) or time.monotonic()>=deadline:
        return initial
    stem,_ = _split_question(get_query_text(sample))
    mapping = dict(zip("ABCD","CDAB"))
    question = stem.rstrip()+"\n"+"\n".join(f"{k}. {options[v].strip()}" for k,v in mapping.items())
    changed = _remap_evidence(evidence,mapping)
    messages = _BUILDERS[subtype](question,changed)
    messages[-1]["content"] += "\n独立逐项对照观测，先找出每项最强反例，再复核推断是否有歧义。"
    try:
        response = call_llm_json(messages,sample_id=sample["样本编号"]+":review",max_tokens=_THINKING_TOKENS,
                                 timeout=360,simulate=False,enable_thinking=True,required_keys=("answer",),
                                 deadline=deadline,allow_repair=False,choice_mode="primary")
        revised = mapping.get(_extract_answer_letter(response))
        if revised and not conflicted(revised):
            if subtype=="1B":
                init_sup = _axis_support(evidence, initial)
                rev_sup = _axis_support(evidence, revised)
                if np.isfinite(init_sup) and rev_sup + .01 >= init_sup:
                    return initial
            return revised
    except Exception as exc:
        _LOG.warning("[%s] 独立复核失败，保留首次有效中枢判断 (%s)",sample["样本编号"],failure_kind(exc))
    return initial


def _hard_1a_contradiction(line: str) -> bool:
    """Only promote direct measurements, not tentative narrative interpretations."""
    if not line.startswith("矛盾"):
        return False
    if turn := re.search(r"净转([+-]?\d+(?:\.\d+)?)°", line):
        return abs(float(turn[1])) >= 120
    if heading := re.search(r"航向.*偏差中位(\d+(?:\.\d+)?)°", line):
        return float(heading[1]) >= 65
    return bool(re.search(r"端点|净位移方向|实测|均速|后\d+秒高度变化|存在明显高度变化", line))


def _hard_conflict_options(subtype: str, options: dict[str, str], evidence: dict) -> set[str]:
    checks = evidence.get("option_claim_checks", {})
    if subtype == "1C":
        return {k for k in options if any("矛盾" in line for line in checks.get(k, []))}
    if subtype == "1A":
        return {k for k in options if any(_hard_1a_contradiction(line) for line in checks.get(k, []))}
    return set()


def _unique_clean_option(options, checks, conflicts):
    if len(conflicts) == 3 and len(options) == 4 and checks.keys() >= options.keys():
        return next(iter(options.keys() - conflicts))
    return None


def _run_deadline_remaining() -> float | None:
    """Return remaining seconds until the global run cutoff, if configured."""
    raw = os.getenv("B01_RUN_DEADLINE_EPOCH", "").strip()
    if not raw:
        return None
    try:
        return float(raw) - time.time()
    except ValueError:
        return None


def _clear_minima(costs):
    """Return tied leaders only when separated from the next cost by at least .04."""
    finite = {k: v for k, v in costs.items() if v is not None and np.isfinite(v)}
    if not finite:
        return set()
    best = min(finite.values())
    leaders = {k for k, v in finite.items() if v - best < 1e-6}
    rest = [v for k, v in finite.items() if k not in leaders]
    return leaders if rest and min(rest) - best >= .04 - 1e-9 else set()


def _self_consistent_choice(sample, subtype, evidence, options, initial, deadline):
    """Compare independently permuted choices in the original option space."""
    conflicts = _hard_conflict_options(subtype, options, evidence)
    checks = evidence.get("option_claim_checks", {})
    if unique := _unique_clean_option(options, checks, conflicts):
        return unique, 1, "unique_guard"

    costs = evidence.get("option_alignment_cost", {})
    dp_costs = evidence.get("dp_alignment_cost") or {}
    need_votes = subtype in ("1A", "1C")
    def ok_count(key):
        return sum("吻合" in line for line in checks.get(key, []))

    force_third = need_votes and (
        initial in conflicts
        or (bool(evidence.get("phase_contrasts")) and any("矛盾" in line for line in checks.get(initial, [])))
        or (not ok_count(initial) and any(ok_count(k) >= 2 for k in options if k not in conflicts))
    )
    if subtype == "1B":
        dp_best = _clear_minima(dp_costs)
        minima = evidence.get("min_cost_options") or []
        force_third = bool((dp_best and initial not in dp_best)
                           or (minima and initial not in minima and _clear_minima(costs)))
        values = sorted(v for v in costs.values() if v is not None)
        need_votes = (force_third or len(minima) > 1 or not values or values[0] > .35
                      or (len(values) > 1 and values[1] - values[0] < .08)
                      or _review_trigger(subtype, evidence, initial))
    if not need_votes or time.monotonic() >= deadline:
        return initial, 1, "primary"

    sid = sample["样本编号"]

    def ask(suffix, mapping, instruction="", allowed_choices=None):
        try:
            stem, _ = _split_question(get_query_text(sample))
            question = stem.rstrip() + "\n" + "\n".join(
                f"{k}. {options[v].strip()}" for k, v in mapping.items())
            messages = _BUILDERS[subtype](question, _remap_evidence(evidence, mapping))
            if instruction:
                messages[-1]["content"] += "\n" + instruction
            kw = {}
            if allowed_choices is not None:
                kw["allowed_choices"] = allowed_choices
            response = call_llm_json(
                messages, sample_id=f"{sid}:{suffix}", max_tokens=_THINKING_TOKENS, timeout=360, simulate=False,
                enable_thinking=True, required_keys=("answer",), deadline=deadline,
                allow_repair=False, choice_mode="primary", **kw,
            )
            return mapping.get(_extract_answer_letter(response))
        except Exception as exc:
            _LOG.warning("[%s] %s 独立核验失败 (%s)", sid, suffix, failure_kind(exc))
            return None

    v2 = ask("vote2", dict(zip("ABCD", "BCDA")))
    if v2 == initial and initial not in conflicts and not force_third:
        return initial, 2, "agree2"
    v3 = None
    if time.monotonic() < deadline:
        v3 = ask("vote3", dict(zip("ABCD", "CDAB")),
                 "独立逐项对照实测观测与矛盾核验，先排除有直接反证的选项，再选出最吻合项。")
    votes = [v for v in (initial, v2, v3) if v]
    clean = [v for v in votes if v not in conflicts]
    if clean:
        winner, count = Counter(clean).most_common(1)[0]
        if count >= 2:
            return winner, len(votes), "majority"
        if subtype == "1B":
            def combined_cost(k):
                terms = ((costs.get(k), .45), (dp_costs.get(k), .40), (_axis_support(evidence, k), .15))
                valid = [(v, w) for v, w in terms if v is not None and np.isfinite(v)]
                return sum(v*w for v, w in valid) / sum(w for _, w in valid) if valid else float("inf")

            winner = min(clean, key=lambda k: (combined_cost(k), k != initial))
            return winner, len(votes), "cost_tiebreak"
        if len(clean) == 3 and time.monotonic() < deadline:
            allowed = sorted(clean)
            choice = ask("vote4", {k: k for k in allowed},
                         f"仅从{allowed}中选择。聚焦三项的分歧，逐一核验实测数值和时间顺序。",
                         allowed_choices=allowed)
            if choice in clean:
                return choice, len(votes) + 1, "focused_tiebreak"
        winner = min(clean, key=lambda k: (sum("矛盾" in line for line in checks.get(k, [])),
                                           -ok_count(k), -votes.index(k)))
        return winner, len(votes), "clean_tiebreak"
    if 1 <= len(conflicts) <= 2 and time.monotonic() < deadline:
        allowed = sorted(options.keys() - conflicts)
        choice = ask("subset", {k: k for k in allowed},
                     f"{sorted(conflicts)}与实测几何或数值存在直接矛盾，必须严格从{allowed}中选择一项。",
                     allowed_choices=allowed)
        if choice in allowed:
            return choice, len(votes) + 1, "subset_guard"
    return initial, len(votes), "primary"


def _narrative_checks(track: CleanTrack, options: dict) -> dict:
    """Summarize bounded physical checks without voting for an answer."""
    checks = {key: [] for key in options}
    usable = np.flatnonzero(~track.pos_outlier)
    if not usable.size:
        return checks
    times = track.rel_t[usable]
    milestones = _ground_milestones(track)
    loop = _dominant_loop(track, usable) if any("时针" in text for text in options.values()) else None
    for key, text in options.items():
        facts = list(_post_window_checks(track,usable,text))
        bound_turns = set()
        for a, b, clause in _claim_spans(text, track):
            point = a == b
            if point:
                j = int(np.argmin(np.abs(times - a)))
                if abs(times[j] - a) > 3.:
                    continue
                ix = usable[j:j+1]
            else:
                ix = usable[(times >= a - .5) & (times <= b + .5)]
                if len(ix) < 3 or track.rel_t[ix[0]] - a > 20 or b - track.rel_t[ix[-1]] > 20:
                    continue
                stationary = (track.spd_valid[ix].all() and np.max(track.spd[ix]) < 1.
                              and np.hypot(np.ptp(track.x_m[ix]), np.ptp(track.y_m[ix])) < 30.)
                if np.diff(track.rel_t[ix]).max() > max(30., (.25 if stationary else .15) * (b-a)):
                    continue
            stamp = _utc(track, a)
            if not point:
                stamp += "~" + _utc(track,b)
                if (stationary and re.search(r"滑行(?!道)|加速|移动|飞行(?!器|前|后)|行进", clause)
                        and not re.search(r"未|没有|不再|并非|无|停止|结束|静止|停放", clause)):
                    facts.append(("矛盾", stamp, "实测位置近乎静止，速度低于1m/s"))
                for status,detail in _transition_readings(track,ix,clause):
                    facts.append((status,stamp,detail))
            for match in _MEASURE.finditer(clause):
                result = _numeric_claim(track, ix, clause, match, point)
                if result:
                    facts.append((result[0], stamp, result[1]))
            if point:
                continue
            motion = _motion_metrics(track, ix, smooth_positions=True)
            direction = re.search(r"(?:总体|整体)?(?:朝|向)(东北|东南|西北|西南|东|南|西|北)(?!偏)", clause)
            if direction and motion["straightness"] > .86 and motion["displacement_km"] > .5:
                dx, dy = (x[ix[-1]] - x[ix[0]] for x in (track.x_m, track.y_m))
                az = float(np.degrees(np.arctan2(dx, dy)) % 360)
                error = abs((az - _BEARINGS.index(direction[1]) * 45 + 180) % 360 - 180)
                status = "吻合" if error < 30 else "矛盾" if error > 110 and "转" not in clause else "待核"
                facts.append((status, stamp, f"{direction[0]}净位移方向{az:.0f}°"))
            if b-a >= 60 and (vertical := _vertical_claim(track, ix, clause)):
                facts.append((vertical[0], stamp, vertical[1]))
            turns = _TURN.findall(clause)
            if len(set(turns)) == 1:
                state, detail = _turn_claim(track, ix, motion, turns[0], clause=clause)
                facts.append((state, stamp, detail))
                if state != "待核":
                    bound_turns.add(turns[0])
        if loop:
            ix, motion = loop
            for turn in re.findall(r"(顺时针|逆时针)(?=[^，。；;]{0,16}(?:闭合|环形|盘旋|绕飞|环绕))", text):
                if turn not in bound_turns:
                    state, detail = _turn_claim(track, ix, motion, turn)
                    facts.append((state, _utc(track, track.rel_t[ix[0]])+"闭环", detail))
        for mark in re.finditer(r"(离地|接地)", text):
            before = text[max(0, mark.start()-28):mark.start()]
            prior = list(_CLOCK.finditer(before))
            if prior and re.fullmatch(r"(?:左右|附近|时|后)?", before[prior[-1].end():]):
                t = _resolve_clock(prior[-1], track)
                key_name = "liftoff" if mark[0] == "离地" else "touchdown"
                bound = milestones.get(key_name)
                if bound:
                    near = bound[0]-15 <= t <= bound[1]+15
                    facts.append(("待核", _utc(track, t) + ("接近" if near else "需复核"), f"{mark[0]}估计{_utc(track,bound[0])}~{_utc(track,bound[1])}"))
        # Unbound prose gets observation anchors, never a pass/fail judgment.
        if not facts:
            for m in _CLOCK.finditer(text):
                t = _resolve_clock(m, track)
                j = int(np.argmin(np.abs(times-t)))
                idx = usable[j]
                if abs(times[j]-t) > 3.:
                    continue
                values = []
                if track.alt_valid[idx]:
                    values.append(f"{track.alt[idx]:.1f}m")
                if track.spd_valid[idx]:
                    values.append(f"{track.spd[idx]:.1f}m/s={3.6*track.spd[idx]:.1f}km/h")
                if values:
                    facts.append(("待核", _utc(track, times[j]), "邻近观测 " + " ".join(values)))
                if len(facts) >= 2:
                    break
        ordered = sorted(facts, key=lambda x: ("矛盾", "吻合", "待核").index(x[0]))
        checks[key] = list(dict.fromkeys(" ".join(row) for row in ordered))[:8]
    return checks


def _narrative(track: CleanTrack, sem: dict, options: dict) -> dict:
    """Describe the overall track and compute an observation card for each cited window."""
    start, end = track.rel_t[[0, -1]] if track.rel_t.size else (0., 0.)
    milestones = _ground_milestones(track)
    milestones_utc = {
        label: [[_utc(track, t) for t in span] for span in value] if label in {"park", "taxi"}
        else [_utc(track, t) for t in value] if value is not None else None
        for label, value in milestones.items()
    }
    summary = dict(start_utc=_utc(track, start), end_utc=_utc(track, end), duration_s=float(end-start),
                   takeoff_anchor=track.takeoff_anchor, landing_anchor=track.landing_anchor,
                   same_airport=track.same_airport, ground_milestones_rel=milestones, ground_milestones_utc=milestones_utc,
                   outlier_counts={name: int(np.count_nonzero(getattr(track, f"{name}_outlier")))
                                   for name in ("pos", "alt", "spd")})
    for head in _HEADS:
        summary[head+"_segments"] = [[s["start_rel_t"], s["end_rel_t"], s["label"]] for s in sem.get(head+"_segments", [])]
    usable = ~track.pos_outlier
    for name in ("alt", "spd"):
        ix = np.flatnonzero(usable & getattr(track, f"{name}_valid"))
        values = getattr(track, name)[ix]
        for bound, op in (("min", np.argmin), ("max", np.argmax)):
            detail = None
            if ix.size:
                k = op(values)
                val, t = float(values[k]), float(track.rel_t[ix[k]])
                units = {"m": val} if name == "alt" else {"ms": val, "kmh": 3.6 * val}
                detail = dict(rel_t=t, utc=_utc(track, t), **units)
            summary[f"{name}_{bound}"] = detail
    phases = _task1_flight_phases(track, sem)
    phase_rows = []
    for row in phases:
        a, b = row["start_rel_t"], row["end_rel_t"]
        ix = np.flatnonzero(usable & (track.rel_t >= a) & (track.rel_t <= b))
        alt = track.alt[ix[track.alt_valid[ix]]]
        phase_rows.append([_utc(track, a), _utc(track, b), row["label"],
                           float(alt[0]) if alt.size else None, float(alt[-1]) if alt.size else None,
                           _motion_metrics(track, ix)["net_turn_deg"]])
    summary["phase_segments"] = phase_rows
    return {
        "global": summary,
        "anchor_columns": ["bearing_start_deg", "bearing_end_deg", "km_start", "km_end", "delta_km",
                           "min_km", "max_km", "centroid_bearing_deg"],
        "extremum_columns": ["value", "time_rel", "time_utc", "flight_phase", "maneuver"],
        "phase_columns": ["start_utc", "end_utc", "label", "alt_start", "alt_end", "net_turn_deg"],
        "label_columns": ["planar", "alt", "spd", "flight_phase"],
        "windows": [_compact_window(_window_card(track, sem, phases, *win)) for win in _mentioned_windows(options, track)],
    }



def _phase_label_from_layers(planar: str | None, alt: str | None) -> str:
    """Map neural planar + altitude layers into standard flight-phase terminology."""
    if planar in ("地面停放", "滑行", "起飞", "进近", "着陆", "盘旋绕飞", "八字绕飞", "跑道巡逻", "往返巡航", "其他复杂机动"):
        return planar
    if alt in ("爬升", "阶梯型上升"):
        return "航路爬升"
    if alt in ("下降", "阶梯型下降"):
        return "航路下降"
    return "航路巡航"


def _flight_phases(sem: dict, start: float, end: float) -> list[dict]:
    """Clip the flight-phase head, or reconstruct phase runs for older predictions."""
    if sem.get("phase_segments"):
        return neural_segmenter.summarize_window_semantics(sem, start, end)["phase"]["intervals"]
    phases = []
    for row in _joint(sem, start, end):
        if row["planar"] is None and row["alt"] is None:
            continue
        label = _phase_label_from_layers(row["planar"], row["alt"])
        a, b = row["start_rel_t"], row["end_rel_t"]
        if phases and phases[-1]["label"] == label and phases[-1]["end_rel_t"] == a:
            phases[-1]["end_rel_t"] = b
            phases[-1]["duration_s"] = b - phases[-1]["start_rel_t"]
        else:
            phases.append(dict(label=label, start_rel_t=a, end_rel_t=b, duration_s=b-a))
    return phases


def _clip_phases(phases: list[dict], start: float, end: float) -> list[dict]:
    """Clip a precomputed phase timeline cleanly to [start, end]."""
    out: list[dict] = []
    for row in phases:
        a = max(start, float(row["start_rel_t"]))
        b = min(end, float(row["end_rel_t"]))
        if b - a <= 1e-6:
            continue
        if out and out[-1]["label"] == row["label"] and abs(out[-1]["end_rel_t"] - a) <= 1e-4:
            out[-1]["end_rel_t"] = b
            out[-1]["orig_end_rel_t"] = max(out[-1]["orig_end_rel_t"], float(row["end_rel_t"]))
            out[-1]["duration_s"] = b - out[-1]["start_rel_t"]
        else:
            out.append({
                "label": row["label"], "start_rel_t": a, "end_rel_t": b, "duration_s": b - a,
                "orig_start_rel_t": float(row["start_rel_t"]), "orig_end_rel_t": float(row["end_rel_t"]),
            })
    if not out and phases:
        lbl = _label_at(phases, 0.5 * (start + end))
        if lbl is not None:
            out.append({
                "label": lbl, "start_rel_t": start, "end_rel_t": end, "duration_s": max(0.0, end - start),
                "orig_start_rel_t": start, "orig_end_rel_t": end,
            })
    return out


def _overlay_phase_intervals(base: list[dict], overrides: list[tuple[str, float, float]]) -> list[dict]:
    """Splice corroborated override intervals onto the base neural phase timeline without dropping gaps."""
    spans = [dict(row) for row in base]
    for lbl, oa, ob in overrides:
        if ob - oa <= 1e-6:
            continue
        nxt: list[dict] = []
        inserted = False
        for sp in spans:
            sa, sb = float(sp["start_rel_t"]), float(sp["end_rel_t"])
            if sb <= oa + 1e-6:
                nxt.append(sp)
            elif sa >= ob - 1e-6:
                if not inserted:
                    nxt.append({"label": lbl, "start_rel_t": oa, "end_rel_t": ob, "duration_s": ob - oa})
                    inserted = True
                nxt.append(sp)
            else:
                if sa < oa - 1e-6:
                    nxt.append({"label": sp["label"], "start_rel_t": sa, "end_rel_t": oa, "duration_s": oa - sa})
                if not inserted:
                    nxt.append({"label": lbl, "start_rel_t": oa, "end_rel_t": ob, "duration_s": ob - oa})
                    inserted = True
                if sb > ob + 1e-6:
                    nxt.append({"label": sp["label"], "start_rel_t": ob, "end_rel_t": sb, "duration_s": sb - ob})
        if not inserted:
            nxt.append({"label": lbl, "start_rel_t": oa, "end_rel_t": ob, "duration_s": ob - oa})
        spans = nxt
    merged: list[dict] = []
    for sp in spans:
        if sp["duration_s"] <= 1e-6:
            continue
        if merged and merged[-1]["label"] == sp["label"] and abs(merged[-1]["end_rel_t"] - sp["start_rel_t"]) <= 1e-3:
            merged[-1]["end_rel_t"] = sp["end_rel_t"]
            merged[-1]["duration_s"] = merged[-1]["end_rel_t"] - merged[-1]["start_rel_t"]
        else:
            merged.append(sp)
    if len(merged) > 1:
        cleaned: list[dict] = []
        for sp in merged:
            if sp["duration_s"] < 45.0 and sp["label"] not in {"起飞", "着陆"} and cleaned:
                cleaned[-1]["end_rel_t"] = sp["end_rel_t"]
                cleaned[-1]["duration_s"] = cleaned[-1]["end_rel_t"] - cleaned[-1]["start_rel_t"]
            elif cleaned and cleaned[-1]["label"] == sp["label"]:
                cleaned[-1]["end_rel_t"] = sp["end_rel_t"]
                cleaned[-1]["duration_s"] = cleaned[-1]["end_rel_t"] - cleaned[-1]["start_rel_t"]
            else:
                cleaned.append(sp)
        merged = cleaned
    return merged


def _corroborate_boundaries(track, phases, general):
    """Adjust only a weak boundary between existing labels with two independent local witnesses."""
    if len(phases)<2 or not general:
        return phases
    alt_ix=np.flatnonzero(~track.pos_outlier & track.alt_valid)
    if len(alt_ix)<6:
        return phases
    times=track.rel_t[alt_ix]
    gm=_ground_milestones(track)
    for prev,nxt in zip(phases,phases[1:]):
        if min(prev.get("confidence",1.),nxt.get("confidence",1.))>=.78:
            continue
        edge=prev["end_rel_t"]
        if abs(edge-nxt["start_rel_t"])>.1:
            continue
        pair=(prev["label"],nxt["label"])
        matches=[x["end_rel_t"] for x,y in zip(general,general[1:])
                 if (x["label"],y["label"])==pair and abs(x["end_rel_t"]-edge)<=60.
                 and min(x.get("confidence",0.),y.get("confidence",0.))>=.8]
        if not matches:
            continue
        candidate=min(matches,key=lambda t:abs(t-edge))
        if min(candidate-prev["start_rel_t"],nxt["end_rel_t"]-candidate)<30:
            continue
        left=alt_ix[(times>=candidate-60)&(times<candidate)]
        right=alt_ix[(times>candidate)&(times<=candidate+60)]
        if min(len(left),len(right))<3 or np.diff(track.rel_t[np.r_[left,right]]).max()>35.:
            continue
        rate={"航路爬升":1,"航路下降":-1,"航路巡航":0}
        def agrees(ix,label):
            """Do not count velocity estimated across a gap as a trend observation."""
            dt=track.rel_t[ix[-1]]-track.rel_t[ix[0]]
            vr=(track.alt[ix[-1]]-track.alt[ix[0]])/max(dt,1.)
            if dt<20:
                return False
            return abs(vr)<.45 if rate[label]==0 else vr*rate[label]>1.3
        if all(x in rate for x in pair):
            good=agrees(left,pair[0]) and agrees(right,pair[1])
        elif pair==("进近","着陆"):
            anchor=gm.get("touchdown")
            good=anchor and anchor[0]-10<=candidate<=anchor[1]+10 and np.median(track.alt[right])<40
        else:
            good=False
        if good:
            prev["end_rel_t"]=nxt["start_rel_t"]=candidate
            for item in (prev,nxt):
                item["duration_s"]=item["end_rel_t"]-item["start_rel_t"]
    return phases


def _task1_flight_phases(track: CleanTrack, sem: dict) -> list[dict]:
    """Prefer the ADS-B head, then corroborate the general model's phase head."""
    start, end = (float(track.rel_t[0]), float(track.rel_t[-1])) if track.rel_t.size else (0.0, 0.0)
    if dedicated := sem.get("adsb_phase_segments"):
        phases = []
        for row in dedicated:
            a = max(start, float(row["start_rel_t"]))
            b = min(end, float(row["end_rel_t"]))
            if b > a:
                phases.append(dict(row, start_rel_t=a, end_rel_t=b, duration_s=b - a))
        return _corroborate_boundaries(track,phases,sem.get("phase_segments") or [])
    base = _flight_phases(sem, start, end)
    if not sem.get("phase_segments") or track.rel_t.size < 20 or (end - start) < 600.0:
        return base
    ix = np.flatnonzero(~track.pos_outlier & track.alt_valid)
    if ix.size < 20:
        return base

    t = track.rel_t[ix]
    alt = track.alt[ix]
    spd = np.where(track.spd_valid[ix], track.spd[ix], np.nan)
    vr = _local_vertical_rates(t, alt, half_win_s=45.0)
    max_alt = float(np.nanmax(alt))
    min_alt = float(np.nanpercentile(alt, 1))
    gm = _ground_milestones(track)
    is_jet = max_alt >= 3500.0
    step_alt_thresh = 220.0 if is_jet else 140.0

    base_lbl = [_label_at(base, float(tk)) or "航路巡航" for tk in t]
    enroute_set = {"航路爬升", "航路巡航", "航路下降"}
    raw_state = [9] * len(t)  # +1 climb, -1 descent, 0 level, 9 keep-base
    for k in range(len(t)):
        lbl = base_lbl[k]
        if lbl not in enroute_set and not (lbl == "进近" and np.isfinite(vr[k]) and vr[k] >= 1.5):
            continue
        r = vr[k]
        if not np.isfinite(r):
            continue
        if r >= 1.2:
            raw_state[k] = 1
        elif r <= -1.2:
            raw_state[k] = -1
        elif abs(r) <= 0.6:
            raw_state[k] = 0

    def _span_bounds(s_idx: int, e_idx: int) -> tuple[float, float]:
        a0 = start if s_idx == 0 else (
            float(t[s_idx]) if (t[s_idx] - t[s_idx - 1]) > 120.0 else 0.5 * float(t[s_idx - 1] + t[s_idx])
        )
        b0 = end if e_idx == len(t) - 1 else (
            float(t[e_idx]) if (t[e_idx + 1] - t[e_idx]) > 120.0 else 0.5 * float(t[e_idx] + t[e_idx + 1])
        )
        return a0, b0

    overrides: list[tuple[str, float, float]] = []
    # 1. Corroborated enroute climb/cruise/descent & go-arounds.
    k = 0
    while k < len(t):
        st = raw_state[k]
        if st == 9:
            k += 1
            continue
        j = k
        while j + 1 < len(t) and raw_state[j + 1] == st and (t[j + 1] - t[j]) <= 120.0:
            j += 1
        dur = float(t[j] - t[k])
        da = float(alt[j] - alt[k])
        seg_alts = alt[k:j + 1]
        seg_spds = spd[k:j + 1]
        alt_rng = float(np.max(seg_alts) - np.min(seg_alts))
        alt_med = float(np.median(seg_alts))
        spd_med = float(np.nanmedian(seg_spds)) if np.isfinite(seg_spds).any() else 100.0
        if st == 1 and dur >= 60.0 and da >= step_alt_thresh:
            oa, ob = _span_bounds(k, j)
            overrides.append(("航路爬升", oa, ob))
        elif st == -1 and dur >= 60.0 and da <= -step_alt_thresh:
            sub_start = k
            sub_lbl = None
            for m in range(k, j + 1):
                near_term = (end - float(t[m])) <= 1500.0 or (gm["touchdown"] is not None and abs(gm["touchdown"][0] - float(t[m])) <= 1200.0)
                cur_lbl = (
                    "进近"
                    if is_jet and near_term and alt[m] <= min_alt + 2500.0 and (not np.isfinite(spd[m]) or spd[m] <= 130.0)
                    else "航路下降"
                )
                if sub_lbl is None:
                    sub_lbl = cur_lbl
                    sub_start = m
                elif cur_lbl != sub_lbl:
                    oa, ob = _span_bounds(sub_start, m - 1)
                    overrides.append((sub_lbl, oa, ob))
                    sub_lbl = cur_lbl
                    sub_start = m
            if sub_lbl is not None:
                oa, ob = _span_bounds(sub_start, j)
                overrides.append((sub_lbl, oa, ob))
        elif st == 0 and dur >= 120.0 and alt_rng <= 120.0 and alt_med >= min_alt + 350.0 and spd_med >= 40.0:
            oa, ob = _span_bounds(k, j)
            overrides.append(("航路巡航", oa, ob))
        k = j + 1

    # 2. Corroborate terminal approach & sustained ground landing rollout (never triggered by airborne go-arounds).
    if gm["touchdown"] is not None and min_alt <= 50.0:
        t_td0, t_td1 = float(gm["touchdown"][0]), float(gm["touchdown"][1])
        pre_ix = np.flatnonzero((t >= t_td0 - 300.0) & (t <= t_td0))
        post_ix = np.flatnonzero((t >= t_td1 - 1e-6) & (t <= t_td1 + 75.0))
        # Require sustained ground contact (at least 2 consecutive grounded fixes <= 30m, never climbing).
        grounded_post = [m for m in post_ix if alt[m] <= 30.0]
        if pre_ix.size >= 3 and float(np.max(alt[pre_ix]) - min_alt) >= 150.0 and len(grounded_post) >= 2:
            # Verify final approach immediately preceding touchdown (handles plateau airports like 2164->1631->0m).
            app_indices = [
                m for m in pre_ix
                if (t_td0 - float(t[m])) <= 240.0
                and base_lbl[m] in {"航路巡航", "航路下降"}
                and np.isfinite(vr[m]) and vr[m] <= -0.5
                and (not np.isfinite(spd[m]) or spd[m] <= 125.0)
            ]
            if len(app_indices) >= 2:
                oa, ob = _span_bounds(app_indices[0], app_indices[-1])
                overrides.append(("进近", oa, min(t_td1, ob)))
            # Rollout starts at first corroborated ground fix t_td1 and stops on climb or low taxi speed.
            first_g = int(post_ix[0])
            td_spd = float(spd[first_g]) if np.isfinite(spd[first_g]) else 0.0
            if alt[first_g] <= 30.0 and td_spd >= 20.0:
                roll_end = first_g
                prev_s = td_spd
                for m in post_ix[1:]:
                    if alt[m] > 30.0:
                        break
                    cur_s = float(spd[m]) if np.isfinite(spd[m]) else prev_s
                    if cur_s > prev_s + 5.0:
                        break
                    if cur_s >= 14.0 or float(t[m]) <= t_td1 + 15.0:
                        roll_end = int(m)
                        prev_s = min(prev_s, cur_s)
                    else:
                        break
                if roll_end > first_g or (t_td1 - t_td0) >= 1.0:
                    _, ob = _span_bounds(first_g, roll_end)
                    overrides.append(("着陆", 0.5 * (t_td0 + t_td1), ob))

    return _overlay_phase_intervals(base, overrides)


def _segment_at(segments: list[dict], t: float) -> dict | None:
    """Resolve a point on a shared boundary to the later segment."""
    return next((row for row in reversed(segments)
                 if row["start_rel_t"] - 1e-6 <= t <= row["end_rel_t"] + 1e-6), None)


def _label_at(segments: list[dict], t: float) -> str | None:
    row = _segment_at(segments, t)
    return row["label"] if row is not None else None


def _phase_at(phases: list[dict], planar: list[dict], t: float) -> dict:
    return {"flight_phase": _label_at(phases, t), "maneuver": _label_at(planar, t)}


def _phase_violations(start: float, end: float, intervals: list[tuple[float, float]]) -> dict:
    """Report the duration of every positive intersection in this visit phase."""
    duration = end - start
    intersections = []
    for index, (lo, hi) in enumerate(intervals):
        overlap = min(end, hi) - max(start, lo)
        if overlap > 0:
            intersections.append({"interval_index": index, "overlap_s": overlap,
                                  "full_coverage": isclose(overlap, duration, abs_tol=1e-6, rel_tol=0.)})
    total = sum(row["overlap_s"] for row in intersections)
    return {"overlap_s": total, "full_coverage": any(row["full_coverage"] for row in intersections),
            "intersections": intersections}


def _longer_violation(altitude: float, speed: float) -> str:
    if altitude == speed == 0:
        return "none"
    if isclose(altitude, speed, abs_tol=1e-6, rel_tol=0.):
        return "equal"
    return "altitude" if altitude > speed else "speed"


def _cross_region_timing(track: CleanTrack, report: dict) -> dict:
    """Compare first violation times and list the phase switches across visits."""
    timing = {}
    for kind in ("speed", "altitude"):
        windows = {
            rid: (intervals[0][0], intervals[-1][1])
            for rid, region in report.items() if (intervals := region[f"{kind}_violation_intervals_rel"])
        }
        timing[f"first_{kind}_violations"] = [
            {"region": rid, "first_rel_t": first, "first_utc": _utc(track, first),
             "last_end_rel_t": last, "last_end_utc": _utc(track, last)}
            for rid, (first, last) in sorted(windows.items(), key=lambda item: item[1][0])
        ]
        timing[f"earlier_first_{kind}_violation"] = [
            {"regions": [a, b], "earlier_region": (
                "equal" if isclose(windows[a][0], windows[b][0], abs_tol=1e-6, rel_tol=0.)
                else min((a, b), key=lambda rid: windows[rid][0]))}
            for a, b in combinations(windows, 2)
        ]
    switches = []
    for rid, region in report.items():
        for visit in region["visits"]:
            phases = visit["phases"]
            for left, right in zip(phases, phases[1:]):
                t = right["start_rel_t"]
                if left["flight_phase"] != right["flight_phase"] and isclose(
                    left["end_rel_t"], t, abs_tol=1e-6, rel_tol=0.
                ):
                    switches.append({"region": rid, "visit_index": visit["visit_index"],
                                     "from_phase": left["flight_phase"], "to_phase": right["flight_phase"],
                                     "time_rel": t, "time_utc": _utc(track, t)})
    timing["phase_switches"] = sorted(switches, key=lambda row: row["time_rel"])
    return timing


def _visit_maneuvers(track, ix, start, end, st, physical, neural):
    """Clip maneuvers and both kinds of violation to the same visit."""
    kin = _motion_metrics(track, ix, smooth_positions=True)
    maneuvers = {"八字绕飞", "盘旋绕飞", "跑道巡逻", "往返巡航", "其他复杂机动"}

    def clipped(rows):
        for row in rows:
            a, b = max(start, row["start_rel_t"]), min(end, row["end_rel_t"])
            if b > a:
                yield row["label"], a, b

    spans = list(clipped(physical))
    if not any(label in maneuvers for label, _, _ in spans):
        spans.extend(row for row in clipped(neural) if row[0] in maneuvers)
    spans.sort(key=lambda row: (row[0] not in maneuvers, row[1] - row[2]))
    rows = []
    for label, a, b in spans[:6]:
        overlaps = [_phase_violations(a, b, st[kind + "_violation_intervals_rel"])["overlap_s"]
                    for kind in ("speed", "altitude")]
        rows.append([label, *(round(value, 1) for value in (a, b, *overlaps))])
    turns = {key: round(kin[key + "_deg"], 1) for key in ("net_turn", "abs_turn", "pos_turn", "neg_turn")}
    return {**turns, "straightness": round(kin["straightness"], 2), "physics_planar": rows}


def _region_rules(track: CleanTrack, sem: dict, regions: list[dict], stem: str) -> dict:
    """Combine deterministic region rule violations/extrema with neural flight phases."""
    target_regions = _targets(regions, stem.split("[题目内容]")[-1])
    rules_by_region = geo_engine.parse_region_rules_text(stem)
    analysis = geo_engine.evaluate_region_rules(track, target_regions, rules_by_region)
    report: dict[str, dict] = {}
    track_phases = _task1_flight_phases(track, sem)
    planar = sem.get("planar_segments", [])
    physics = sem.get("physics_segments") or physics_segmenter.analyze_track_physics(track)
    for rid, st in analysis["regions"].items():
        visits_detail = []
        for v_idx, (v_start, v_end, _) in enumerate(st["intervals_rel"]):
            phases = []
            for row in _clip_phases(track_phases, v_start, v_end):
                a, b = row["start_rel_t"], row["end_rel_t"]
                local_planar = neural_segmenter.summarize_window_semantics(sem, a, b)["planar"]
                detail = {
                    "flight_phase": row["label"],
                    "maneuver": local_planar["dominant_label"],
                    "start_rel_t": a,
                    "end_rel_t": b,
                    "orig_start_rel_t": row.get("orig_start_rel_t", a),
                    "orig_end_rel_t": row.get("orig_end_rel_t", b),
                    "duration_s": b - a,
                }
                if len(local_planar["intervals"]) > 1:
                    detail["maneuvers"] = [
                        {"maneuver": seg["label"], "start_rel_t": seg["start_rel_t"], "end_rel_t": seg["end_rel_t"]}
                        for seg in local_planar["intervals"]
                    ]
                for kind in ("speed", "altitude"):
                    detail[f"{kind}_violation"] = _phase_violations(a, b, st[f"{kind}_violation_intervals_rel"])
                phases.append(detail)
            visits_detail.append({
                "visit_index": v_idx,
                "start_rel_t": v_start,
                "end_rel_t": v_end,
                "start_utc": _utc(track, v_start),
                "end_utc": _utc(track, v_end),
                "duration_s": v_end - v_start,
                "phases": phases,
                "visit_profile": _observed_profile(track, v_start, v_end, max_pts=8),
            })
            v_ix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= v_start - 1e-6)
                                  & (track.rel_t <= v_end + 1e-6))
            if len(v_ix) >= 4:
                visits_detail[-1]["maneuver_summary"] = _visit_maneuvers(
                    track, v_ix, v_start, v_end, st, physics.get("planar_segments", []), planar)

        def _annotate_extremum(ext: dict | None) -> dict | None:
            """Attach the phase and progress of the visit containing the observed extremum."""
            if ext is None:
                return None
            frac = ext["visit_fraction"]
            pos_tag = "早期" if frac < 0.35 else ("后期" if frac > 0.65 else "中期")
            return {**ext, **_phase_at(track_phases, planar, ext["time_rel"]), "visit_position": pos_tag}

        report[rid] = {
            "rules": rules_by_region.get(rid, {}),
            "visited": st["visited"],
            "dwell_seconds": st["dwell_seconds"],
            "speed_violation_seconds": st["speed_violation_seconds"],
            "altitude_violation_seconds": st["altitude_violation_seconds"],
            "longer_violation": _longer_violation(st["altitude_violation_seconds"], st["speed_violation_seconds"]),
            "speed_violation_intervals_rel": st["speed_violation_intervals_rel"],
            "altitude_violation_intervals_rel": st["altitude_violation_intervals_rel"],
            "speed_min": _annotate_extremum(st["speed_min"]),
            "speed_max": _annotate_extremum(st["speed_max"]),
            "altitude_min": _annotate_extremum(st["altitude_min"]),
            "altitude_max": _annotate_extremum(st["altitude_max"]),
            "visits": visits_detail,
        }
    speeds = np.flatnonzero(track.spd_valid & ~track.pos_outlier)
    global_max = None
    if speeds.size:
        i = speeds[np.argmax(track.spd[speeds])]
        t = float(track.rel_t[i])
        global_max = {"value": float(track.spd[i]), "time_rel": t, "time_utc": _utc(track, t),
                      **_phase_at(track_phases, planar, t),
                      "regions": [rid for rid, st in analysis["regions"].items()
                                  if any(a <= t <= b for a, b, _ in st["intervals_rel"])]}
    return {"regions": report, "cross_region_timing": _cross_region_timing(track, report),
            "track_speed_max": global_max, "ground_milestones_rel": _ground_milestones(track),
            "profile_columns": ["t_rel", "alt_m", "spd_ms", "vr_ms"]}


_REGION_NAME = re.compile(r"区域([A-Za-z0-9_]+)")
_VISIT_NO = r"第([一二三四五六七八九十]|\d+)次访问"
_EXTREME = r"(速度|高度)(?:的)?(最大|最小|极大|极小)值?|(最大|最小|最低|最高)(速度|高度)"
_METRIC = {"速度": "speed", "高度": "altitude"}


def _ordinal(word: str) -> int:
    """Convert visit numbers in prose to the zero-based geometry index."""
    return (int(word) if word.isdecimal() else "零一二三四五六七八九十".index(word)) - 1


def _extreme_key(match) -> str:
    """Normalize both word orders for extrema."""
    metric, adjective, prefix, noun = match.groups()
    return _METRIC[metric or noun] + ("_min" if (adjective or prefix)[-1] in "小低" else "_max")


_PHASE = "(?:" + "|".join(neural_segmenter.PHASE_CLASSES) + ")"
_VIOLATION = {"speed": r"超速|速度违规|速度超限", "altitude": r"高度违规|高度超限"}


_GLOBAL_SCOPE_RE = re.compile(r"全轨迹|全程|全航迹|整条航迹|整段航迹|整体")


def _region_clauses(text):
    """Carry an omitted subject forward, clearing scope on a new region or global clause."""
    rid = visit = ""
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"((?:仅|只)(?:包含|包括|经历|有)(?:了|过)?(?:一个|单一)?阶段)(?:[，,](?:即|为)|[：:](?:即|为)?)",
                  r"\1即", text)
    for i, part in enumerate(re.split("[；;。]", text), 1):
        for clause in re.split(r"[，,](?!而非|而不是)|而(?=区域)", part):
            if not clause:
                continue
            names = _REGION_NAME.findall(clause)
            if len(names) > 1:
                rid = visit = ""
                yield i, clause
                continue
            if not names and _GLOBAL_SCOPE_RE.search(clause):
                rid = visit = ""
                yield i, clause
                continue
            if names:
                rid, visit = names[0], ""
            elif rid:
                clause = "区域" + rid + clause
            nums = list(re.finditer(_VISIT_NO, clause))
            if nums:
                visit = nums[0][0] if len(nums) == 1 else ""
            elif visit and not re.search(r"全轨迹|所有访问|每次访问|各次访问", clause):
                clause = re.sub(r"^(区域[A-Za-z0-9_]+)", rf"\1{visit}", clause, count=1)
            yield i, clause


_INTERNAL_MANEUVERS = (
    "航迹盘旋机动", "盘旋机动", "航迹8字形机动", "8字形机动", "跑道形机动", "平行往返扫掠机动", "复杂机动",
)
_INTERNAL_LABELS = (*neural_segmenter.PHASE_CLASSES, "初始爬升")
_INTERNAL_PHASE = "(?:" + "|".join((*_INTERNAL_LABELS, *_INTERNAL_MANEUVERS)) + ")"
_INTERNAL_ONLY = rf"(?:仅|只)(?:包含|包括|经历|存在|出现|有|处于|为)(?:了|过)?(?:(?:一个|单一)?阶段(?:即|为))?({_INTERNAL_PHASE})"
_INTERNAL_ABSENT = rf"(?:未出现|未经历|不含|不包含|没有(?:出现|经历)?|不存在|未发生)(?:过|任何)?({_INTERNAL_PHASE})"
_INTERNAL_CONTRAST = rf"(?:而非|而不是)(?:处于)?({_INTERNAL_PHASE})"
_INTERNAL_DENY = rf"(?:(?:未出现|未经历|不含|不包含|没有(?:出现|经历)?|不存在|未发生)(?:过|任何)?|(?:而非|而不是)(?:处于)?)({_INTERNAL_PHASE})"
_TEMPORAL_SUBSCOPE_RE = re.compile(r"进入时|入区时|离开时|出区时|前期|后期|前半段|后半段|起初|最初|随后|接着|然后|之后|最后|最终|开始时|结束时|先.+后")


def _internal_region_contradictions(option_text) -> list[str]:
    """Match phase exclusions and positive references only in compatible scopes."""
    all_regions = sorted(set(_REGION_NAME.findall(re.sub(r"\s+", "", option_text))))
    default_region = all_regions[0] if len(all_regions) == 1 else ""
    bans, references = [], []
    last_temporal = {}
    for i, clause in _region_clauses(option_text):
        names = _REGION_NAME.findall(clause)
        visits = re.findall(_VISIT_NO, clause)
        if len(names) > 1 or len(visits) > 1:
            continue
        rid = names[0] if names else ("" if _GLOBAL_SCOPE_RE.search(clause) else default_region)
        scope = (rid, _ordinal(visits[0]) if visits else None)
        is_temporal = bool(_TEMPORAL_SUBSCOPE_RE.search(clause))
        for m in re.finditer(_INTERNAL_ABSENT, clause):
            bans.append((scope, m[1]))
        for m in re.finditer(_INTERNAL_CONTRAST, clause):
            # A contrast attached to an entry/exit sub-phase (e.g. "进入时处于巡航，而非爬升")
            # does not ban that phase elsewhere in the same visit.
            if not (is_temporal or last_temporal.get((i, scope), False)):
                bans.append((scope, m[1]))
        if is_temporal:
            last_temporal[(i, scope)] = True
        for m in re.finditer(_INTERNAL_ONLY, clause):
            if re.search("违规|超速|超限|时间窗", clause[:m.start()]):
                continue
            if not re.match(rf"(?:阶段)?(?:和|及|与|、|以及|至|到){_INTERNAL_PHASE}", clause[m.end():]):
                bans.extend((scope, label) for label in _INTERNAL_LABELS if label != m[1])
        positive = re.sub(_INTERNAL_DENY, "", clause)
        for m in re.finditer(_INTERNAL_PHASE, positive):
            if re.search(r"未|不在|没有|并非|不处于", positive[max(0, m.start()-5):m.start()]):
                continue
            if re.search(r"阶段|出现在|起始于|处于|包含|经历|存在|进入|离开|先.+后", positive):
                references.append((scope, m[0], i))
    def _banned(rid, visit, label):
        for (b_rid, b_visit), b_label in bans:
            if b_label != label:
                continue
            if b_rid != "" and b_rid != rid:
                continue
            if b_visit in (visit, None):
                return True
        return False
    return list(dict.fromkeys(
        f"分句{i}矛盾 选项内部自相矛盾：区域{rid}排除{label}，又引用{label}阶段"
        for (rid, visit), label, i in references
        if _banned(rid, visit, label)
    ))


def _visit_trend(visit):
    """Summarize observed changes separately within each half and tail of a single visit."""
    profile = visit.get("visit_profile", [])
    alt = [(r[0], r[1]) for r in profile if r[1] is not None]
    speed = [r[2] for r in profile if len(r) > 2 and r[2] is not None]
    if len(alt) < 2:
        return {}
    t, h = np.asarray(alt, dtype=float).T
    a, b = visit["start_rel_t"], visit["end_rel_t"]
    mid = (a + b) / 2.
    def summary(x):
        return (float(x[-1]-x[0]), float(np.ptp(x)),
                float(max(x-np.minimum.accumulate(x))), float(max(np.maximum.accumulate(x)-x)))
    delta, span, gain, drop = summary(h)
    halves = [summary(x) if len(x) >= 2 else None for x in (h[t <= mid], h[t >= mid])]
    thirds = [summary(x) if len(x) >= 2 else None for x in (h[t <= a + (b-a)/3.], h[t >= b - (b-a)/3.])]
    return dict(start=h[0], end=h[-1], low=min(h), high=max(h), delta=delta, span=span,
                gain=gain, drop=drop, halves=halves, thirds=thirds,
                landing=bool(len(speed) >= 2 and h[-1] <= 30 and speed[0] > 30 and
                             (speed[-1] < 15 or (h[0] >= 300 and speed[-1] <= 25 and speed[-1] < .5*speed[0]))))


def _visit_phase_checks(clause, tag, v, trend, unique):
    if not trend or re.search("违规|超限|超速", clause):
        return
    d = trend["delta"]
    rising = d >= 350 or trend["gain"] >= 400
    falling = d <= -350 or trend["drop"] >= 400
    enroute_rising = rising and (trend["low"] > 120 or trend["high"] >= 1500)
    enroute_falling = falling and not trend["landing"] and (trend["low"] > 120 or trend["high"] >= 1500)
    flat = trend["span"] < 80 and trend["low"] > 60
    detail = (f"{tag}高度{trend['start']:.0f}→{trend['end']:.0f}m"
              f"（范围{trend['low']:.0f}~{trend['high']:.0f}）")
    only = re.search(_INTERNAL_ONLY, clause)
    if only and re.match(rf"(?:阶段)?(?:和|及|与|、|以及|至|到){_INTERNAL_PHASE}", clause[only.end():]):
        only = None
    first, last = trend["halves"]
    t_first, t_last = trend.get("thirds") or (None, None)
    reversal = (trend["gain"] >= 350 and trend["drop"] >= 350 and t_first and t_last
                and t_first[0] >= 250 and t_last[0] <= -250)
    if unique:
        for anchor, edge in ((r"进入时|入区时|前期|前半段", t_first), (r"离开时|出区时|后期|后半段", t_last)):
            match = re.search(rf"(?:{anchor})[^未无不非]{{0,6}}?(航路巡航|平飞|航路爬升|航路下降)", clause)
            if not edge or not match or "没有" in match[0]:
                continue
            delta, span = edge[:2]
            if ((match[1] in ("航路巡航", "平飞") and abs(delta) >= 300)
                    or (match[1] == "航路爬升" and (delta <= -250 or span < 60))
                    or (match[1] == "航路下降" and (delta >= 250 or span < 60))):
                yield False, detail + f"，{match[0]}与该段实测高度变化{delta:+.0f}m不符"
    if only and ((reversal and only[1] in _INTERNAL_LABELS)
                 or (only[1] == "航路巡航" and (rising or falling))
                 or (only[1] == "航路爬升" and (falling or flat))
                 or (only[1] == "航路下降" and (rising or flat))):
        yield False, detail + "，非单一" + only[1]
    deny_labels = list(re.findall(_INTERNAL_ABSENT, clause))
    if not _TEMPORAL_SUBSCOPE_RE.search(clause):
        deny_labels.extend(re.findall(_INTERNAL_CONTRAST, clause))
    for label in deny_labels:
        if (label == "航路下降" and (enroute_falling or reversal)) or (label == "航路爬升" and (enroute_rising or reversal)):
            yield False, detail + "，不能排除" + label
    positive = re.sub(_INTERNAL_DENY, "", clause)
    if flat and unique and not only and re.search(r"(?<!不)(?:存在|出现|经历|包含)(?:了|过)?航路(?:爬升|下降)", positive):
        yield False, detail + "，全段平稳"
    pair = None
    if first and last:
        if abs(first[0]) >= 300 and (last[1] < 80 or (t_last and t_last[1] < 80)):
            pair = ("航路爬升" if first[0] > 0 else "航路下降", "航路巡航")
        elif (first[1] < 80 or (t_first and t_first[1] < 80)) and abs(last[0]) >= 300:
            pair = ("航路巡航", "航路爬升" if last[0] > 0 else "航路下降")
    if unique and d <= -500 and trend["gain"] < 80 and re.search(r"前一阶段为航路爬升|包含航路爬升|经历航路爬升", positive):
        yield False, detail + "，全程持续下降未爬升"
    if unique and d >= 500 and trend["drop"] < 80 and re.search(r"前一阶段为航路下降|包含航路下降|经历航路下降", positive):
        yield False, detail + "，全程持续爬升未下降"
    labels = re.findall(_PHASE, positive)
    if trend["landing"] and trend["start"] >= 300:
        if unique and tuple(labels) == ("进近", "航路下降"):
            yield False, detail + "，末段已接地着陆，非进近→航路下降"
        if unique and set(labels) == {"进近", "着陆"}:
            pair = ("进近", "着陆")
        if re.search(r"(?:未出现|未经历|不含|不包含|没有)着陆", clause):
            yield False, detail + "，末段实测接地着陆，不能排除着陆"
    if pair and re.search(r"不存在阶段转换|没有阶段转换|无阶段转换|未发生阶段转换", clause):
        yield False, detail + "，" + "→".join(pair)
    if not unique or len(labels) != 2 or not re.search(r"先|后|进入|离开|转为|转入|→|->|依次", clause):
        return
    if set(labels) == {"起飞", "航路爬升"} and d > 300 and trend["drop"] < 80:
        if tuple(labels) == ("航路爬升", "起飞"):
            yield False, detail + "，单调爬升不可能先航路爬升后起飞"
            return
        if trend["start"] > 60 and len(v.get("phases", [])) == 1:
            yield None, detail + "，模型仅一段，起飞与航路爬升切换待核"
            return
        pair = ("起飞", "航路爬升")
    if set(labels) == {"着陆", "滑行"} and trend["landing"]:
        pair = ("着陆", "滑行")
    if pair and set(labels) == set(pair):
        yield tuple(labels) == pair, detail + "，" + "→".join(pair)


def _violation_start_motion(track, visit, start):
    """Refute a turning-maneuver onset only when BOTH local and enclosing windows are straight.

    Using both [-60, +120] and [-180, +180] prevents false contradictions on straight diagonal
    legs or maneuver exits (where one side turns sharply), while cleanly refuting genuine
    straight-flight onsets whose surrounding corridor has no loop or sustained turning.
    """
    t_min = float(track.rel_t[0]) if track.rel_t.size else visit["start_rel_t"]
    t_max = float(track.rel_t[-1]) if track.rel_t.size else visit["end_rel_t"]
    lo = max(t_min, start - 60.)
    hi = min(t_max, start + 120.)
    ix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= lo) & (track.rel_t <= hi))
    if len(ix) < 6 or (float(track.rel_t[ix[-1]] - track.rel_t[ix[0]]) < 60.):
        return None
    if float(track.rel_t[ix[0]]) > start + 15. or float(track.rel_t[ix[-1]]) < start + 30.:
        return None
    motion = _motion_metrics(track, ix, smooth_positions=True)
    if not (motion["straightness"] >= .86 and motion["abs_turn_deg"] < 80.):
        return None
    w_lo = max(t_min, start - 180.)
    w_hi = min(t_max, start + 180.)
    wix = np.flatnonzero(~track.pos_outlier & (track.rel_t >= w_lo) & (track.rel_t <= w_hi))
    if len(wix) >= 4:
        wide = _motion_metrics(track, wix, smooth_positions=True)
        if not (wide["straightness"] >= .85 and wide["abs_turn_deg"] < 100.):
            return None
    return motion


def _visit_violation_checks(clause, tag, v, trend, region, unique, track=None):
    a, b = v["start_rel_t"], v["end_rel_t"]
    for kind, pattern in _VIOLATION.items():
        if not re.search(pattern, clause) or kind+"_violation_intervals_rel" not in region:
            continue
        intervals = region[kind+"_violation_intervals_rel"]
        spans = [(max(a, x), min(b, y)) for x, y in intervals if min(b, y) > max(a, x)]
        onset = re.search(rf"第([一二三四五六七八九十]|\d+)个(?:{pattern})(?:区间)?的?起始时刻"
                          r"(?<!未)(?<!不)(?<!并非)处于(?:航迹)?(8字形机动|八字形机动|盘旋机动|跑道形机动)阶段之?内", clause)
        has_racetrack = "跑道巡逻" in (v.get("maneuver_summary") or {}).get("physics_planar", [])
        if onset and track is not None and not (onset[2] == "跑道形机动" and has_racetrack):
            index = _ordinal(onset[1])
            if 0 <= index < len(intervals):
                start = intervals[index][0]
                if a <= start < b and (motion := _violation_start_motion(track, v, start)):
                    yield False, (f"{tag}.{kind}违规起点{start:.1f}s附近实测直飞，"
                                  f"直度{motion['straightness']:.2f}，总转{motion['abs_turn_deg']:.1f}°，"
                                  f"不支持{onset[2]}")
        if (re.search(_VISIT_NO+"|每次访问|各次访问|两次访问", clause)
                and not re.search(_EXTREME+"|阶段|时刻|早于|晚于", clause)):
            if re.search(r"记录到|发生|触发|出现|存在|有过|仅第|均有|均无", clause):
                negative = bool(re.search(r"未|没有|不存在|均无", clause))
                yield bool(spans) != negative, f"{tag}.{kind}违规{len(spans)}段"
        if not unique or "阶段" not in clause:
            continue
        if not spans:
            if re.search("覆盖|起始时刻|重合", clause) and not re.search("未|没有|不存在", clause):
                yield False, f"{tag}未记录{kind}违规时段"
            continue
        full = len(spans) == 1 and spans[0][0] <= a+1e-6 and spans[0][1] >= b-1e-6
        entry = spans[0][0] <= a+1e-6
        if kind == "altitude" and (bounds := region.get("rules", {}).get("altitude_range")) and trend:
            lo, hi = bounds
            entry |= not lo <= trend["start"] <= hi
        phase = re.search(rf"({_PHASE})阶段", clause)
        if not phase:
            continue
        label = phase[1]
        fact = f"{tag}.{kind}违规{spans[0][0]:.1f}~{spans[0][1]:.1f}s"
        if full and re.search("仅.*[前后]半段|只.*[前后]半段|未覆盖.*全部", clause):
            yield False, fact + "覆盖全程"
        elif re.search("覆盖.*(?:全部|整个|全程|所有)", clause):
            if full:
                yield True, fact + "覆盖全程"
            else:
                for ph in v.get("phases", []):
                    if ph["flight_phase"] == label:
                        x, y = ph["start_rel_t"], ph["end_rel_t"]
                        overlap = _phase_violations(x, y, spans)["overlap_s"]
                        yield None, f"{fact}，模型{label}重叠{overlap:.1f}/{y-x:.1f}s"
        if entry and re.search(r"起始|开始", clause) and re.search("重合|一致|相同|起始于|开始于", clause):
            initial = None
            if trend and trend["landing"] and trend["start"] <= 450:
                initial = "着陆"
            elif trend and trend["start"] <= 60 and trend["delta"] > 300:
                initial = "起飞"
            if initial:
                yield label == initial, fact + "入区即违规，起始为" + initial
            elif v.get("phases"):
                yield None, fact + "入区即违规，模型首阶段" + v["phases"][0]["flight_phase"]


def _extremum_checks(clause, rid, r, visits, nums):
    m = re.search(_EXTREME, clause)
    if not m:
        return
    key = _extreme_key(m)
    item = r.get(key)
    if not item:
        return
    t = item.get("time_rel", item.get("t_rel"))
    if t is None:
        return
    fact = f"{rid}.{key}@{t:.1f}s"
    index = next((i for i, v in enumerate(visits) if v["start_rel_t"] <= t <= v["end_rel_t"]), None)
    if nums and index not in nums:
        return
    visit = visits[index] if index is not None else None
    if order := re.search(rf"出现在({_PHASE})阶段(开始|结束)之([前后])", clause[m.end():]):
        if re.search(r"(?:未|不|没|没有|非|并非)\s*$", clause[m.end():m.end()+order.start()]):
            return
        bounds = [(ph.get("orig_start_rel_t", ph["start_rel_t"]), ph.get("orig_end_rel_t", ph["end_rel_t"]))
                  for i, v in enumerate(visits) if not nums or i in nums
                  for ph in v.get("phases", []) if ph["flight_phase"] == order[1]]
        if bounds:
            edges = [pair[int(order[2] == "结束")] for pair in bounds]
            if min(abs(t - edge) for edge in edges) < 15.:
                status = None
            else:
                agrees = [t < edge if order[3] == "前" else t > edge for edge in edges]
                # A repeated phase may straddle the extremum. Avoid guessing which occurrence.
                status = agrees[0] if len(set(agrees)) == 1 else None
            yield status, f"{fact}，模型{order[1]}阶段{order[2]}秒数{[round(x, 1) for x in edges]}"
        return
    if visit and visit["end_rel_t"] > visit["start_rel_t"]:
        frac = (t-visit["start_rel_t"])/(visit["end_rel_t"]-visit["start_rel_t"])
        if pos := re.search("早期|后期|中期", clause):
            actual = "早期" if frac < .35 else "后期" if frac > .65 else "中期"
            yield pos[0] == actual, f"{fact}位于访问{frac:.0%}"
        if phase := re.search(r"(着陆|滑行|进近)阶段", clause):
            trend = _visit_trend(visit)
            if trend and trend["landing"]:
                h = [(abs(row[0]-t), row[1]) for row in visit["visit_profile"] if row[1] is not None]
                height = min(h)[1]
                observed = None
                if key.startswith("speed") and height <= 450:
                    if item["value"] > 30 and trend["start"] <= 450:
                        observed = "着陆"
                    elif height <= 60 and item["value"] < 15 and frac > .5:
                        observed = "滑行"
                elif height >= 700 and trend["delta"] < -300:
                    observed = "进近"
                if observed:
                    yield phase[1] == observed, f"{fact}近{height:.0f}m，{observed}"
    if order := re.search(r"(早于|晚于)首次(高度违规|超速|速度超限|速度违规)的?(起始|开始|结束)", clause):
        kind = "altitude" if order[2] == "高度违规" else "speed"
        intervals = r.get(kind+"_violation_intervals_rel", [])
        if intervals:
            edge = intervals[0][int(order[3] == "结束")]
            yield (t < edge if order[1] == "早于" else t > edge), f"{fact},首次{kind}{order[3]}{edge:.1f}s"
    if re.search(r"(?:超限|超速|违规)时间窗", clause):
        kind = "altitude" if "高度违规" in clause else "speed"
        if kind+"_violation_intervals_rel" not in r:
            return
        inside = any(x <= t <= y for x, y in r[kind+"_violation_intervals_rel"])
        limit = r.get("rules", {}).get("speed_max")
        if kind == "speed" and key.startswith("speed") and limit is not None:
            inside = inside and item["value"] > limit
        if re.search("之内|之中|窗内|之外|窗外", clause):
            yield inside != bool(re.search("之外|窗外|不在|不处于", clause)), f"{fact}{'在' if inside else '不在'}违规窗"


def _region_clause_checks(clause: str, regions: dict, track=None):
    """Resolve region and visit scope before comparing measured facts."""
    clause = re.sub(r"第([一二三四五六七八九十]|\d+)(?:次)?[/、和及与]第?([一二三四五六七八九十]|\d+)次访问",
                    r"第\1次访问和第\2次访问", clause)
    names = list(_REGION_NAME.finditer(clause))
    if any(m[1] not in regions for m in names):
        return
    if re.search("不早于|不晚于|不高于|不低于|不大于|不小于|并非", clause):
        return
    if len(names) == 2 and names[0][1] != names[1][1]:
        x, y = names[0][1], names[1][1]
        left, right = regions[x], regions[y]
        first, second = clause[names[0].end():names[1].start()], clause[names[1].end():]
        comp = re.search(r"(高于|低于|大于|小于|早于|晚于|之前|之后)", clause)
        if not comp:
            return
        sign = 1 if comp[0] in {"高于", "大于", "晚于", "之后"} else -1
        m = re.search(_EXTREME, first)
        if m and comp[0] in {"高于", "低于", "大于", "小于"}:
            a = _extreme_key(m)
            b = _extreme_key(n) if (n := re.search(_EXTREME, second)) else a
            if left.get(a) and right.get(b) and a.split("_")[0] == b.split("_")[0]:
                v, w = left[a]["value"], right[b]["value"]
                delta = (v - w) * sign
                if abs(delta) > .1:
                    yield delta > 0, f"{x}.{a}={v:.1f},{y}.{b}={w:.1f}"
            return
        if comp[0] not in {"早于", "晚于", "之前", "之后"} or re.search(r"阶段|转入|转换|没有|未|不", clause):
            return
        fields = [kind+"_violation_intervals_rel" for kind, pattern in _VIOLATION.items()
                  if re.search(pattern, clause)]
        if not fields and "访问" in clause:
            fields = ["visits"]
        def span(region, field):
            data = region.get(field)
            if not data:
                return None
            if field == "visits":
                return data[0]["start_rel_t"], data[-1]["end_rel_t"]
            return data[0][0], data[-1][1]
        for field in fields:
            u, v = span(left, field), span(right, field)
            if u and v:
                diff = (u[0]-v[0])*sign
                separated = u[1] < v[0] or v[1] < u[0]
                if abs(diff) > .1 and ("首次" in clause or separated or "完全" in clause):
                    yield diff > 0 and (separated or "首次" in clause), (
                        f"{field} {x}:{u[0]:.1f}~{u[1]:.1f},{y}:{v[0]:.1f}~{v[1]:.1f}s")
        return
    if len(names) == 1:
        rid = names[0][1]
    elif not names and len(regions) == 1:
        rid = next(iter(regions))
    else:
        return
    r = regions[rid]
    visits = r.get("visits", [])
    nums = [_ordinal(m[1]) for m in re.finditer(_VISIT_NO, clause)]
    if any(i < 0 or i >= len(visits) for i in nums):
        return
    selected = nums or list(range(len(visits)))
    for kind, pattern in _VIOLATION.items():
        match = re.search(rf"在({_PHASE})阶段(?:之)?内存在(?:{pattern})", clause)
        if not match or re.search(r"(?:未|不|没|没有|非|并非|无)\s*$", clause[:match.start()]):
            continue
        phases = [ph for i in selected for ph in visits[i].get("phases", [])]
        matched_phases = [ph for ph in phases if ph["flight_phase"] == match[1]]
        overlaps = [ph.get(kind+"_violation", {}).get("overlap_s") for ph in matched_phases]
        if overlaps and all(x == 0. for x in overlaps) and any(
            ph.get(kind+"_violation", {}).get("overlap_s", 0.) > 0 for ph in phases
        ):
            v_spans = r.get(kind+"_violation_intervals_rel", [])
            min_sep = min(
                (max(0., max(a - y, x - b))
                 for ph in matched_phases
                 for a, b in [(ph.get("orig_start_rel_t", ph["start_rel_t"]), ph.get("orig_end_rel_t", ph["end_rel_t"]))]
                 for x, y in v_spans),
                default=float("inf"),
            )
            status = False if min_sep >= 15. else None
            yield status, f"{rid}模型{match[1]}阶段共{len(overlaps)}段，{kind}违规重叠0.0s，违规在其他阶段"
    for index in selected:
        v = visits[index]
        tag = f"{rid}访问{index+1}"
        trend = _visit_trend(v)
        yield from _visit_phase_checks(clause, tag, v, trend, len(selected) == 1)
        yield from _visit_violation_checks(clause, tag, v, trend, r, len(selected) == 1, track)
    if len(nums) == 1 and re.search(r"仅(?:在|有)?第|只有第", clause) and not re.search(_EXTREME, clause):
        for kind, pattern in _VIOLATION.items():
            if re.search(pattern, clause) and kind+"_violation_intervals_rel" in r:
                spans = r[kind+"_violation_intervals_rel"]
                actual = [j for j, v in enumerate(visits) if any(
                    min(v["end_rel_t"], b) > max(v["start_rel_t"], a) for a, b in spans)]
                yield actual == nums, f"{rid}.{kind}违规访问{[i+1 for i in actual]}"
    yield from _extremum_checks(clause, rid, r, visits, nums)
    if len(nums) == 2 and (comp := re.search("早于|晚于", clause)):
        u, v = [visits[i] for i in nums]
        if u["end_rel_t"] < v["start_rel_t"] or u["start_rel_t"] > v["end_rel_t"]:
            # Non-overlap can refute a phase order but cannot prove phase existence.
            if (u["start_rel_t"] < v["start_rel_t"]) != (comp[0] == "早于"):
                yield False, f"{rid}访问{nums[0]+1}与{nums[1]+1}的时间先后相反"
    if len(nums) == 1 and re.search("出现在|发生在|位于", clause):
        if m := re.search(_EXTREME, clause):
            key = _extreme_key(m)
            if r.get(key) and r[key].get("visit_index") is not None:
                idx = r[key]["visit_index"]
                yield idx == nums[0], f"{rid}.{key}在访问{idx+1}"
        elif re.search(r"所有|全部|均发生|仅在", clause):
            kind = "altitude" if "高度违规" in clause else "speed" if "超速" in clause else None
            if kind and (intervals := r[f"{kind}_violation_intervals_rel"]):
                v = visits[nums[0]]
                fits = all(a >= v["start_rel_t"]-.1 and b <= v["end_rel_t"]+.1 for a, b in intervals)
                yield fits, f"{rid}.{kind}违规{'全在' if fits else '未全在'}访问{nums[0]+1}"
    if len(nums) == 1 and (metric := re.search("(高度|速度)极值", clause)):
        kind = _METRIC[metric[1]]
        for suffix in ("_min", "_max"):
            item = r.get(kind + suffix)
            if item and item.get("visit_index") is not None:
                yield None, f"{rid}.{kind}{suffix}在访问{item['visit_index']+1}"
    if "阶段" in clause and (edge := re.search(r"(开始|起始|结束)时刻(?:为|约为)(\d+(?:\.\d+)?)秒", clause)):
        kind = "speed" if "超速" in clause else "altitude" if "高度违规" in clause else None
        if kind:
            intervals = r.get(kind+"_violation_intervals_rel", [])
            seconds = float(edge[2])
            k = int(edge[1]=="结束")
            matching = [pair for pair in intervals if abs(pair[k]-seconds)<=.15]
            if len(matching)==1:
                a,b = matching[0]
                for j,v in enumerate(visits):
                    if min(v["end_rel_t"],b)-max(v["start_rel_t"],a)<=0:
                        continue
                    phases=[ph["flight_phase"] for ph in v.get("phases",[])
                            if min(b,ph["end_rel_t"])-max(a,ph["start_rel_t"])>0]
                    yield None,f"{kind}区间{a:.1f}~{b:.1f}s，访问{j+1}，模型估计阶段{','.join(phases)}"
    if nums:
        return
    if re.search(r"未被进入|从未被进入|不曾被进入|没有被进入|从未进入|不曾进入|从未访问|不曾访问|未进入(?!.*阶段)", clause):
        yield not r["visited"], f"{rid}共{len(visits)}次访问"
    elif (not visits and not r.get("visited")
          and not re.search(r"未|没有|从未|不曾|绝未|不含|不包含|不存在|并非|均无|不(?:被|会|曾|存在|含|包含|属于|在)", clause)
          and re.search(r"被进入|进入了|进入过|到访过|访问过|(?:包含|经历|存在|处于).{0,10}阶段|(?:触发|出现).{0,8}(?:超速|违规)", clause)):
        yield False, f"{rid}共0次访问（未被进入）"
        return
    if "高度违规" in clause and "超速" in clause and (m := re.search(r"(?:更|较)(长|短)|长于|短于", clause)):
        speed, alt = r["speed_violation_seconds"], r["altitude_violation_seconds"]
        first_alt = clause.index("高度违规") < clause.index("超速")
        if abs(speed-alt) > .1:
            yield ((alt > speed) == first_alt) == ("长" in m[0]), f"{rid}高度违规{alt:.1f}s,超速{speed:.1f}s"
    for kind, pattern in _VIOLATION.items():
        if not re.search(pattern, clause) or "阶段" in clause or not any(
            kind+suffix in r for suffix in ("_violation_seconds", "_violation_intervals_rel")
        ):
            continue  # Phase-local presence cannot be inferred from a region total.
        intervals = r.get(kind+"_violation_intervals_rel", [])
        actual = r.get(kind+"_violation_seconds", sum(y-x for x, y in intervals))
        if m := re.search(r"([一二三四五六七八九十]|\d+)段(?:" + pattern + ")", clause):
            count = len(intervals)
            yield count == _ordinal(m[1])+1, f"{rid}.{kind}违规{count}段"
        elif m := re.search(r"(未触发|未出现|没有出现|没有触发|没有|未发生|不存在|触发了?|出现了?|存在)(?:限速规则中的|任何|过)?(?:" + pattern + ")", clause):
            positive = m[1].startswith(("触发", "出现", "存在"))
            yield positive == (actual > 0), f"{rid}.{kind}违规{actual:.1f}s"


def _region_checks(options: dict, evidence: dict, track=None) -> dict:
    """Index facts by semicolon-delimited clause and distinguish partial checks from whole claims."""
    checks = {}
    for key, text in options.items():
        facts = [(0, fact) for fact in _internal_region_contradictions(text)]
        for i, clause in _region_clauses(text):
            if re.search("全(?:轨迹|航迹)", clause) and re.search("速度最大|最高速度|最大速度", clause):
                maximum = evidence.get("track_speed_max")
                match = _REGION_NAME.search(clause)
                if match and maximum and "regions" in maximum:
                    inside = match[1] in maximum["regions"]
                    status = "吻合" if inside else "矛盾"
                    facts.append((int(inside), f"分句{i}{status} 全轨迹最大速度在区域{maximum['regions']}"))
                continue
            for ok, fact in _region_clause_checks(clause, evidence["regions"], track):
                status = ("阶段估计" if "模型" in fact else "实测") if ok is None else ("吻合" if ok else "矛盾")
                facts.append((2 if ok is None else int(ok), f"分句{i}{status} {fact}"))
        checks[key] = list(dict.fromkeys(f for _, f in sorted(facts)))[:10]
    return checks


def _region_accounting(track: CleanTrack, regions: list[dict], stem: str) -> dict:
    """Build exact deterministic snapshot or time-windowed accounting for asked regions."""
    target_regions = _targets(regions, stem)
    # Detect point-in-time snapshot question: "在相对时刻292秒，目标位于哪些区域内"
    rel_match = _REL.search(stem)
    if rel_match and rel_match.group(2) is None and re.search(r"位于|位置关系|哪些区域", stem):
        rel_t = float(rel_match.group(1))
        loc = geo_engine.locate_regions_at_rel_time(track, target_regions, rel_t)
        return {
            "mode": "snapshot",
            "target_regions": [r["区域编号"] for r in target_regions],
            "snapshot": loc,
        }
    window_rel = None
    if rel_match and rel_match.group(2) is not None:
        window_rel = (float(rel_match.group(1)), float(rel_match.group(2)))
    analysis = geo_engine.analyze_regions_for_track(track, target_regions, window_rel=window_rel)
    return {
        "mode": "window_accounting",
        "target_regions": [r["区域编号"] for r in target_regions],
        "window_rel": list(window_rel) if window_rel is not None else None,
        "regions": analysis["regions"],
        "entry_order": analysis["entry_order"],
    }


def _detect_subtype(sample: dict, stem: str, options: dict[str, str]) -> str:
    """Classify Task 1 question into 1A (narrative), 1B (sequence), 1C (rules), or 1D (region)."""
    text = get_query_text(sample)
    if "区域" in sample and sample.get("区域"):
        if "[区域规则]" in text:
            return "1C"
        return "1D"
    if any(_CLOCK.search(opt) for opt in options.values()):
        return "1A"
    return "1B"


def _extract_answer_letter(payload: dict) -> str | None:
    """Extract a valid A/B/C/D answer letter from the LLM JSON payload."""
    for field in ("answer", "选项", "结果", "choice"):
        raw = payload.get(field)
        if isinstance(raw, str):
            raw = unicodedata.normalize("NFKC", raw)
            match = re.fullmatch(r"\s*(?:(?:选项|答案(?:是|为)?|OPTION|ANSWER)\s*[:：]?\s*)?[(（]?([A-D])[)）.。]?\s*", raw, re.I)
            if match:
                return match[1].upper()
    return None


def _clock_tuple(text: str | None) -> tuple:
    """Normalize a Chinese UTC clock to day, hour, minute and fractional second."""
    m = _CLOCK.fullmatch(text.strip()) if text else None
    return (int(m[1]) if m[1] else None, int(m[2]), int(m[3]), float(m[4] or 0)) if m else ()


def _region_option_scores(
    options: dict[str, str], evidence: dict, *, require_full_coverage: bool = False,
) -> dict[str, tuple[int, int]]:
    """Count checked claims and optionally require geometry to cover every clause."""
    ids = {re.sub(r"^区域\s*", "", rid).casefold(): rid for rid in evidence["target_regions"]}
    if not ids:
        return {} if require_full_coverage else {key: (0, 0) for key in options}
    name = r"区域\s*(" + "|".join(map(re.escape, sorted(ids, key=len, reverse=True))) + r")(?![A-Za-z0-9_])"
    region_name = re.compile(name, re.I)
    heading = re.compile(name + r"\s*[：:]", re.I)
    clock_list = rf"(?:{_CLOCK.pattern})(?:\s*、\s*(?:{_CLOCK.pattern}))*"
    scores = {}
    for key, text in options.items():
        text = text.strip().rstrip("。")
        checks = []
        covered = True
        if evidence["mode"] == "snapshot":
            snap = evidence["snapshot"]
            if clock := _CLOCK.match(text):
                checks.append(_clock_tuple(clock[0]) == _clock_tuple(snap["time_utc"]))
                text = text[clock.end():].strip()
            if text == "目标不在任何待判断区域内":
                checks.append(not snap["inside_regions"])
            elif inside := re.fullmatch(rf"目标位于(?P<regions>{name}(?:\s*、\s*{name})*)内", text, re.I):
                found = {ids[m[1].casefold()] for m in region_name.finditer(inside["regions"])}
                checks.append(found == set(snap["inside_regions"]))
            else:
                covered = False
        else:
            st = None
            for clause in filter(None, map(str.strip, re.split(r"[，,。；;\n]", text))):
                if match := heading.match(clause):
                    st = evidence["regions"][ids[match[1].casefold()]]
                    clause = clause[match.end():].strip()
                if order := re.fullmatch(rf"区域进入顺序(?:为|是)\s*{name}(?:\s*→\s*{name})*", clause, re.I):
                    found = [ids[m[1].casefold()] for m in region_name.finditer(order[0])]
                    checks.append(found == evidence["entry_order"])
                elif clause in {"无进入顺序", "范围内没有新的区域进入事件"}:
                    checks.append(not evidence["entry_order"])
                elif st is None:
                    covered = False
                elif clause in {"未到访该区域", "未到访", "无区域内活动", "到访过该区域", "到访过", "有区域内活动"}:
                    checks.append(st["visited"] == (clause.startswith("到访过") or clause == "有区域内活动"))
                elif clause in {"是", "否"}:
                    checks.append(bool(st["entry_times_utc"]) == (clause == "是"))
                elif m := re.fullmatch(
                    rf"(?:范围|窗口)?(?P<edge>开始|结束)时(?:[（(](?P<clock>{_CLOCK.pattern})[）)])?"
                    r"(?P<state>已在区内|仍在区内|不在区内)", clause,
                ):
                    edge = "start" if m["edge"] == "开始" else "end"
                    checks.append(st[f"inside_at_window_{edge}"] == (m["state"] != "不在区内"))
                    if m["clock"]:
                        checks.append(_clock_tuple(m["clock"]) == _clock_tuple(st.get(f"window_{edge}_utc")))
                elif m := re.fullmatch(r"从区外进入\s*(\d+)\s*次", clause):
                    checks.append(int(m[1]) == st["outside_entry_count"])
                elif m := re.fullmatch(rf"(?:累计停留|区域内活动总时长为)\s*({_NUM})\s*秒", clause):
                    shown = st.get("display_dwell_seconds", round(st["dwell_seconds"], 1))
                    checks.append(abs(float(m[1]) - shown) < 1e-6)
                elif re.fullmatch(r"(?:范围内|窗口内)?(?:未发生新的进入|没有从区外进入事件)", clause):
                    checks.append(not st["entry_times_utc"])
                elif re.fullmatch(r"(?:范围内|窗口内)?未发生离开事件", clause):
                    checks.append(not st["exit_times_utc"])
                elif re.fullmatch(
                    rf"(?:进入时刻为{clock_list}|(?:窗口内)?在{clock_list}(?:从区外)?进入|离开时刻为{clock_list})",
                    clause,
                ):
                    field = "exit_times_utc" if clause.startswith("离开") else "entry_times_utc"
                    clocks = [_clock_tuple(m[0]) for m in _CLOCK.finditer(clause)]
                    checks.append(clocks == [_clock_tuple(t) for t in st[field]])
                else:
                    covered = False
        if require_full_coverage and (not covered or not checks):
            return {}
        scores[key] = (sum(checks), len(checks) - sum(checks))
    return scores


def _sequence_substitution(expected: str, predicted: str | None, second: str | None, prob: float,
                           *, joint: bool = False) -> float:
    if expected == predicted:
        return 0.0
    if {expected, predicted} == {"巡航", "直线飞行"}:
        return 0.35
    if joint and _SEQ_COARSE.get(expected, expected) == _SEQ_COARSE.get(predicted, predicted):
        return 0.05
    second_matches = expected == second or (
        joint and _SEQ_COARSE.get(expected, expected) == _SEQ_COARSE.get(second, second)
    )
    return 1.0 - min(0.5, prob) if second_matches else 1.0


def _sequence_distance(expected: list[str | tuple], segments: list[dict]) -> float:
    """Compute duration-sensitive edit cost between a labeled option and one neural head."""
    row = list(range(len(expected) + 1))
    for seg in segments:
        dur = seg.get("duration_s", 0.)
        deletion = 0.25 + 0.75 * min(1., dur / 180.)
        new = [row[0] + deletion]
        for i, label in enumerate(expected, 1):
            if isinstance(label, tuple):
                choices = seg.get("second_choices", [(None, 0.0)] * len(_HEADS))
                compared = [_sequence_substitution(a, b, second, prob, joint=True)
                            for a, b, (second, prob) in zip(label, seg["label"], choices, strict=True) if a is not None]
                cost = sum(compared) / len(compared) if compared else 0.0
            else:
                cost = _sequence_substitution(label, seg["label"], seg.get("second_label"), seg.get("second_prob", 0.0))
            new.append(min(row[i] + deletion, new[i-1] + 1., row[i-1] + cost))
        row = new
    return row[-1] / max(1, len(expected))


def _parse_option_sequences(
    options: dict[str, str], *, head: str | None = None, distinguish_cruise: bool = False,
) -> dict[str, list[str | tuple]]:
    """Parse each MCQ option into an ordered single-layer or joint-state sequence."""
    vocab = {h: {**dict.fromkeys(neural_segmenter.HEADS[h]), **_SEQ_ALIASES[h]} for h in _HEADS}
    if distinguish_cruise:
        vocab["planar"] = {**vocab["planar"], "巡航": "巡航"}
    parsed: dict[str, list[str | tuple]] = {}
    for key, option in options.items():
        if head is not None:
            seq: list[str] = []
            for stage in _SEQ_BREAK.split(option):
                terms = _SEQ_WORDS.findall(stage)
                labels = [vocab[head][word] or word for word in terms if word in vocab[head]]
                seq.extend(labels)
            parsed[key] = seq
        else:
            joint: list[tuple] = []
            for stage in _SEQ_BREAK.split(option):
                terms = _SEQ_WORDS.findall(stage)
                state = []
                for h in _HEADS:
                    labels = [vocab[h][word] or word for word in terms if word in vocab[h]]
                    state.append(labels[0] if labels else None)
                if state[0] is None and state[1] in {"爬升", "下降"}:
                    state[0] = "直线飞行"
                if any(state):
                    joint.append(tuple(state))
            parsed[key] = joint
    return parsed


def _block_speed_changes(blocks):
    """Accumulate small changes only across consecutive blocks with the same trend."""
    changes = []
    for block in blocks:
        delta = block.get("delta_spd")
        if delta is None and block.get("spd_start") is not None and block.get("spd_end") is not None:
            delta = block["spd_end"] - block["spd_start"]
        slope = block.get("spd_slope_ms2")
        changes.append(delta if delta is not None and (slope is None or slope*delta > 0.) else 0.)
    start = 0
    while start < len(changes):
        end = start + 1
        while end < len(changes) and changes[start]*changes[end] > 0.:
            prev, cur = blocks[end-1], blocks[end]
            if prev.get("t1") is not None and cur.get("t0") is not None and cur["t0"] > prev["t1"] + 1.:
                break
            if prev.get("spd_end") is not None and cur.get("spd_start") is not None:
                if (cur["spd_start"] - prev["spd_end"]) * np.sign(changes[start]) < -1.:
                    break
            end += 1
        run_sum = sum(changes[start:end])
        s0, s1 = blocks[start].get("spd_start"), blocks[end - 1].get("spd_end")
        if s0 is not None and s1 is not None:
            net_delta = float(s1 - s0)
            run_delta = net_delta if net_delta * run_sum > 0. and abs(net_delta) < abs(run_sum) else (
                run_sum if net_delta * run_sum > 0. else 0.0
            )
        else:
            run_delta = run_sum
        changes[start:end] = [run_delta] * (end - start)
        start = end
    return changes


def _observed_joint_cost(sequence: list[tuple], blocks: list[dict], speed_deltas=None) -> float:
    """Align option stages to contiguous measured blocks using trends and turn geometry."""
    row = np.full(len(sequence) + 1, np.inf)
    row[0] = 0.0
    deltas = _block_speed_changes(blocks) if speed_deltas is None else speed_deltas
    for block, delta in zip(blocks, deltas, strict=True):
        abs_turn = block["abs_turn_deg"]
        turning = min(1.0, abs_turn / 180.0)
        bend = (1.0 - block["straightness"] + turning) / 2.0
        same_direction = abs(block["net_turn_deg"]) / max(1e-6, abs_turn)
        planar_costs = {
            "直线飞行": bend, "巡航": bend, "跑道巡逻": 1.0 - bend, "往返巡航": 1.0 - bend,
            "盘旋绕飞": 1.0 - bend + 0.25 * turning * (1.0 - same_direction),
            "八字绕飞": 1.0 - bend + 0.25 * turning * same_direction,
        }
        axis_costs = [planar_costs]
        for field, scale, level, increase, decrease in (
            ("alt_slope_ms", 1.0, "巡航保持", "爬升", "下降"),
            ("spd_slope_ms2", 0.1, "速度保持", "加速", "减速"),
        ):
            trend = block.get(field)
            costs = {}
            if field == "spd_slope_ms2" and abs(delta) >= 5.:
                trend = np.sign(delta) * scale
            if trend is not None:
                strength = float(np.clip(trend / scale, -1.0, 1.0))
                costs = {level: abs(strength), increase: (1.0 - strength) / 2.0, decrease: (1.0 + strength) / 2.0}
            axis_costs.append(costs)
        block_costs = []
        for state in sequence:
            costs = [observed[label] for term, observed in zip(state, axis_costs, strict=True)
                     if (label := _SEQ_COARSE.get(term, term)) in observed]
            block_costs.append(sum(costs) / len(costs) if costs else 0.5)
        # Each stage occupies one or more consecutive blocks in the same time order.
        row[1:] = np.minimum(row[1:], row[:-1]) + block_costs
        row[0] = np.inf
    return float(row[-1] / len(blocks))


def _span_motion(track, ix, spans, x, y, lengths, angles, fast):
    """Batch the smoothed motion calculation using prefix sums of the shared interior."""
    a, b = spans
    x0, x1 = track.x_m[ix[a]], track.x_m[ix[b]]
    y0, y1 = track.y_m[ix[a]], track.y_m[ix[b]]

    def chord(dx, dy, moving):
        length = np.hypot(dx, dy)
        angle = np.degrees(np.arctan2(dx, dy)) % 360.
        return length, np.where((length > 3.) | (moving & (length > 0.)), angle, np.nan)

    def turn(first, last):
        change = (last - first + 180.) % 360. - 180.
        return np.where(np.isfinite(change), change, 0.)

    def interior(values, stop):
        prefix = np.empty(len(values) + 1)
        prefix[0] = 0.
        np.cumsum(values, out=prefix[1:])
        return np.where(stop > a+1, prefix[stop] - prefix[np.minimum(a+1, len(values))], 0.)

    left, start = chord(x[a+1]-x0, y[a+1]-y0, fast[a+1])
    right, end = chord(x1-x[b-1], y1-y[b-1], fast[b])
    distance = np.hypot(x1-x0, y1-y0)
    path = np.where(b-a == 1, distance, left + interior(lengths, b-1) + right)
    changes = turn(angles[:-1], angles[1:])
    first = turn(start, np.where(b-a == 2, end, angles[np.minimum(a+1, len(angles)-1)]))
    first = np.where(b-a >= 2, first, 0.)
    last = np.where(b-a >= 3, turn(angles[b-2], end), 0.)
    net = first + interior(changes, np.maximum(b-2, 0)) + last
    total = abs(first) + interior(abs(changes), np.maximum(b-2, 0)) + abs(last)
    straight = distance / np.maximum(path, 1e-9)

    # Parallel legs retain their direction modulo 180 degrees. Weight by chord length.
    stride = max(1, len(ix)//64)
    i = np.arange(len(angles))
    bend = abs(turn(angles[np.maximum(i-stride, 0)], angles[np.minimum(i+stride, len(i)-1)]))
    legs = np.where((bend < 4.) & np.isfinite(angles), lengths, 0.)
    angle = np.radians(2*np.where(np.isfinite(angles), angles, 0.))
    parallel = np.hypot(interior(legs*np.cos(angle), b-1), interior(legs*np.sin(angle), b-1))
    return net, total, straight, parallel / np.maximum(path, 1e-9)


def _unit(x):
    return np.clip(x, 0., 1.)


def _dp_planar_costs(track, ix, a, b):
    net, total, straight, legs = _motion_metrics(track, ix, smooth_positions=True, spans=(a, b))
    coherence = abs(net) / np.maximum(total, 1e-9)
    opposing = (total - abs(net)) / 2

    def mean(z):
        sums = np.empty(len(z)+1)
        sums[0] = 0.
        np.cumsum(z, out=sums[1:])
        return (sums[b+1] - sums[a]) / (b-a+1)

    x, y = track.x_m[ix], track.y_m[ix]
    mx, my = mean(x), mean(y)
    xx, yy, xy = mean(x*x)-mx*mx, mean(y*y)-my*my, mean(x*y)-mx*my
    gap = np.hypot(xx-yy, 2*xy)
    aspect = np.sqrt(np.maximum(0., xx+yy-gap) / np.maximum(1., xx+yy+gap))

    def below(value, threshold):
        return _unit((threshold-value)/threshold)

    def above(value, threshold):
        return _unit((value-threshold)/(1.-threshold))

    open_path = above(straight, .75)
    costs = {
        "直线飞行": .5*_unit((.90-straight)/.35) + .5*_unit((total-70)/110),
        "盘旋绕飞": (above(straight, .70) + below(abs(net), 200) + below(coherence, .72)
                    + below(aspect, .35) + above(legs, .35))/5,
        "跑道巡逻": (open_path + below(abs(net), 180) + below(coherence, .55)
                    + below(legs, .25) + above(aspect, .65))/5,
        "八字绕飞": (open_path + below(total, 240) + above(coherence, .55) + below(opposing, 95))/4,
        "往返巡航": (open_path + above(coherence, .45) + above(aspect, .35) + below(legs, .45)
                    + below(opposing, 90))/5,
        "其他复杂机动": .15 + .4*above(straight, .80) + .45*below(total, 120),
    }
    return costs, (net, total, coherence, straight)


def _dp_scalar_costs(track, ix, cuts, u, v, duration, axis):
    """Use valid edge medians, range and total variation without filling sampling gaps."""
    z = getattr(track, axis)[ix]
    valid = getattr(track, axis + "_valid")[ix] & np.isfinite(z)
    values = z[valid]
    if len(values) < 2:
        return {}, np.full(len(u), np.nan)
    a, b = cuts[u], cuts[v]
    indices = np.flatnonzero(valid)
    lo, hi = indices.searchsorted(a), indices.searchsorted(b, side="right") - 1
    observed = hi > lo
    lo, hi = np.where(observed, lo, 0), np.where(observed, hi, 0)
    # Preserve genuine terminal track boundary (lo=0 retains interior median for uneven dense openings).
    lo_step = (hi - lo >= 6).astype(int)
    hi_step = ((hi - lo >= 6) & (hi < len(values) - 1)).astype(int)
    def edge(j, direction):
        p, q, r = values[j], values[j+direction], values[j+2*direction]
        return np.maximum(np.minimum(p, q), np.minimum(np.maximum(p, q), r))
    delta = edge(hi, -hi_step) - edge(lo, lo_step)
    variation = np.concatenate(([0.], np.cumsum(abs(np.diff(values)))))
    travel = variation[hi] - variation[lo]

    def maximum(data):
        blocks = np.maximum.reduceat(np.where(valid, data, -np.inf), cuts)
        blocks = np.maximum(blocks[:-1], np.where(valid[cuts[1:]], data[cuts[1:]], -np.inf))
        table = np.where(np.tri(len(blocks), k=-1, dtype=bool), -np.inf, blocks)
        return np.maximum.accumulate(table, axis=1)[u, v-1]

    span = np.where(observed, maximum(z) + maximum(-z), 0.)
    level, up, down, step_up, step_down, cycle = neural_segmenter.HEADS[axis]
    scale, rate_scale = (100., 1.) if axis == "alt" else (8., .1)
    rate = delta / np.maximum(duration, 1e-6)
    strength = _unit(abs(delta)/scale)
    monotone = _unit(abs(delta) / np.maximum(travel, 1e-6))
    trend = np.sign(delta) * (.5*strength + .25*_unit(abs(rate)/rate_scale) + .25*monotone*strength)
    reversal = _unit((span-abs(delta))/scale) * (1.-monotone)
    costs = {level: _unit(span/scale), up: (1.-trend)/2, down: (1.+trend)/2,
             cycle: 1.-_unit(span/scale)*reversal}
    for label, coarse in ((step_up, up), (step_down, down)):
        costs[label] = .8*costs[coarse] + .2*np.maximum(1.-_unit(span/scale), reversal)
    return {k: np.where(observed, cost, .5) for k, cost in costs.items()}, np.where(observed, delta, np.nan)


def _dp_stage_alignment(
    track: CleanTrack, parsed_sequences: dict[str, list], head: str | None,
) -> tuple[dict[str, float | None], dict[str, list[list]]]:
    """Fit exactly K nonempty consecutive stages on a shared equal-point grid."""
    ix = np.flatnonzero(~track.pos_outlier)
    scores = dict.fromkeys(parsed_sequences)
    profiles = {key: [] for key in parsed_sequences}
    if ix.size < 2:
        return scores, profiles
    m = min(16, max(8, ix.size // 4))
    cuts = np.unique(np.linspace(0, ix.size - 1, m + 1, dtype=int))
    m = len(cuts) - 1
    u, v = np.triu_indices(m+1, 1)
    times = track.rel_t[ix[cuts]]
    duration = times[v] - times[u]
    costs, motion = _dp_planar_costs(track, ix, cuts[u], cuts[v])
    alt, dh = _dp_scalar_costs(track, ix, cuts, u, v, duration, "alt")
    spd, ds = _dp_scalar_costs(track, ix, cuts, u, v, duration, "spd")
    costs.update(alt)
    costs.update(spd)
    drift = np.fmax(_unit((abs(dh)-100)/100), _unit((abs(ds)-8)/8))
    costs["巡航"] = np.maximum(costs["直线飞行"], np.where(np.isfinite(drift), drift, 0.))
    lookup = np.zeros((m+1, m+1), dtype=int)
    lookup[u, v] = np.arange(len(u))
    net, turn, coherence, straight = motion
    whole = lookup[0, m]
    # A separator must be a straight run between turns. Short straight chords
    # at the ends of a loop alone do not establish two independent maneuvers.
    cells = lookup[np.arange(m), np.arange(1, m+1)]
    straight_cells = (straight[cells] >= .98) & (turn[cells] < 30.)
    separator = np.r_[False, straight_cells] | np.r_[straight_cells, False]
    separator &= (turn[lookup[0, :]] >= 200.) & (turn[lookup[:, m]] >= 200.)
    separator[[0, m]] = False
    continuous = turn[whole] >= 240. and straight[whole] < .75
    racetrack = continuous and coherence[whole] >= .75 and abs(net[whole]) >= 360.
    weights = (v-u)/m
    matrices = {}
    for key, seq in parsed_sequences.items():
        if not 1 <= len(seq) <= m:
            continue
        dp = np.full(m+1, np.inf)
        dp[0] = 0.
        parents = []
        planar = [state if head is not None else state[0] for state in seq]
        for index, state in enumerate(seq):
            labels = (state,) if head is not None else tuple(state)
            if labels not in matrices:
                terms = [costs[label] for label in labels if label in costs]
                matrix = np.full((m+1, m+1), np.inf)
                matrix[u, v] = weights * (sum(terms)/len(terms) if terms else .5)
                matrices[labels] = matrix
            candidates = dp[:, None] + matrices[labels]
            if (continuous and index and planar[index] == planar[index-1]
                    and (head is not None or seq[index] == seq[index-1])
                    and planar[index] in ("跑道巡逻", "盘旋绕飞", "八字绕飞")):
                candidates += .12 * (~separator)[:, None]
            if (racetrack and index == 2 and set(planar[:2]) == _STRAIGHT
                    and planar[index] == "跑道巡逻"):
                # Charge only if the proposed straight prefix already turns with the loop.
                prefix = net[lookup[0, :]] * np.sign(net[whole])
                candidates += .10 * _unit((prefix[:, None] - 45.) / 90.)
            parents.append(candidates.argmin(axis=0))
            dp = candidates.min(axis=0)
        scores[key] = float(dp[m])
        end = m
        for stage in range(len(seq), 0, -1):
            start = parents[stage-1][end]
            j = lookup[start, end]
            row = [float(times[start]), float(times[end]), dh[j], ds[j], *(x[j] for x in motion)]
            profiles[key].append([stage, *(round(float(x), 2 if col >= 6 else 1) if np.isfinite(x) else None
                                           for col, x in enumerate(row))])
            end = start
        profiles[key].reverse()
    return scores, profiles


def _sequence_option_costs(
    options: dict[str, str], evidence: dict, *, head: str | None = None, distinguish_cruise: bool = False,
    track: CleanTrack | None = None,
) -> dict[str, float | None]:
    """Align joint states to a shared timeline and single-layer options strictly to their own head."""
    if head is None and "joint_timeline" not in evidence:
        inferred = _sequence_head("", options)
        if inferred is not None and (inferred + "_segments") in evidence:
            head = inferred
        else:
            present = [h for h in _HEADS if h + "_segments" in evidence]
            if len(present) == 1:
                head = present[0]
    parsed = evidence.get("parsed_option_sequences") or _parse_option_sequences(
        options, head=head, distinguish_cruise=distinguish_cruise)
    if track is not None:
        evidence["dp_alignment_cost"], evidence["stage_physical_profile"] = _dp_stage_alignment(track, parsed, head)
    if head is not None:
        segs = evidence.get(head + "_segments", [])
        neural = {key: _sequence_distance(seq, segs) if seq and segs else None for key, seq in parsed.items()}
        measured = evidence.get("physics_sequence")
        if measured:
            physical = {key: _sequence_distance(seq, measured) if seq else None for key, seq in parsed.items()}
            evidence["physics_alignment_cost"] = physical
        coverage = evidence.get("physics_coverage", 0.)
        use_physics = measured and (coverage >= .60 or (head == "planar" and distinguish_cruise))
        weight = .50 if head == "planar" else .72
        if head in ("alt", "spd") and segs and use_physics:
            valid_neural = [c for c in neural.values() if c is not None]
            if (len(measured) == 1 and measured[0]["label"].endswith("保持")
                    and not all(s["label"].endswith("保持") for s in segs)
                    and valid_neural and min(valid_neural) < 0.05
                    and all(float(s.get("confidence", 0.0)) >= 0.85 for s in segs)):
                weight = min(weight, 0.45)
            p_lo, p_hi = measured[0]["start_rel_t"], measured[-1]["end_rel_t"]
            for edge_seg in (segs[0], segs[-1]):
                dur = edge_seg["end_rel_t"] - edge_seg["start_rel_t"]
                if float(edge_seg.get("confidence", 0.0)) >= 0.70 and dur >= 8.0:
                    ov = max(0.0, min(edge_seg["end_rel_t"], p_hi) - max(edge_seg["start_rel_t"], p_lo))
                    if ov < 0.35 * dur:
                        weight = min(weight, 0.30)
                        break
        edit = neural
        if use_physics:
            edit = {key: physical[key] if cost is None else weight*physical[key] + (1.-weight)*cost
                    for key, cost in neural.items()}
        dp = evidence.get("dp_alignment_cost") or {}
        if len(edit) != 4 or any(dp.get(k) is None or not np.isfinite(dp[k]) for k in edit):
            return edit
        # A large physical margin can recover a short edge ramp missed by
        # both segmenters, even when a long hold dominates the edit alignment.
        first, second = sorted(dp[k] for k in edit)[:2]
        dp_weight = .65 if head == "spd" and second-first >= .15 else .35
        return {k: (1.-dp_weight)*cost + dp_weight*dp[k] if cost is not None else None
                for k, cost in edit.items()}
    joint_segments = [{**row, "label": tuple(row[h] for h in _HEADS),
                       "duration_s": row["end_rel_t"] - row["start_rel_t"]}
                      for row in evidence.get("joint_timeline", [])]
    scores = {}
    for key, seq in parsed.items():
        if not seq or not joint_segments:
            scores[key] = None
            continue
        timeline = _sequence_distance(seq, joint_segments)
        costs = [_observed_joint_cost(seq, evidence[name]) for name in ("time_blocks_12", "blocks_8")
                 if len(evidence.get(name, [])) >= len(seq)]
        dp = evidence.get("dp_alignment_cost", {}).get(key)
        if dp is not None:
            observed = sum(costs)/len(costs) if costs else timeline
            scores[key] = .45*timeline + .25*observed + .30*dp
        else:
            scores[key] = .55*timeline + .45*sum(costs)/len(costs) if costs else timeline
    return scores


def _single_contrast(track: CleanTrack, head: str, evidence: dict) -> dict:
    """Expose differing stages and measured trends for tied single-axis alternatives."""
    tied = evidence["min_cost_options"]
    if len(tied) < 2:
        return {}
    seq = {k: evidence["parsed_option_sequences"][k] for k in tied}
    n = max(map(len, seq.values()))
    if n < 2:
        return {}
    stages = {}
    for i in range(n):
        values = {k: row[i] if i < len(row) else None for k, row in seq.items()}
        if len(set(values.values())) > 1:
            stages[str(i+1)] = values
    if not stages:
        return {}
    blocks = _early_time_blocks(track, frac=1., n_blocks=min(10, 2*n))
    if not blocks:
        return {}
    if head == "planar":
        fields = ["straightness", "net_turn_deg", "abs_turn_deg"]
        if _distinguish_planar_cruise({k: " ".join(row) for k, row in seq.items()}):
            fields.extend(["alt_start", "alt_end"])
    else:
        fields = [head + "_start", head + "_end", "alt_slope_ms" if head == "alt" else "spd_slope_ms2"]
    columns = ["t0", "t1", "n_pts", *fields]
    return {"differing_stages": stages, "columns": columns,
            "observations": [[block[k] for k in columns] for block in blocks]}


def _joint_contrast(evidence: dict) -> dict:
    """Locate the blocks aligned to discriminating stages of close joint alternatives."""
    scores = sorted((v, k) for k, v in evidence["option_alignment_cost"].items() if v is not None)
    blocks = evidence["blocks_8"]
    if len(scores) < 2 or scores[1][0] - scores[0][0] > .05:
        return {}
    seqs = evidence["parsed_option_sequences"]
    keys = [k for v, k in scores if v - scores[0][0] <= .05]
    n = len(seqs[keys[0]])
    if not 2 <= n <= len(blocks) or any(len(seqs[k]) != n for k in keys):
        return {}
    changes = [i for i in range(n) if len({seqs[k][i] for k in keys}) > 1]
    deltas = _block_speed_changes(blocks)
    result = {}
    for key in keys:
        # With eight blocks there are at most 35 contiguous partitions.
        costs = [[_observed_joint_cost([state], [b], speed_deltas=[d]) for b, d in zip(blocks, deltas, strict=True)]
                 for state in seqs[key]]
        def align(cuts):
            """Cost a monotone segmentation with at least one observed block per state."""
            edges = (0, *cuts, len(blocks))
            return sum(sum(row[a:b]) for row, a, b in zip(costs, edges, edges[1:])) / len(blocks)
        cuts = min(combinations(range(1, len(blocks)), n - 1), key=align)
        edges = (0, *cuts, len(blocks))
        result[key] = {"physical_cost": align(cuts), "stage_blocks": [
            [i+1, edges[i]+1, edges[i+1], blocks[edges[i]]["t0"], blocks[edges[i+1]-1]["t1"]]
            for i in changes]}
    return result


def _fallback_choice(subtype: str, options: dict[str, str], evidence: dict) -> str:
    """Choose the closest regional or sequence option when the Hub answer is unavailable."""
    if subtype == "1D":
        scores = _region_option_scores(options, evidence)
        return max(scores, key=lambda key: (-scores[key][1], scores[key][0]))
    if subtype == "1B":
        scores = evidence.get("option_alignment_cost")
        if scores is None:
            scores = _sequence_option_costs(options, evidence)
        return min(scores, key=lambda key: scores[key] if scores[key] is not None else float("inf"))
    return next(iter(options))


def _unique_region_choice(options: dict[str, str], evidence: dict) -> str | None:
    """Choose a uniquely most complete option whose claims all agree with geometry."""
    scores = _region_option_scores(options, evidence, require_full_coverage=True)
    strongest = max((verified for verified, conflicts in scores.values() if not conflicts), default=0)
    exact = [key for key, score in scores.items() if score == (strongest, 0)]
    return exact[0] if strongest and len(exact) == 1 else None


def _needs_semantics(sample: dict) -> bool:
    """Select the Task 1 subtypes whose evidence uses neural segmentation."""
    return not sample.get("区域") or "[区域规则]" in get_query_text(sample)


def _needs_adsb_phase(sample: dict) -> bool:
    """Run the dedicated model for ADS-B narrative and region-rule questions."""
    text = get_query_text(sample)
    if sample.get("区域"):
        return "[区域规则]" in text
    _, options = _split_question(text)
    return any(_CLOCK.search(option) for option in options.values())


def build_task1_evidence(sample: dict, track: CleanTrack, sem: dict) -> tuple[str, dict, dict[str, str]]:
    """Build subtype tag, structured JSON evidence, and parsed options for one Task 1 sample."""
    text = get_query_text(sample)
    stem, options = _split_question(text)
    subtype = _detect_subtype(sample, stem, options)
    if subtype == "1A":
        evidence = _narrative(track, sem, options)
        evidence["option_claim_checks"] = _narrative_checks(track, options)
    elif subtype == "1B":
        head = _sequence_head(stem, options)
        distinguish_cruise = head == "planar" and _distinguish_planar_cruise(options)
        evidence = _sequence(track, sem, head, distinguish_cruise=distinguish_cruise)
        parsed = _parse_option_sequences(options, head=head, distinguish_cruise=distinguish_cruise)
        evidence["parsed_option_sequences"] = parsed
        costs = _sequence_option_costs(options, evidence, head=head, distinguish_cruise=distinguish_cruise, track=track)
        evidence.pop("time_blocks_12", None)  # Equal-time blocks are scoring inputs, not a second prompt table.
        evidence["option_alignment_cost"] = costs
        valid_costs = sorted((v, k) for k, v in costs.items() if v is not None)
        best_c = valid_costs[0][0] if valid_costs else float("inf")
        evidence["min_cost_options"] = [k for v, k in valid_costs if v - best_c < .01]
        margin = valid_costs[1][0] - best_c if len(valid_costs) >= 2 else 1.
        profiles = evidence.pop("stage_physical_profile", {})
        if len(evidence["min_cost_options"]) > 1 or best_c > .22 or margin < .12:
            if head in ("planar", "alt", "spd") and "dp_alignment_cost" not in evidence:
                evidence["dp_alignment_cost"], profiles = _dp_stage_alignment(track, parsed, head)
            ranked = valid_costs or sorted((v, k) for k, v in evidence["dp_alignment_cost"].items() if v is not None)
            evidence["stage_physical_profile"] = {k: profiles[k] for v, k in ranked[:4] if v <= best_c + .15}
        if head is None:
            if contrast := _joint_contrast(evidence):
                evidence["close_alignment"] = contrast
            evidence["joint_timeline"] = _compact_joint_timeline(evidence["joint_timeline"])
        elif contrast := _single_contrast(track, head, evidence):
            evidence["tied_axis"] = contrast
        if "tied_axis" in evidence or "close_alignment" in evidence:
            evidence["axis_alignment"] = _axis_alignment(track,evidence,head)
    elif subtype == "1C":
        evidence = _region_rules(track, sem, sample["区域"], stem)
        evidence["option_claim_checks"] = _region_checks(options, evidence, track)
        evidence["clause_matrix"] = _clause_matrix(options,evidence["option_claim_checks"])
        evidence["visit_checks"] = _phase_facts(evidence["regions"])
    else:
        evidence = _region_accounting(track, sample["区域"], stem)
    if subtype in ("1A","1C"):
        evidence["phase_contrasts"]=_phase_contrasts(track,sem)
    if subtype=="1B":
        layers=[head] if head else list(_HEADS)
        if "window_segments" in sem:
            evidence["local_windows"]={h:[[s["label"],round(s["start_rel_t"]),round(s["end_rel_t"]),
                                          s.get("observed_confidence")] for s in sem["window_segments"].get(h, [])[:20]] for h in layers}
        if "axis_alignment" in evidence:
            evidence["weak_windows"]={h:[[s["label"],round(s["start_rel_t"]),round(s["end_rel_t"]),
                                        s.get("observed_fraction"),s.get("weak_fraction")]
                                        for s in sem.get(h+"_segments",[]) if s.get("observed_fraction",1.)<.9
                                        or s.get("weak_fraction",0.)>.25][:6] for h in layers}
    return subtype, evidence, options


def solve_task1_sample(
    sample: dict,
    segmenter: TrajectorySegmenter,
    *,
    phase_segmenter: ADSBPhaseSegmenter | None = None,
    precomputed_track: CleanTrack | None = None,
    precomputed_sem: dict | None = None,
    simulate: bool | None = None,
) -> dict:
    """Solve one Task 1 question by combining neural/geometric evidence with Hub LLM reasoning."""
    sid = sample["样本编号"]
    track = precomputed_track if precomputed_track is not None else clean_track_from_json(sample["航迹数据"])
    sem = precomputed_sem
    if sem is None:
        sem = segmenter.segment_track(track) if _needs_semantics(sample) else {}
    if phase_segmenter is not None and _needs_adsb_phase(sample):
        sem = {**sem, "adsb_phase_segments": phase_segmenter.segment_track(track)}
    subtype, evidence, options = build_task1_evidence(sample, track, sem)
    if subtype == "1D" and (exact := _unique_region_choice(options, evidence)):
        return {"样本编号": sid, "结果": exact,
                "_meta": {"subtype": subtype, "used_fallback": False,
                          "reason": "unique geometric agreement", "prompt_chars": 0}}
    messages = _BUILDERS[subtype](get_query_text(sample), evidence)
    letter = None
    reason = ""
    simulated = simulate if simulate is not None else os.getenv("LLM_SIMULATE") == "1"
    # Always enable reasoning on 1A/1C and on any ambiguous or high-cost 1B alignment.
    enable_thinking = subtype in ("1A", "1C") or "tied_axis" in evidence
    if subtype == "1B":
        costs = evidence.get("option_alignment_cost") or {}
        vals = sorted(v for v in costs.values() if v is not None)
        min_opts = evidence.get("min_cost_options") or []
        margin = (vals[1] - vals[0]) if len(vals) >= 2 else 1.0
        physical = evidence.get("physics_alignment_cost", {})
        disagreement = any(physical.get(k) is not None and abs(physical[k]-costs[k]) > .20 for k in min_opts)
        if disagreement or len(min_opts) != 1 or (vals and vals[0] > 0.40) or margin < 0.12:
            enable_thinking = True
    run_rem = _run_deadline_remaining()
    if run_rem is not None:
        if run_rem < 600.0 or (subtype == "1B" and run_rem < 1500.0):
            enable_thinking = False
    max_tok = _THINKING_TOKENS if enable_thinking else 384
    req_timeout = 900 if enable_thinking else 480
    now = time.monotonic()
    deadline = now + req_timeout + 120.0
    if run_rem is not None:
        deadline = min(deadline, now + max(20.0, run_rem))
    try:
        vote_reserve = float(os.getenv("B01_TASK1_VOTE_RESERVE_S", "4500"))
    except ValueError:
        vote_reserve = 4500.0
    vote_deadline = deadline if run_rem is None else min(deadline, now + (run_rem - vote_reserve))
    resp = None
    error = None
    failures=[]
    vote_count, tiebreak = 0, "none"
    try:
        resp = call_llm_json(messages, sample_id=sid, max_tokens=max_tok,
                             timeout=req_timeout, simulate=simulate, enable_thinking=enable_thinking,
                             required_keys=("answer",), deadline=deadline,allow_repair=False,choice_mode="primary")
        simulated = simulated or resp.get("simulated") is True
        if not simulated:
            letter = _extract_answer_letter(resp)
            reason = str(resp.get("analysis") or resp.get("reason") or "")
    except Exception as exc:
        error = exc
    if letter and not simulated:
        reviewed, vote_count, tiebreak = _self_consistent_choice(
            sample, subtype, evidence, options, letter, vote_deadline)
        if reviewed != letter:
            reason = "中枢独立复核后调整"
            letter = reviewed
    if letter is None and not simulated:
        # Discard malformed content and ask for an independent, bounded response.
        for mode in ("json", "letter"):
            if time.monotonic() >= deadline:
                break
            instruction = (
                '只返回一个JSON对象，唯一字段为"answer"，值为A、B、C、D中的一个字母。'
                if mode == "json" else "只输出一个大写字母 A、B、C 或 D，不加标点。"
            )
            repair_msgs = [
                {"role": "system", "content": "根据题目和轨迹实测证据，核验各选项并选择最符合的一项。"
                 "缺测不能视为零。不要输出推理或解释。" + instruction},
                *[m for m in messages if m["role"] == "user"],
            ]
            failures.append(failure_kind(error) if error else "invalid_choice")
            _LOG.warning("[%s] %s 选项重试 mode=%s category=%s",sid,subtype,mode,failures[-1])
            try:
                repaired = call_llm_json(
                    repair_msgs, sample_id=f"{sid}:choice-{mode}", max_tokens=96 if mode == "json" else 32,
                    timeout=120, simulate=simulate, enable_thinking=False, required_keys=("answer",),
                    deadline=deadline, allow_repair=False, choice_mode=mode,
                    use_schema="unsupported" not in failures,
                )
                letter = _extract_answer_letter(repaired)
                if letter:
                    reason = "Hub choice retry: " + mode
                    vote_count, tiebreak = 1, "retry"
                    break
                error = ValueError("中枢未返回唯一有效选项")
            except Exception as exc:
                error = exc
    if letter and tiebreak == "retry" and subtype in ("1A", "1C"):
        conflicts = _hard_conflict_options(subtype, options, evidence)
        if unique := _unique_clean_option(options, evidence.get("option_claim_checks", {}), conflicts):
            letter, tiebreak = unique, "unique_guard"
    if tiebreak == "unique_guard":
        reason = f"unique conflict-free {subtype} guard"
    if not simulated:
        emit_line("[METRIC] "+json.dumps(dict(stage="choice", sample=sid, subtype=subtype, errors=failures,
                  valid=bool(letter), review=vote_count > 1, thinking=enable_thinking,
                  votes=vote_count, tiebreak=tiebreak), ensure_ascii=False))
    used_fallback = letter is None
    if used_fallback:
        if not simulated and os.getenv("B01_STRICT_NO_FALLBACK", "1") == "1":
            raise RuntimeError(f"[{sid}] Task 1 {subtype} 未能从 Hub 获取选项，快速重试已结束") from error
        letter = _fallback_choice(subtype, options, evidence)
        if not simulated:
            _LOG.warning("[%s] Task 1 %s 未获得 Hub 选项，回退=%s (%s)", sid, subtype, letter,
                         error if error else "无有效选项")
    return {
        "样本编号": sid,
        "结果": letter,
        "_meta": {
            "subtype": subtype,
            "used_fallback": used_fallback,
            "reason": reason,
            "prompt_chars": sum(len(m["content"]) for m in messages),
        },
    }


def solve_task1_dataset(
    segment_questions: list[dict],
    region_questions: list[dict],
    segmenter: TrajectorySegmenter,
    *,
    phase_segmenter: ADSBPhaseSegmenter | None = None,
    max_workers: int | None = None,
    simulate: bool | None = None,
    on_result=None,
) -> list[dict]:
    """Batch-segment all Task 1 tracks once and concurrently solve all segment & region MCQs."""
    all_questions = list(segment_questions) + list(region_questions)
    if not all_questions:
        print("[Task1] 完成 0 条，回退=0 (1A/1C=0)", flush=True)
        return []
    tracks = [clean_track_from_json(q["航迹数据"]) for q in all_questions]
    indices = [i for i, sample in enumerate(all_questions) if _needs_semantics(sample)]
    sems = [{} for _ in tracks]
    predictions = segmenter.segment_tracks_batch([tracks[i] for i in indices], batch_size=64, keep_frame_probs=False)
    for i, prediction in zip(indices, predictions, strict=True):
        sems[i] = prediction
    if phase_segmenter is not None:
        phase_indices = [i for i, sample in enumerate(all_questions) if _needs_adsb_phase(sample)]
        if phase_indices:
            phase_predictions = phase_segmenter.segment_tracks_batch([tracks[i] for i in phase_indices])
            for i, segments in zip(phase_indices, phase_predictions, strict=True):
                sems[i] = {**sems[i], "adsb_phase_segments": segments}
        if hasattr(phase_segmenter, "to_cpu"):
            phase_segmenter.to_cpu()

    def _worker(item: tuple[dict, CleanTrack, dict]) -> dict:
        """Solve one question using its precomputed track and neural semantics."""
        q, tr, sm = item
        result=solve_task1_sample(q, segmenter, precomputed_track=tr, precomputed_sem=sm, simulate=simulate)
        if on_result is not None:
            on_result(result)
        return result

    results = batch_execute(zip(all_questions, tracks, sems), _worker, max_workers=max_workers)
    fallbacks = [row["_meta"]["subtype"] for row in results if row["_meta"]["used_fallback"]]
    critical = sum(subtype in {"1A", "1C"} for subtype in fallbacks)
    print(f"[Task1] 完成 {len(results)} 条，回退={len(fallbacks)} (1A/1C={critical})", flush=True)
    return [{"样本编号": row["样本编号"], "结果": row["结果"]} for row in results]
