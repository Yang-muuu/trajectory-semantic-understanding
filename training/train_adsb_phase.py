"""Train Model #2: Dedicated High-Resolution Commercial ADS-B Flight Phase Network (adsb_phase_net.pt)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from adsb_phase_net import (
    ADSB_DECODE_CONFIG,
    ADSB_FEATURE_DIM,
    ADSB_MAX_FRAMES,
    DEFAULT_ADSB_WEIGHTS,
    _build_phase_net_class,
    _decode_phase_segments,
    extract_adsb_phase_features,
)
from neural_segmenter import PHASE_CLASSES, _viterbi_paths
from track_cleaner import clean_track_from_arrays

PARK, TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH, LAND = range(8)


def _simulate_one_adsb_flight(rng: np.random.Generator, idx: int, *, hard=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one realistic commercial jet or low-altitude GA ADS-B flight with exact phase labels."""
    is_ga = rng.random() < 0.35
    is_plateau = (not is_ga) and (rng.random() < (0.48 if hard else 0.25))
    h_field = float(rng.uniform(350.0, 2900. if hard else 2100.0)) if is_plateau else float(rng.uniform(0.0, 120.0))
    if is_ga:
        cruise_alt = float(rng.uniform(280.0, 2600.0))
        cruise_spd = float(rng.uniform(32.0, 78.0))
        approach_top = min(cruise_alt * 0.78, h_field + float(rng.uniform(180.0, 850.0)))
        takeoff_top = min(cruise_alt * 0.62, h_field + float(rng.uniform(120.0, 550.0)))
    else:
        cruise_alt = float(rng.uniform(7000.0, 13000.0))
        cruise_spd = float(rng.uniform(170.0, 275.0))
        approach_top = h_field + float(rng.uniform(1400.0, 2800.0))
        takeoff_top = h_field + float(rng.uniform(600.0, 2400.0))
    has_air_turns = rng.random() < 0.45

    # Build piecewise linear schedule of (phase, duration_s, alt_start, alt_end, spd_start, spd_end, turn_rate_dps)
    legs: list[tuple[int, float, float, float, float, float, float]] = []

    # 1. Departure ground (optional cycles of park/taxi)
    if rng.random() < 0.72:
        n_cycles = int(rng.integers(1, 3))
        for _ in range(n_cycles):
            if rng.random() < 0.65:
                legs.append((PARK, float(rng.uniform(60.0, 1200.0)), 0.0, 0.0, 0.0, float(rng.uniform(0.0, 0.8)), 0.0))
            legs.append((TAXI, float(rng.uniform(60.0, 550.0)), 0.0, 0.0, float(rng.uniform(3.0, 14.0)), float(rng.uniform(4.0, 18.0)), float(rng.uniform(-1.2, 1.2))))

    # 2. Takeoff (ground roll -> liftoff -> initial climb)
    to_spd_end = float(rng.uniform(42.0, 62.0)) if is_ga else float(rng.uniform(85.0, 135.0))
    to_dur = float(rng.uniform(55.0, 140.0)) if is_ga else float(rng.uniform(65.0, 230.0))
    legs.append((TAKEOFF, to_dur, h_field, takeoff_top, 18.0, to_spd_end, float(rng.uniform(-0.3, 0.3))))

    # 3. Enroute climb (with optional intermediate level-off)
    cur_alt, cur_spd = takeoff_top, to_spd_end
    if (not is_ga) and (cruise_alt - takeoff_top > 3000.0) and rng.random() < 0.25:
        mid_alt = float(rng.uniform(takeoff_top + 1200.0, cruise_alt - 1500.0))
        mid_spd = float(rng.uniform(to_spd_end + 10.0, max(to_spd_end + 15.0, cruise_spd - 10.0)))
        d1 = max(120.0, (mid_alt - cur_alt) / float(rng.uniform(5.0, 11.0)))
        legs.append((CLIMB, d1, cur_alt, mid_alt, cur_spd, mid_spd, float(rng.uniform(-0.2, 0.2))))
        legs.append((CRUISE, float(rng.uniform(130.0, 420.0)), mid_alt, mid_alt, mid_spd, mid_spd + 5.0, 0.0))
        cur_alt, cur_spd = mid_alt, mid_spd + 5.0
    d_climb = max(90.0, (cruise_alt - cur_alt) / float(rng.uniform(2.0, 5.0) if is_ga else rng.uniform(4.5, 11.5)))
    legs.append((CLIMB, d_climb, cur_alt, cruise_alt, cur_spd, cruise_spd, float(rng.uniform(-0.25, 0.25))))
    cur_alt, cur_spd = cruise_alt, cruise_spd

    # 4. Cruise with 0-3 step-climbs / step-descents + optional airborne holding/patrol turns!
    n_steps = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.35, 0.25, 0.15]))
    for _ in range(n_steps):
        c_turn = float(rng.uniform(-3.0, 3.0)) if (has_air_turns and rng.random() < 0.65) else float(rng.uniform(-0.12, 0.12))
        legs.append((CRUISE, float(rng.uniform(400.0, 3200.0)), cur_alt, cur_alt, cur_spd, cur_spd * float(rng.uniform(0.95, 1.05)), c_turn))
        if is_ga:
            step_da = float(rng.choice([-1.0, 1.0]) * rng.uniform(180.0, 900.0))
            next_alt = float(np.clip(cur_alt + step_da, max(220.0, h_field + 180.0), 3000.0))
        else:
            step_da = float(rng.choice([-1.0, 1.0]) * rng.uniform(350.0, 2400.0))
            next_alt = float(np.clip(cur_alt + step_da, 5000.0, 13200.0))
        if abs(next_alt - cur_alt) >= 180.0:
            step_phase = CLIMB if next_alt > cur_alt else DESCENT
            rate = float(rng.uniform(1.8, 5.5) if is_ga else rng.uniform(2.5, 8.5))
            sdur = max(75.0, abs(next_alt - cur_alt) / rate)
            next_spd = float(np.clip(cur_spd + rng.uniform(-18.0, 18.0), 30.0 if is_ga else 155.0, 95.0 if is_ga else 275.0))
            s_turn = float(rng.uniform(-2.2, 2.2)) if has_air_turns else float(rng.uniform(-0.25, 0.25))
            legs.append((step_phase, sdur, cur_alt, next_alt, cur_spd, next_spd, s_turn))
            cur_alt, cur_spd = next_alt, next_spd
    end_c_turn = float(rng.uniform(-2.8, 2.8)) if (has_air_turns and rng.random() < 0.5) else float(rng.uniform(-0.08, 0.08))
    legs.append((CRUISE, float(rng.uniform(450.0, 8000. if hard else 3800.0)), cur_alt, cur_alt, cur_spd, cur_spd, end_c_turn))

    # 5. Enroute descent with 0-2 intermediate level-offs (crucial for multi-step enroute descent tracks)
    app_spd_start = float(rng.uniform(45.0, 72.0)) if is_ga else float(rng.uniform(95.0, 135.0))
    n_holds = int(rng.choice([0, 1, 2], p=[0.40, 0.42, 0.18]))
    if cur_alt > approach_top + 700.0:
        targets = sorted(
            [float(rng.uniform(approach_top + 250.0, cur_alt - 350.0)) for _ in range(n_holds)],
            reverse=True,
        )
    else:
        targets = []
    if cur_alt > approach_top + 200.0:
        for hold_alt in targets:
            if cur_alt - hold_alt < 250.0:
                continue
            rate = float(rng.uniform(2.0, 5.0) if is_ga else rng.uniform(3.5, 9.5))
            dd = max(75.0, (cur_alt - hold_alt) / rate)
            frac = (cur_alt - hold_alt) / max(cur_alt - approach_top, 1.0)
            nxt_spd = cur_spd + (app_spd_start - cur_spd) * min(0.85, frac)
            legs.append((DESCENT, dd, cur_alt, hold_alt, cur_spd, nxt_spd, float(rng.uniform(-0.25, 0.25))))
            hold_spd_end = max(app_spd_start * 0.9, nxt_spd - float(rng.uniform(0.0, 28.0)))
            legs.append((CRUISE, float(rng.uniform(135.0, 680.0)), hold_alt, hold_alt, nxt_spd, hold_spd_end, float(rng.uniform(-0.3, 0.3))))
            cur_alt, cur_spd = hold_alt, hold_spd_end
        if cur_alt > approach_top + 150.0:
            rate = float(rng.uniform(2.0, 5.0) if is_ga else rng.uniform(3.0, 8.5))
            dd = max(80.0, (cur_alt - approach_top) / rate)
            legs.append((DESCENT, dd, cur_alt, approach_top, cur_spd, app_spd_start, float(rng.uniform(-0.35, 0.35))))
            cur_alt, cur_spd = approach_top, app_spd_start

    # 6. Terminal approach (+ 18% go-around!)
    land_spd_start = float(rng.uniform(30.0, 52.0)) if is_ga else float(rng.uniform(52.0, 82.0))
    app_dur = max(120.0, (cur_alt - h_field) / float(rng.uniform(2.0, 5.5)))
    if rng.random() < (0.42 if hard else 0.18):
        ga_low = h_field + float(rng.uniform(60.0, 280.0))
        ga_top = h_field + float(rng.uniform(900.0, 2000.0))
        legs.append((APPROACH, max(110.0, (cur_alt - ga_low) / 3.8), cur_alt, ga_low, cur_spd, land_spd_start + 8.0, float(rng.uniform(-0.4, 0.4))))
        legs.append((CLIMB, max(90.0, (ga_top - ga_low) / 5.5), ga_low, ga_top, land_spd_start + 8.0, app_spd_start, float(rng.uniform(-0.8, 0.8))))
        if rng.random() < 0.5:
            legs.append((CRUISE, float(rng.uniform(120.0, 320.0)), ga_top, ga_top, app_spd_start, app_spd_start, float(rng.uniform(-0.6, 0.6))))
        legs.append((APPROACH, max(120.0, (ga_top - h_field) / 3.6), ga_top, h_field, app_spd_start, land_spd_start, float(rng.uniform(-0.4, 0.4))))
    else:
        legs.append((APPROACH, app_dur, cur_alt, h_field, cur_spd, land_spd_start, float(rng.uniform(-0.35, 0.35))))

    # 7. Landing rollout (on ground = 0m ADS-B flag, fast deceleration on runway heading)
    land_dur = float(rng.uniform(22.0, 68.0))
    legs.append((LAND, land_dur, 0.0, 0.0, land_spd_start, float(rng.uniform(9.0, 16.0)), 0.0))

    # 8. Post-landing taxi & park
    if rng.random() < 0.85:
        legs.append((TAXI, float(rng.uniform(70.0, 520.0)), 0.0, 0.0, float(rng.uniform(8.0, 16.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(-1.5, 1.5))))
        if rng.random() < 0.65:
            legs.append((PARK, float(rng.uniform(60.0, 750.0)), 0.0, 0.0, 0.0, float(rng.uniform(0.0, 0.8)), 0.0))

    # Build cumulative edges & sample timestamps with realistic irregular ADS-B cadence
    edges = np.zeros(len(legs) + 1, dtype=np.float64)
    for i, leg in enumerate(legs):
        edges[i + 1] = edges[i] + leg[1]
    total_dur = float(edges[-1])

    # Optional random window cropping (58% of tracks, including pure-airborne & mid-climb starts!)
    if rng.random() < (0.73 if hard else 0.58) and total_dur > 2000.0:
        win_dur = float(rng.uniform(1000.0, min(total_dur, 16000.0)))
        w_start = float(rng.choice([0.0, total_dur - win_dur, rng.uniform(0.0, total_dur - win_dur)]))
        w_end = w_start + win_dur
    else:
        w_start, w_end = 0.0, total_dur

    dt_base = float(rng.choice([2.5, 4.0, 6.0, 10.0, 15.0, 22.0]))
    t_list = [w_start]
    cur_t = w_start
    has_big_gap = rng.random() < (0.70 if hard else 0.35)
    while cur_t < w_end:
        step = dt_base * float(rng.uniform(0.55, 1.65))
        if rng.random() < 0.015:
            step += float(rng.uniform(25.0, 120.0))  # occasional ADS-B gap
        elif has_big_gap and rng.random() < (.007 if hard else .004):
            step += float(rng.uniform(200.0, 1350. if hard else 950.0))  # real Stage 2 3-15 min telemetry dropout
        cur_t = min(w_end, cur_t + max(1.0, step))
        t_list.append(cur_t)
        if cur_t >= w_end - 1e-6:
            break
    t_raw = np.array(t_list, dtype=np.float64)
    if t_raw.size < 25:
        t_raw = np.linspace(w_start, w_end, 40)

    n = t_raw.size
    alt = np.zeros(n, dtype=np.float64)
    spd = np.zeros(n, dtype=np.float64)
    hdg = np.zeros(n, dtype=np.float64)
    phase_at_raw = np.zeros(n, dtype=np.int64)
    cur_hdg = float(rng.uniform(0.0, 360.0))

    leg_idx = np.clip(np.searchsorted(edges[1:], t_raw, side="right"), 0, len(legs) - 1)
    for k in range(n):
        li = int(leg_idx[k])
        ph, dur_l, a0, a1, s0, s1, tr_dps = legs[li]
        u = float(np.clip((t_raw[k] - edges[li]) / max(dur_l, 1e-6), 0.0, 1.0))
        phase_at_raw[k] = ph
        if ph == TAKEOFF and u < 0.22:
            # Ground roll before liftoff
            alt[k] = 0.0
            spd[k] = s0 + (s1 * 0.6 - s0) * (u / 0.22)
        else:
            u_air = (u - 0.22) / 0.78 if ph == TAKEOFF else u
            alt[k] = a0 + (a1 - a0) * u_air
            spd[k] = s0 + (s1 - s0) * u
        if k > 0:
            cur_hdg = (cur_hdg + tr_dps * (t_raw[k] - t_raw[k - 1]) + float(rng.normal(0.0, 0.8))) % 360.0
        hdg[k] = cur_hdg

    # Integrate ENU -> lon/lat with realistic ADS-B position jitter & quantization
    dt_arr = np.diff(t_raw, prepend=t_raw[0])
    rad = np.deg2rad(hdg)
    pos_sigma = float(rng.uniform(10.0, 85.0))
    x = np.cumsum(spd * np.sin(rad) * dt_arr) + rng.normal(0.0, pos_sigma, size=n)
    y = np.cumsum(spd * np.cos(rad) * dt_arr) + rng.normal(0.0, pos_sigma, size=n)
    lat0 = float(rng.uniform(20.0, 48.0))
    lon0 = float(rng.uniform(80.0, 130.0))
    lat = lat0 + y / 111_320.0
    lon = lon0 + x / (111_320.0 * max(math.cos(math.radians(lat0)), 0.2))

    # Realistic ADS-B sensor noise, negative barometric ground alt (-15m to -150m), and missing spans
    air_mask = np.isin(phase_at_raw, [TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH])
    alt = alt + np.where(air_mask, rng.normal(0.0, 15.0, size=n), 0.0)
    if rng.random() < 0.32:
        baro_bias = float(rng.uniform(-120.0, -10.0))
        alt = np.where(~air_mask, rng.normal(baro_bias, 12.0, size=n), alt)
    spd = np.clip(spd + np.where(phase_at_raw == PARK, rng.uniform(0.0, 0.5, size=n), rng.normal(0.0, 1.5, size=n)), 0.0, 320.0)

    if rng.random() < (.4 if hard else 0.14):
        m0 = int(rng.integers(0, max(1, n - 10)))
        m1 = min(n, m0 + int(rng.integers(3, max(4, n // 10))))
        alt[m0:m1] = np.nan
    if rng.random() < (.4 if hard else 0.14):
        m0 = int(rng.integers(0, max(1, n - 10)))
        m1 = min(n, m0 + int(rng.integers(3, max(4, n // 10))))
        spd[m0:m1] = np.nan

    if hard and rng.random()<.55:
        lo=float(rng.uniform(.12,.7))
        mask=(t_raw>w_start+lo*(w_end-w_start)) & (t_raw<w_start+(lo+rng.uniform(.04,.18))*(w_end-w_start))
        if (~mask).sum()>=20:
            t_raw,lon,lat,alt,spd=(x[~mask] for x in (t_raw,lon,lat,alt,spd))
    t_rel_shifted = t_raw - w_start
    epoch0 = 1735689600.0 + float(idx * 60)
    tr = clean_track_from_arrays(f"adsb_{idx:05d}", epoch0 + t_rel_shifted, lon, lat, alt, spd)
    grid, feats = extract_adsb_phase_features(tr, max_frames=ADSB_MAX_FRAMES)
    # Exact ground-truth label on uniform grid (compensate cleaning start_epoch shift)
    clock_offset = float(tr.start_epoch) - epoch0
    grid_abs = grid + w_start + clock_offset
    leg_g = np.clip(np.searchsorted(edges[1:], grid_abs, side="right"), 0, len(legs) - 1)
    y_grid = np.array([legs[int(i)][0] for i in leg_g], dtype=np.uint8)
    return grid, feats, y_grid


def build_split(n_tracks: int, seed: int, *, hard=False) -> dict:
    rng = np.random.default_rng(seed)
    feats_list, y_list, spans = [], [], []
    offsets = [0]
    t0 = time.time()
    for i in range(n_tracks):
        grid, feats, y = _simulate_one_adsb_flight(rng, i, hard=hard)
        if len(grid) < 16:
            continue
        feats_list.append(feats.astype(np.float16))
        y_list.append(y)
        spans.append((float(grid[0]), float(grid[-1])))
        offsets.append(offsets[-1] + len(grid))
        if (i + 1) % 2000 == 0:
            print(f"  Generated {i + 1}/{n_tracks} ADS-B tracks in {time.time() - t0:.1f}s", flush=True)
    return {
        "features": torch.from_numpy(np.concatenate(feats_list, axis=0)),
        "labels": torch.from_numpy(np.concatenate(y_list, axis=0)),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "spans": torch.tensor(spans, dtype=torch.float64),
    }


def make_batches(split: dict, batch_size: int, rng: np.random.Generator | None = None):
    offsets = split["offsets"].numpy()
    lengths = np.diff(offsets)
    indices = np.arange(len(lengths)) if rng is None else rng.permutation(len(lengths))
    pool = len(indices) if rng is None else batch_size * 10
    groups = []
    for s in range(0, len(indices), pool):
        loc = indices[s:s + pool]
        loc = loc[np.argsort(lengths[loc], kind="stable")]
        groups.extend(loc[j:j + batch_size] for j in range(0, len(loc), batch_size))
    if rng is not None:
        rng.shuffle(groups)
    for rows in groups:
        cuts = [slice(offsets[i], offsets[i + 1]) for i in rows]
        x = pad_sequence([split["features"][c] for c in cuts], batch_first=True)
        y = pad_sequence([split["labels"][c] for c in cuts], batch_first=True, padding_value=255)
        yield x, y, torch.from_numpy(lengths[rows]), split["spans"].numpy()[rows]


def _seg_f1_one(segs: list[dict], grid: np.ndarray, truth: np.ndarray) -> tuple[int, int]:
    breaks = np.r_[0, np.flatnonzero(np.diff(truth)) + 1, len(truth)]
    edges = np.r_[grid[0], 0.5 * (grid[:-1] + grid[1:]), grid[-1]]
    t_names = [PHASE_CLASSES[int(c)] for c in truth[breaks[:-1]]]
    matched = set()
    for seg in segs:
        a, b = seg["start_rel_t"], seg["end_rel_t"]
        for j, (lbl, ta, tb) in enumerate(zip(t_names, edges[breaks[:-1]], edges[breaks[1:]])):
            if lbl != seg["label"] or j in matched:
                continue
            inter = min(tb, b) - max(ta, a)
            union = max(tb, b) - min(ta, a)
            if inter >= 0.5 * union:
                matched.add(j)
                break
    return len(matched), len(segs) + len(t_names)


@torch.inference_mode()
def evaluate(model, split: dict, batch_size: int, mean: torch.Tensor, std: torch.Tensor) -> dict:
    model.eval()
    k = len(PHASE_CLASSES)
    cm = np.zeros((k, k), dtype=np.int64)
    hits = total = 0
    for x, y, lengths, spans in make_batches(split, batch_size):
        feats = (x.to(mean.device, dtype=torch.float32) - mean) / std
        with torch.autocast(mean.device.type, enabled=mean.is_cuda, dtype=torch.float16):
            logits = model(feats, lengths)
        probs = logits.float().softmax(dim=-1).cpu().numpy()
        y_np = y.numpy()
        ok = y_np != 255
        pairs = y_np[ok].astype(np.int64) * k + probs.argmax(-1)[ok]
        cm += np.bincount(pairs, minlength=k * k).reshape(k, k)
        paths = _viterbi_paths(probs, lengths.numpy(), ADSB_DECODE_CONFIG["stay_bonus"])
        for i, n in enumerate(lengths.numpy()):
            grid = np.linspace(spans[i][0], spans[i][1], int(n))
            segs = _decode_phase_segments(paths[i, :n], probs[i, :n], grid, ADSB_DECODE_CONFIG)
            h, t_cnt = _seg_f1_one(segs, grid, y_np[i, :n])
            hits += h
            total += t_cnt
    tp = cm.diagonal()
    denom = cm.sum(0) + cm.sum(1)
    per_cls = {PHASE_CLASSES[i]: round(float(2 * tp[i] / max(1, denom[i])), 4) for i in range(k)}
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(np.mean(2 * tp / np.maximum(1, denom))),
        "segment_f1": float(2 * hits / max(1, total)),
        "per_class_f1": per_cls,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_ADSB_WEIGHTS)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Building commercial ADS-B phase dataset (train={args.n_train}, val={args.n_val})...", flush=True)
    train_split = build_split(args.n_train, args.seed)
    val_split = build_split(args.n_val, args.seed + 1000)

    # Compute train-only moments and gentle class weights
    total = torch.zeros(ADSB_FEATURE_DIM, dtype=torch.float64)
    sq = torch.zeros_like(total)
    for chunk in train_split["features"].split(16384):
        xf = chunk.double()
        total += xf.sum(0)
        sq += xf.square().sum(0)
    n_tot = len(train_split["features"])
    mean = (total / n_tot).float().to(device)
    std = (sq / n_tot - (total / n_tot).square()).clamp_min(0.0).sqrt().float().to(device)
    std = torch.where(std > 1e-4, std, torch.ones_like(std))

    counts = torch.bincount(train_split["labels"].long(), minlength=len(PHASE_CLASSES)).float()
    cls_w = (counts.mean() / counts.clamp_min(1.0)).sqrt().clamp(0.65, 2.2).to(device)
    print("Class frame counts:", {PHASE_CLASSES[i]: int(counts[i]) for i in range(len(PHASE_CLASSES))}, flush=True)

    ADSBPhaseNet = _build_phase_net_class()
    model = ADSBPhaseNet(in_dim=ADSB_FEATURE_DIM, hidden=192, dropout=0.1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model #2 ADSBPhaseNet params = {n_params:,} ({n_params/1e6:.2f}M) on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    rng = np.random.default_rng(args.seed + 7)
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_batches = 0
        for x, y, lengths, _ in make_batches(train_split, args.batch_size, rng=rng):
            feats = (x.to(device, dtype=torch.float32) - mean) / std
            target = y.to(device, dtype=torch.long)
            mask = target != 255
            edges = mask[:, 1:] & mask[:, :-1]
            # Emphasize frames adjacent to phase transitions for crisp boundaries
            trans = torch.zeros_like(mask, dtype=torch.float32)
            diff_lbl = edges & (target[:, 1:] != target[:, :-1])
            trans[:, 1:] = torch.maximum(trans[:, 1:], diff_lbl.float())
            trans[:, :-1] = torch.maximum(trans[:, :-1], diff_lbl.float())
            frame_w = 1.0 + 1.5 * trans

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                logits = model(feats, lengths)
                ce = F.cross_entropy(logits.float().transpose(1, 2), target, weight=cls_w, label_smoothing=0.02, ignore_index=255, reduction="none")
                ce_loss = (ce * frame_w * mask.float()).sum() / (frame_w * mask.float()).sum().clamp_min(1.0)
                smooth_same = edges & (target[:, 1:] == target[:, :-1])
                tv = torch.diff(logits.float(), dim=1).abs().mean(-1)
                tv_loss = 0.015 * (tv * smooth_same.float()).sum() / smooth_same.float().sum().clamp_min(1.0)
                loss = ce_loss + tv_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()

        metrics = evaluate(model, val_split, args.batch_size, mean, std)
        comp = 0.45 * metrics["segment_f1"] + 0.35 * metrics["macro_f1"] + 0.20 * metrics["accuracy"]
        print(
            f"Epoch {ep:02d}/{args.epochs} ({time.time()-t_train:.0f}s) | loss={tot_loss/max(1,n_batches):.4f} "
            f"| acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} seg_f1={metrics['segment_f1']:.4f} comp={comp:.4f}",
            flush=True,
        )
        if comp > best_score:
            best_score = comp
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "feature_mean": mean.detach().cpu(),
                "feature_std": std.detach().cpu(),
                "feature_dim": ADSB_FEATURE_DIM,
                "hidden_dim": 192,
                "max_frames": ADSB_MAX_FRAMES,
                "decode_config": ADSB_DECODE_CONFIG,
                "val_metrics": metrics,
            }, args.out)
            print(f"  -> Saved best Model #2 checkpoint to {args.out} (comp={comp:.4f}, per_class={metrics['per_class_f1']})", flush=True)


if __name__ == "__main__":
    main()
