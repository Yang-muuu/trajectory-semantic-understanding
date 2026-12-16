"""Dedicated high-resolution commercial ADS-B flight phase segmenter (Model #2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

if __package__:
    from .neural_segmenter import PHASE_CLASSES, _prefix, _viterbi_paths
    from .track_cleaner import CleanTrack
else:
    from neural_segmenter import PHASE_CLASSES, _prefix, _viterbi_paths
    from track_cleaner import CleanTrack


ADSB_FEATURE_DIM = 44
ADSB_MAX_FRAMES = 768
ADSB_VERT_WINDOWS = (30.0, 90.0, 240.0, 600.0)
ADSB_HORIZ_WINDOWS = (60.0, 240.0)
DEFAULT_ADSB_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "adsb_phase_net.pt"
ADSB_DECODE_CONFIG = {"stay_bonus": 4.8, "min_duration_s": 40.0}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _safe_interp_mask(t_obs: np.ndarray, v_obs: np.ndarray, grid: np.ndarray, max_gap_s: float = 240.0) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate model features on valid fixes with smooth freshness decay (never zeroing out cruise gaps)."""
    if t_obs.size == 0:
        return np.zeros(grid.size, dtype=np.float64), np.zeros(grid.size, dtype=np.float64)
    vals = np.interp(grid, t_obs, v_obs)
    pos = np.searchsorted(t_obs, grid)
    d_left = np.where(pos > 0, grid - t_obs[np.clip(pos - 1, 0, t_obs.size - 1)], np.inf)
    d_right = np.where(pos < t_obs.size, t_obs[np.clip(pos, 0, t_obs.size - 1)] - grid, np.inf)
    nearest = np.minimum(d_left, d_right)
    fresh = np.exp(-np.clip(nearest, 0.0, 3600.0) / max(max_gap_s, 1.0))
    return vals, fresh


def _vertical_window_features(t: np.ndarray, alt: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Compute multi-scale vertical rate, delta, range, level fraction, and trend R^2 without bridging jumps."""
    n_win = len(ADSB_VERT_WINDOWS)
    if t.size < 2:
        return np.zeros((grid.size, n_win * 5), dtype=np.float64)
    dt = np.diff(t)
    da = np.diff(alt)
    # Exclude time gaps > 120s and abrupt ADS-B ground-flag elevation jumps (>400m in <=30s).
    good_step = (dt > 0.0) & (dt <= 120.0) & ~((dt <= 30.0) & (np.abs(da) > 400.0))
    step_dt = np.where(good_step, dt, 0.0)
    step_da = np.where(good_step, da, 0.0)
    step_rate = np.divide(step_da, np.maximum(step_dt, 1e-6), out=np.zeros_like(step_da), where=good_step)
    level_dt = np.where(good_step & (np.abs(step_rate) <= 0.65), step_dt, 0.0)

    # Prefix sums over valid steps & point moments
    p_step = _prefix(np.column_stack((step_dt, step_da, level_dt, np.abs(step_da))))
    p_mom = _prefix(np.column_stack((t, alt, t * t, alt * alt, t * alt)))

    # Break IDs so we don't compute cross-jump endpoint deltas
    break_id = np.r_[0, np.cumsum(~good_step)]

    out = np.zeros((grid.size, n_win, 5), dtype=np.float64)
    for w_idx, win in enumerate(ADSB_VERT_WINDOWS):
        half = 0.5 * win
        a = np.searchsorted(t, grid - half, side="left").clip(max=t.size - 1)
        b = np.searchsorted(t, grid + half, side="right").clip(min=1)
        b = np.maximum(b, a + 1)

        s_dt, s_da, s_lvl, _ = (p_step[b - 1] - p_step[a]).T
        vr_mean = np.divide(s_da, s_dt, out=np.zeros_like(s_da), where=s_dt > 5.0)
        lvl_frac = np.divide(s_lvl, s_dt, out=np.zeros_like(s_lvl), where=s_dt > 5.0)

        # Same-block check for trend R^2 and range; fallback cleanly to summed step delta across jumps
        same_blk = break_id[a] == break_id[b - 1]
        cnt = np.maximum(b - a, 1)
        mt, ma, t2, a2, ta = ((p_mom[b] - p_mom[a]) / cnt[:, None]).T
        cov = ta - mt * ma
        vt = np.maximum(t2 - mt * mt, 0.0)
        va = np.maximum(a2 - ma * ma, 0.0)
        slope = np.divide(cov, vt, out=np.zeros_like(cov), where=vt > 1.0)
        r2 = np.where(same_blk, np.clip(slope * cov / np.maximum(va, 1e-6), 0.0, 1.0), 0.0)
        alt_std_rng = np.where(same_blk, np.sqrt(va) * 3.46, np.abs(s_da))

        out[:, w_idx, 0] = np.clip(vr_mean / 12.0, -2.5, 2.5)
        out[:, w_idx, 1] = np.clip(s_da / 2000.0, -3.0, 3.0)
        out[:, w_idx, 2] = np.clip(alt_std_rng / 2000.0, 0.0, 3.0)
        out[:, w_idx, 3] = np.clip(lvl_frac, 0.0, 1.0)
        out[:, w_idx, 4] = r2
    return out.reshape(grid.size, n_win * 5)


def _horiz_speed_window_features(
    t_pos: np.ndarray, x: np.ndarray, y: np.ndarray,
    t_spd: np.ndarray, spd: np.ndarray, grid: np.ndarray,
) -> np.ndarray:
    """Compute multi-scale speed acceleration, delta, straightness, abs turn, and net turn."""
    n_win = len(ADSB_HORIZ_WINDOWS)
    out = np.zeros((grid.size, n_win, 5), dtype=np.float64)

    # Speed acceleration & delta
    if t_spd.size >= 2:
        dt_s = np.diff(t_spd)
        ds = np.diff(spd)
        good_s = (dt_s > 0.0) & (dt_s <= 120.0)
        p_s = _prefix(np.column_stack((np.where(good_s, dt_s, 0.0), np.where(good_s, ds, 0.0))))
        for w_idx, win in enumerate(ADSB_HORIZ_WINDOWS):
            half = 0.5 * win
            a = np.searchsorted(t_spd, grid - half, side="left").clip(max=t_spd.size - 1)
            b = np.searchsorted(t_spd, grid + half, side="right").clip(min=1)
            b = np.maximum(b, a + 1)
            sdt, sds = (p_s[b - 1] - p_s[a]).T
            acc = np.divide(sds, sdt, out=np.zeros_like(sds), where=sdt > 5.0)
            out[:, w_idx, 0] = np.clip(acc / 2.5, -3.0, 3.0)
            out[:, w_idx, 1] = np.clip(sds / 80.0, -3.0, 3.0)

    # Planar straightness and turn angles on smoothed uniform grid (immune to raw ADS-B GPS quantization jitter)
    if t_pos.size >= 3 and grid.size >= 3:
        xg = np.interp(grid, t_pos, x)
        yg = np.interp(grid, t_pos, y)
        if grid.size >= 5:
            xs = xg.copy()
            ys = yg.copy()
            xs[1:-1] = 0.25 * xg[:-2] + 0.5 * xg[1:-1] + 0.25 * xg[2:]
            ys[1:-1] = 0.25 * yg[:-2] + 0.5 * yg[1:-1] + 0.25 * yg[2:]
        else:
            xs, ys = xg, yg
        dx = np.diff(xs)
        dy = np.diff(ys)
        dist = np.hypot(dx, dy)
        moving = dist > 45.0
        hdg = np.arctan2(dx, dy)
        dhdg = (np.diff(hdg, prepend=hdg[0]) + np.pi) % (2.0 * np.pi) - np.pi
        paired = moving & np.r_[False, moving[:-1]]
        turn = np.where(paired, dhdg, 0.0)
        p_g = _prefix(np.column_stack((dist, turn, np.abs(turn))))
        dt_grid = max(float(grid[1] - grid[0]), 1.0)
        for w_idx, win in enumerate(ADSB_HORIZ_WINDOWS):
            half_k = max(1, int(round(0.5 * win / dt_grid)))
            idx_arr = np.arange(grid.size)
            a = np.clip(idx_arr - half_k, 0, grid.size - 1)
            b = np.clip(idx_arr + half_k + 1, 1, grid.size)
            b = np.maximum(b, a + 1)
            plen, net_t, abs_t = (p_g[b - 1] - p_g[a]).T
            disp = np.hypot(xs[b - 1] - xs[a], ys[b - 1] - ys[a])
            out[:, w_idx, 2] = np.clip(disp / np.maximum(plen, 1.0), 0.0, 1.0)
            out[:, w_idx, 3] = np.clip(abs_t / np.pi, 0.0, 4.0)
            out[:, w_idx, 4] = np.clip(net_t / np.pi, -4.0, 4.0)

    return out.reshape(grid.size, n_win * 5)


def extract_adsb_phase_features(track: CleanTrack, max_frames: int = ADSB_MAX_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Extract high-resolution 44-dim commercial ADS-B phase features on a uniform relative-time grid."""
    pos_ix = np.flatnonzero(~track.pos_outlier)
    if pos_ix.size < 2:
        return np.empty(0, dtype=np.float64), np.empty((0, ADSB_FEATURE_DIM), dtype=np.float32)

    t_pos = track.rel_t[pos_ix]
    t0, t1 = float(t_pos[0]), float(t_pos[-1])
    dur = max(t1 - t0, 1.0)
    step = max(3.0, dur / (max_frames - 1))
    n_frames = int(np.clip(round(dur / step) + 1, 16, max_frames))
    grid = np.linspace(t0, t1, n_frames, dtype=np.float64)

    alt_ix = pos_ix[track.alt_valid[pos_ix]]
    spd_ix = pos_ix[track.spd_valid[pos_ix]]
    t_alt, v_alt = track.rel_t[alt_ix], track.alt[alt_ix]
    t_spd, v_spd = track.rel_t[spd_ix], track.spd[spd_ix]

    alt_g, alt_ok = _safe_interp_mask(t_alt, v_alt, grid, max_gap_s=240.0)
    spd_g, spd_ok = _safe_interp_mask(t_spd, v_spd, grid, max_gap_s=240.0)
    gs_ix = pos_ix[np.isfinite(track.ground_speed_ms[pos_ix])]
    gs_g, _ = _safe_interp_mask(track.rel_t[gs_ix], track.ground_speed_ms[gs_ix], grid, max_gap_s=240.0)
    eff_spd = np.where(spd_ok > 0.15, spd_g, gs_g)

    if v_alt.size:
        max_alt = float(np.max(v_alt))
        low_mask = v_alt <= 65.0
        if np.any(low_mask):
            if t_spd.size:
                low_spds = np.interp(t_alt[low_mask], t_spd, v_spd)
                true_gnd = v_alt[low_mask][low_spds <= 55.0]
            else:
                true_gnd = v_alt[low_mask]
        else:
            true_gnd = np.empty(0, dtype=np.float64)
        has_ground_ref = 1.0 if true_gnd.size >= 2 else 0.0
        if has_ground_ref > 0.5:
            ground_base = float(np.clip(np.percentile(true_gnd, 20), 0.0, 50.0))
            ground_ceil = ground_base + 25.0
            alt_agl = np.maximum(0.0, alt_g - ground_base)
            min_alt_ref = ground_base
        else:
            ground_ceil = -9999.0
            alt_agl = np.maximum(0.0, alt_g)
            min_alt_ref = 0.0
    else:
        max_alt = 1000.0
        has_ground_ref = 0.0
        ground_ceil = -9999.0
        alt_agl = np.zeros(n_frames, dtype=np.float64)
        min_alt_ref = 0.0

    has_alt = float(v_alt.size > 0)
    has_spd = float(v_spd.size > 0 or gs_ix.size > 0)
    is_ground_alt = np.where(
        (has_alt > 0.5) & (has_ground_ref > 0.5) & (alt_g <= ground_ceil) & (eff_spd <= 55.0),
        1.0,
        0.0,
    )
    is_park = ((has_spd > 0.5) & (eff_spd <= 2.2) & (gs_g <= 3.2) & (is_ground_alt > 0.5)).astype(np.float64)
    is_taxi = ((has_spd > 0.5) & (eff_spd > 2.2) & (eff_spd <= 28.0) & (is_ground_alt > 0.5)).astype(np.float64)

    basic = np.column_stack((
        alt_ok,
        spd_ok,
        np.clip(alt_g / 12000.0, -0.2, 2.0) * has_alt,
        np.clip(alt_agl / 12000.0, -0.2, 2.0) * has_alt,
        np.clip(alt_agl / max(max_alt - min_alt_ref, 300.0), -0.1, 1.2) * has_alt,
        is_ground_alt,
        _sigmoid((1500.0 - alt_agl) / 450.0) * has_alt,
        _sigmoid((3000.0 - alt_agl) / 600.0) * has_alt,
        np.clip(spd_g / 250.0, 0.0, 2.0) * (v_spd.size > 0),
        np.clip(gs_g / 250.0, 0.0, 2.0) * (gs_ix.size > 0),
        is_park,
        is_taxi,
        (grid - t0) / dur,
        np.full(n_frames, np.log1p(dur / 3600.0), dtype=np.float64),
    ))

    vert = _vertical_window_features(t_alt, v_alt, grid)
    horiz = _horiz_speed_window_features(t_pos, track.x_m[pos_ix], track.y_m[pos_ix], t_spd, v_spd, grid)
    feats = np.concatenate((basic, vert, horiz), axis=1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return grid, feats


def _build_phase_net_class():
    import torch
    from torch import nn

    class _DilatedBlock(nn.Module):
        def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
            super().__init__()
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
            self.norm1 = nn.GroupNorm(8, channels)
            self.norm2 = nn.GroupNorm(8, channels)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            h = self.drop(self.act(self.norm1(self.conv1(x))))
            h = self.drop(self.act(self.norm2(self.conv2(h))))
            return x + h

    class ADSBPhaseNet(nn.Module):
        """High-resolution 8-class commercial ADS-B flight phase segmenter (~3.0M params)."""

        def __init__(self, in_dim: int = ADSB_FEATURE_DIM, hidden: int = 192, dropout: float = 0.1):
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
            self.tcn = nn.Sequential(*[_DilatedBlock(hidden, d, dropout=dropout) for d in (1, 2, 4, 8, 16, 32)])
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.head = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Linear(hidden, len(PHASE_CLASSES)),
            )

        def forward(self, x, lengths=None):
            h = self.in_proj(x).transpose(1, 2)
            h = self.tcn(h).transpose(1, 2)
            if lengths is not None:
                packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
                out, _ = self.gru(packed)
                out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            else:
                out, _ = self.gru(h)
            return self.head(out)

    return ADSBPhaseNet


def _decode_phase_segments(path: np.ndarray, probs: np.ndarray, grid: np.ndarray, cfg: dict) -> list[dict]:
    """Decode Viterbi phase indices into clean merged segments with confidence and runner-up info."""
    if grid.size == 0:
        return []
    edges = np.r_[grid[0], 0.5 * (grid[:-1] + grid[1:]), grid[-1]]
    min_dur = float(cfg.get("min_duration_s", 30.0))

    # Build raw contiguous runs
    runs: list[list] = []
    for k, cls_id in enumerate(path.tolist()):
        if not runs or runs[-1][0] != cls_id:
            runs.append([cls_id, k, k + 1])
        else:
            runs[-1][2] = k + 1

    # Absorb ultra-short interior glitches except 起飞 (2) and 着陆 (7)
    if cfg.get("two_sided",False):
        prior = _phase_prior(probs.shape[-1],float(cfg.get("stay_bonus",4.8)))
        while len(runs)>1:
            short=[(edges[e]-edges[s],i) for i,(k,s,e) in enumerate(runs)
                   if k not in (2,7) and edges[e]-edges[s]<min_dur]
            if not short:
                break
            _,i=min(short)
            _,lo,hi=runs[i]
            def evidence(j):
                """Compare both adjacent emissions and feasible entry/exit costs."""
                k=runs[j][0]
                # Identical neighbors tie. Otherwise account for transition direction.
                emission=float(np.log(probs[lo:hi,k].clip(1e-6)).mean())
                outer=runs[i-2][0] if j<i and i>=2 else (runs[i+2][0] if j>i and i+2<len(runs) else None)
                if outer is not None:
                    emission += .1*(prior[outer,k] if j<i else prior[k,outer])
                return emission
            j=max((q for q in (i-1,i+1) if 0<=q<len(runs)),key=evidence)
            runs[j][1:]=[min(runs[j][1],lo),max(runs[j][2],hi)]
            runs.pop(i)
            if 0<i<len(runs) and runs[i-1][0]==runs[i][0]:
                runs[i-1][2]=runs.pop(i)[2]
    elif len(runs) > 1:
        cleaned: list[list] = []
        for cls_id, s, e in runs:
            dur = float(edges[e] - edges[s])
            if dur < min_dur and cls_id not in (2, 7) and cleaned:
                cleaned[-1][2] = e
            elif cleaned and cleaned[-1][0] == cls_id:
                cleaned[-1][2] = e
            else:
                cleaned.append([cls_id, s, e])
        if len(cleaned) > 1 and float(edges[cleaned[0][2]] - edges[cleaned[0][1]]) < min_dur and cleaned[0][0] not in (2, 7):
            cleaned[1][1] = cleaned[0][1]
            cleaned.pop(0)
        runs = cleaned

    segments: list[dict] = []
    for cls_id, s, e in runs:
        avg_p = probs[s:e].mean(axis=0)
        order = np.argsort(-avg_p)
        sec = int(order[1]) if int(order[0]) == cls_id and len(order) > 1 else int(order[0])
        a, b = float(edges[s]), float(edges[e])
        segments.append({
            "label": PHASE_CLASSES[cls_id],
            "start_rel_t": a,
            "end_rel_t": b,
            "duration_s": b - a,
            "confidence": float(avg_p[cls_id]),
            "second_label": PHASE_CLASSES[sec],
            "second_prob": float(avg_p[sec]),
        })
    return segments


def _phase_prior(n_cls,stay_bonus):
    """Share the same transition prior for decoding and short-run assignment."""
    trans = np.zeros((n_cls, n_cls), dtype=np.float64)
    np.fill_diagonal(trans, stay_bonus)
    # Soft transition priors encouraging natural takeoff/landing chains and discouraging invalid reversals.
    # Classes: 0=地面停放, 1=滑行, 2=起飞, 3=航路爬升, 4=航路巡航, 5=航路下降, 6=进近, 7=着陆
    trans[6, 7] += 2.2   # 进近 -> 着陆
    trans[7, 1] += 2.2   # 着陆 -> 滑行
    trans[7, 0] += 2.0   # 着陆 -> 地面停放
    trans[6, 1] -= 3.5   # soft penalty against 进近 -> 滑行 skipping 着陆
    trans[6, 0] -= 3.5   # soft penalty against 进近 -> 地面停放 skipping 着陆
    trans[3, 2] -= 4.5   # soft penalty against 航路爬升 -> 起飞
    trans[4, 2] -= 4.5   # soft penalty against 航路巡航 -> 起飞
    trans[5, 2] -= 4.5   # soft penalty against 航路下降 -> 起飞

    return trans


def _viterbi_adsb_paths(probs: np.ndarray, lengths: np.ndarray, stay_bonus: float) -> np.ndarray:
    """Aviation-informed Viterbi decoder using soft transition priors (e.g. preferring Approach->Landing->Taxi)."""
    bsz, t_max, n_cls = probs.shape
    logp = np.log(np.clip(probs, 1e-6, 1.0))
    trans = _phase_prior(n_cls,stay_bonus)
    paths = np.zeros((bsz, t_max), dtype=np.int64)
    for b in range(bsz):
        n = int(lengths[b])
        if n <= 0:
            continue
        dp = np.empty((n, n_cls), dtype=np.float64)
        ptr = np.zeros((n, n_cls), dtype=np.int64)
        dp[0] = logp[b, 0]
        for t in range(1, n):
            scores = dp[t - 1, :, None] + trans
            best = np.argmax(scores, axis=0)
            ptr[t] = best
            dp[t] = scores[best, np.arange(n_cls)] + logp[b, t]
        cur = int(np.argmax(dp[n - 1]))
        paths[b, n - 1] = cur
        for t in range(n - 2, -1, -1):
            cur = int(ptr[t + 1, cur])
            paths[b, t] = cur
    return paths


def _apply_airborne_ground_mask(probs_row: np.ndarray, feats_row: np.ndarray) -> np.ndarray:
    """Suppress ground-contact phases (park/taxi/landing) ONLY on frames with credible airborne altitude evidence."""
    # feats columns: 0=alt_ok, 3=alt_agl/12000, 5=is_ground_alt
    alt_ok = feats_row[:, 0]
    alt_agl_m = feats_row[:, 3] * 12000.0
    is_gnd = feats_row[:, 5]
    # Only suppress when altitude is credibly observed (preserve neutral emissions when altitude is missing!).
    has_any_gnd = bool(np.any(is_gnd > 0.5))
    alt_thresh = 90.0 if has_any_gnd else 50.0
    mask_gnd = (alt_ok > 0.25) & (alt_agl_m > alt_thresh) & (is_gnd < 0.5)
    if not np.any(mask_gnd):
        return probs_row
    out = probs_row.copy()
    out[mask_gnd, 0] *= 0.005
    out[mask_gnd, 1] *= 0.005
    out[mask_gnd, 7] *= 0.005
    out /= np.maximum(out.sum(axis=-1, keepdims=True), 1e-8)
    return out


class ADSBPhaseSegmenter:
    """Inference wrapper for dedicated Model #2 (weights/adsb_phase_net.pt)."""

    def __init__(self, weights_path: Path | str = DEFAULT_ADSB_WEIGHTS, device: str | None = None):
        import os
        import torch

        self.weights_path = Path(weights_path)
        env_dev = (os.getenv("B01_TORCH_DEVICE") or os.getenv("B01_NEURAL_DEVICE") or "").strip()
        chosen = device or env_dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(chosen)
        ADSBPhaseNet = _build_phase_net_class()
        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model = ADSBPhaseNet(
            in_dim=int(ckpt.get("feature_dim", ADSB_FEATURE_DIM)),
            hidden=int(ckpt.get("hidden_dim", 192)),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        try:
            self.model = model.to(self.device)
            self.mean = ckpt["feature_mean"].to(self.device, dtype=torch.float32)
            self.std = ckpt["feature_std"].to(self.device, dtype=torch.float32)
        except torch.cuda.OutOfMemoryError:
            self.device = torch.device("cpu")
            torch.cuda.empty_cache()
            self.model = model.to(self.device)
            self.mean = ckpt["feature_mean"].to(self.device, dtype=torch.float32)
            self.std = ckpt["feature_std"].to(self.device, dtype=torch.float32)
        self.decode_config = dict(ADSB_DECODE_CONFIG, **(ckpt.get("decode_config") or {}))
        self.decode_config.setdefault("two_sided",True)
        self.max_frames = int(ckpt.get("max_frames", ADSB_MAX_FRAMES))
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def to_cpu(self) -> None:
        """Move weights off GPU and release cached CUDA blocks after batch preprocessing."""
        import torch
        if self.device.type == "cuda":
            self.device = torch.device("cpu")
            self.model.to(self.device)
            self.mean = self.mean.to(self.device)
            self.std = self.std.to(self.device)
            torch.cuda.empty_cache()

    def segment_tracks_batch(self, tracks: list[CleanTrack], batch_size: int = 32) -> list[list[dict]]:
        import torch

        results: list[list[dict]] = [[] for _ in tracks]
        valid_items = []
        for idx, tr in enumerate(tracks):
            grid, feats = extract_adsb_phase_features(tr, max_frames=self.max_frames)
            if grid.size >= 2:
                valid_items.append((idx, grid, feats))
        if not valid_items:
            return results

        # Bucket by exact frame count so GroupNorm + Conv1d outputs are 100% batch-invariant (zero padding bleed).
        buckets: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for item in valid_items:
            buckets.setdefault(len(item[2]), []).append(item)

        with torch.inference_mode():
            for frame_len in sorted(buckets):
                group = buckets[frame_len]
                for start in range(0, len(group), batch_size):
                    chunk = group[start:start + batch_size]
                    raw_np = np.stack([f for _, _, f in chunk], axis=0)
                    lengths = torch.full((len(chunk),), frame_len, dtype=torch.long)
                    try:
                        stacked = torch.from_numpy(raw_np).to(self.device, dtype=torch.float32)
                        normed = (stacked - self.mean) / self.std
                        logits = self.model(normed, lengths)
                        probs = logits.float().softmax(dim=-1).cpu().numpy()
                    except torch.cuda.OutOfMemoryError:
                        self.to_cpu()
                        stacked = torch.from_numpy(raw_np).to(self.device, dtype=torch.float32)
                        normed = (stacked - self.mean) / self.std
                        logits = self.model(normed, lengths)
                        probs = logits.float().softmax(dim=-1).cpu().numpy()
                    for row_i, (_, _, feats_np) in enumerate(chunk):
                        probs[row_i] = _apply_airborne_ground_mask(probs[row_i], feats_np)
                    paths = _viterbi_adsb_paths(probs, lengths.numpy(), float(self.decode_config["stay_bonus"]))
                    for row_i, (orig_idx, grid, _) in enumerate(chunk):
                        results[orig_idx] = _decode_phase_segments(paths[row_i], probs[row_i], grid, self.decode_config)
        return results

    def segment_track(self, track: CleanTrack) -> list[dict]:
        return self.segment_tracks_batch([track], batch_size=1)[0]
