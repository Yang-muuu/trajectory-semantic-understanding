"""Offline temporal semantics for irregularly sampled B01 aircraft trajectories."""

from functools import lru_cache
from pathlib import Path

import numpy as np
if __package__:
    from .track_cleaner import CleanTrack
    from .physics_segmenter import analyze_track_physics
else:
    from track_cleaner import CleanTrack
    from physics_segmenter import analyze_track_physics


ALT_CLASSES = ("巡航保持", "爬升", "下降", "阶梯型上升", "阶梯型下降", "高度周期波动")
SPD_CLASSES = ("速度保持", "加速", "减速", "阶梯型加速", "阶梯型减速", "速度周期波动")
PLANAR_CLASSES = ("直线飞行", "往返巡航", "盘旋绕飞", "八字绕飞", "跑道巡逻", "地面停放", "滑行", "起飞", "进近", "其他复杂机动")
PHASE_CLASSES = ("地面停放", "滑行", "起飞", "航路爬升", "航路巡航", "航路下降", "进近", "着陆")
HEADS = {"alt": ALT_CLASSES, "spd": SPD_CLASSES, "planar": PLANAR_CLASSES, "phase": PHASE_CLASSES}
TURN_WINDOWS = (30., 60., 120., 240., 480., 900., 1800.)
LEVEL_WINDOWS = (120., 300., 600.)
FEATURE_DIM = 14 + 6 * len(TURN_WINDOWS) + 10 * len(LEVEL_WINDOWS)
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "traj_sem_net.pt"
DECODE_CONFIG = {"stay_bonus": 2.5, "min_duration_s": 40.}


def _prefix(values):
    """Prefix sums along the time axis with a zero at index zero."""
    sums = np.empty((len(values) + 1, *values.shape[1:]), dtype=np.float64)
    sums[0] = 0.
    np.cumsum(values, axis=0, dtype=np.float64, out=sums[1:])
    return sums


def _readings(track, indices):
    """Return scalar observations according to production quality masks."""
    valid = np.column_stack((track.alt_valid[indices], track.spd_valid[indices]))
    values = np.column_stack((track.alt[indices], track.spd[indices]))
    return np.where(valid, values, 0.), valid


def _turn_steps(track, ix, x, y):
    """Measure native wrapped heading changes for observed-segment summaries."""
    dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
    measured = track.hdg_valid[ix]
    bearing = np.where(measured, track.hdg[ix], np.degrees(np.arctan2(dx, dy)))
    usable = measured | (np.hypot(dx, dy) > 0.)
    paired = usable & np.r_[False, usable[:-1]]
    return np.where(paired, (np.diff(bearing, prepend=bearing[0]) + 180.) % 360. - 180., 0.), paired


def _geometry_features(t, x, y, grid):
    """Measure direction, shape and closure with smoothed ENU displacement vectors."""
    if t.size < 2:
        return np.zeros((grid.size, 6 * len(TURN_WINDOWS)))
    # Smooth position first, then estimate the tangent over several fixes in
    # physical time. A wider window at low sampling rates averages noisy chords.
    half = np.clip(np.median(np.diff(t)) * 1.20, 12., 29.)
    offsets = np.array([-half, 0., half])[:, None]
    sample = t + offsets
    sx = np.array([.25, .50, .25]) @ np.interp(sample, t, x)
    sy = np.array([.25, .50, .25]) @ np.interp(sample, t, y)
    before, after = t - half, t + half
    vx = np.interp(after, t, sx) - np.interp(before, t, sx)
    vy = np.interp(after, t, sy) - np.interp(before, t, sy)
    moving = np.hypot(vx, vy) > 1.5 * (np.minimum(after, t[-1]) - np.maximum(before, t[0]))
    cross = vx[:-1] * vy[1:] - vy[:-1] * vx[1:]
    dot = vx[:-1] * vx[1:] + vy[:-1] * vy[1:]
    turn = np.r_[0., np.where(moving[1:] & moving[:-1], np.arctan2(cross, dot), 0.)]
    distance = np.hypot(np.diff(sx, prepend=sx[0]), np.diff(sy, prepend=sy[0]))
    # Curvature is measured in radians/km. The floor suppresses taxi/parking jitter.
    curvature = np.clip(turn / np.maximum(distance / 1000., .02), -30., 30.)
    step = _prefix(np.column_stack((distance, turn, np.maximum(np.abs(turn) - np.deg2rad(2.), 0.),
                                    curvature, curvature**2)))
    shape = _prefix(np.column_stack((sx, sy, sx*sx, sy*sy, sx*sy)))
    half_windows = np.asarray(TURN_WINDOWS)[:, None] * .5
    a = t.searchsorted(grid - half_windows).clip(max=t.size - 1)
    b = t.searchsorted(grid + half_windows, side="right").clip(min=1)
    b = np.maximum(b, a + 1)
    count = b - a
    length, net, absolute, curv_sum, curv_square = (step[b] - step[a + 1]).transpose(2, 0, 1)
    dx, dy = sx[b - 1] - sx[a], sy[b - 1] - sy[a]
    disp = np.hypot(dx, dy)
    mx, my, x2, y2, xy = ((shape[b] - shape[a]) / count[:, :, None]).transpose(2, 0, 1)
    xx, yy, cov = x2 - mx*mx, y2 - my*my, xy - mx*my
    gap = np.hypot(xx - yy, 2.*cov)
    major = np.maximum((xx + yy + gap) * .5, 0.)
    minor = np.maximum((xx + yy - gap) * .5, 0.)
    aspect = np.sqrt((minor + 4.) / (major + 4.))
    pairs = np.maximum(count - 1, 1)
    variance = np.maximum(curv_square / pairs - (curv_sum / pairs)**2, 0.)
    revisit = np.clip(1. - disp / np.maximum(np.sqrt(major), 1.), 0., 1.) * length / (length + 30.)
    channels = (disp / np.maximum(length, 1.), net / np.pi, absolute / np.pi,
                np.log1p(variance), aspect * length / (length + 5.), revisit)
    return np.stack(channels, axis=-1).transpose(1, 0, 2).reshape(grid.size, -1)


def _staircase_jumps(t, flat, values, minimum_jump, max_gap):
    """Locate jumps bracketed by sustained plateaus and exclude long observation gaps."""
    runs = np.flatnonzero(np.diff(np.r_[False, flat, False])).reshape(-1, 2)
    sustained = runs[t[runs[:, 1]] - t[runs[:, 0]] >= 35.]
    end, start = sustained[:-1, 1], sustained[1:, 0]
    width = t[start] - t[end]
    abrupt = (width <= max_gap) & (abs(values[start] - values[end]) >= minimum_jump)
    return .5 * (t[end[abrupt]] + t[start[abrupt]])


def _level_features(t, values, grid, flat_rate, minimum_jump, noise_floor):
    """Fit local trends and measure plateaus, jumps and detrended oscillations."""
    if t.size < 2:
        return np.zeros((len(LEVEL_WINDOWS), grid.size, 5))
    dt = np.diff(t)
    delta = np.diff(values)
    max_gap = max(35., 2.5 * np.median(dt))
    # Estimate quantization and sensor jitter from the error of a fix against
    # the line through its neighbors. A monotonic slope cancels in this error.
    noise = 0.
    if t.size >= 5:
        local_error = (delta[:-1] * dt[1:] - delta[1:] * dt[:-1]) / (dt[:-1] + dt[1:])
        noise = 1.4826 * np.median(np.abs(local_error))
    flat = (np.abs(delta) <= np.maximum(flat_rate * dt, 1.35 * noise)) & (dt <= max_gap)
    jumps = _staircase_jumps(t, flat, values, max(minimum_jump, 2.5 * noise), max_gap)
    moments = _prefix(np.column_stack((t, values, t*t, values*values, t*values)))
    steps = _prefix(np.column_stack((np.r_[0., dt], np.r_[0., dt*flat])))
    half = np.asarray(LEVEL_WINDOWS)[:, None] * .5
    a = t.searchsorted(grid - half)
    b = t.searchsorted(grid + half, side="right")
    count = np.maximum(b - a, 1)
    mt, mv, t2, v2, tv = ((moments[b] - moments[a]) / count[:, :, None]).transpose(2, 0, 1)
    tv -= mt*mv
    time_var, value_var = np.maximum(t2 - mt*mt, 0.), np.maximum(v2 - mv*mv, 0.)
    slope = np.divide(tv, time_var, out=np.zeros_like(tv), where=time_var > 1.)
    r2 = np.clip(slope * tv / np.maximum(value_var, 1e-9), 0., 1.)
    observed, plateau = (steps[b] - steps[np.minimum(a + 1, b)]).transpose(2, 0, 1)
    jump_count = jumps.searchsorted(grid + half, side="right") - jumps.searchsorted(grid - half)

    # Sample detrended values at equal physical intervals. A deadband and a
    # carried sign count excursions through zero without counting sensor noise.
    low = np.maximum(grid - half, t[0])
    high = np.minimum(grid + half, t[-1])
    sample = low[:, :, None] + (high - low)[:, :, None] * np.linspace(0., 1., 13)
    residual = np.interp(sample, t, values) - (mv[:, :, None] + slope[:, :, None] * (sample - mt[:, :, None]))
    sign = np.where(np.abs(residual) > max(noise_floor, 1.6 * noise), np.sign(residual), 0.)
    index = np.maximum.accumulate(np.where(sign != 0., np.arange(sign.shape[-1]), 0), axis=-1)
    filled = np.take_along_axis(sign, index, axis=-1)
    flips = np.count_nonzero(filled[:, :, 1:] * filled[:, :, :-1] < 0, axis=-1)
    flips = np.where(b - a >= 5, flips, 0.)
    return np.stack((slope, r2, plateau / np.maximum(observed, 1.), jump_count, flips), axis=-1)


@lru_cache(maxsize=32)
def _scalar_profile(time_bytes, value_bytes, grid_bytes, flat_rate, jump, noise):
    """Reuse identical detrending windows across repeated inference passes."""
    return _level_features(np.frombuffer(time_bytes), np.frombuffer(value_bytes),
                           np.frombuffer(grid_bytes), flat_rate, jump, noise)


def extract_track_grid_features(track: CleanTrack, max_frames: int = 512, *, spacing_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return uniform relative seconds and finite physical features for the model.

    The first 14 channels contain height, speed, observed masks, low-altitude
    and low-speed flags, progress through the track and 300-second context.
    Geometry follows in window order, then paired altitude and speed profiles
    in window order. Only model features are interpolated through missing data.
    """
    if max_frames < 2:
        raise ValueError("max_frames must be at least two")
    pos = ~track.pos_outlier
    if not pos.any():
        return np.empty(0), np.empty((0, FEATURE_DIM), np.float32)
    t, x, y = track.rel_t[pos], track.x_m[pos], track.y_m[pos]
    duration = t[-1] - t[0]
    spacing = np.clip(duration / 256., 5., 20.) if spacing_s is None else spacing_s
    if spacing <= 0.:
        raise ValueError("spacing_s must be positive")
    grid = np.linspace(t[0], t[-1], min(max_frames, int(np.ceil(duration / spacing)) + 1))
    nearest = np.searchsorted((track.rel_t[1:] + track.rel_t[:-1]) * .5, grid)
    base, profiles = [], []
    for values, valid, scale, thresholds, flat_rate, jump, noise in (
            (track.alt, track.alt_valid, 10000., (50., 400.), .35, 15., 18.),
            (track.spd, track.spd_valid, 250., (20., 45.), .055, 1.5, 1.2)):
        time, observed = track.rel_t[valid], values[valid]
        if time.size:
            before, current, after = np.interp(grid + np.array([-300., 0., 300.])[:, None], time, observed)
            minimum = observed.min()
        else:
            before, current, after = np.zeros((3, grid.size))
            minimum = 0.
        base.extend((current / scale, valid[nearest],
                     (current <= thresholds[0]) & bool(time.size), (current <= thresholds[1]) & bool(time.size),
                     (current - before) / scale, (after - current) / scale))
        if scale == 10000.:
            alt_relative = (current - minimum) / scale
        # Key on immutable scalar samples, including their actual clock. Cap
        # both input and output storage and never expose cached arrays.
        if time.size <= 8192 and grid.size <= 512 and time.dtype == observed.dtype == grid.dtype == np.float64:
            profiles.append(_scalar_profile(time.tobytes(), observed.tobytes(), grid.tobytes(), flat_rate, jump, noise))
        else:
            profiles.append(_level_features(time, observed, grid, flat_rate, jump, noise))
    context = np.column_stack((*base, alt_relative, (grid - t[0]) / max(duration, 1.)))
    geometry = _geometry_features(t, x, y, grid)
    levels = np.concatenate(profiles, axis=-1).transpose(1, 0, 2).reshape(grid.size, -1)
    return grid, np.column_stack((context, geometry, levels)).astype(np.float32)


def extract_track_features(track: CleanTrack, max_frames: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Return the uniform time grid and model inputs for a cleaned trajectory."""
    return extract_track_grid_features(track, max_frames)


def _viterbi_paths(probs, lengths, stay_bonus):
    """Decode a padded batch with shared uniform switch costs in O(B*T*C)."""
    logp = np.log(np.maximum(probs, 1e-30))
    batch, steps, classes = probs.shape
    states = np.arange(classes)
    rows = np.arange(batch)
    back = np.empty((steps, batch, classes), dtype=np.intp)
    score = logp[:, 0].copy()
    for i in range(1, steps):
        best = score.argmax(1)
        switch = score[rows, best, None]
        source = best[:, None]
        if stay_bonus < 0 and classes > 1:
            other = np.where(states == source, -np.inf, score).argmax(1)
            source = np.where(states == source, other[:, None], source)
            switch = np.take_along_axis(score, source, axis=1)
        stay = score + stay_bonus >= switch
        active = (i < lengths)[:, None]
        back[i] = np.where(stay | ~active, states, source)
        score = np.where(active, np.where(stay, score+stay_bonus, switch) + logp[:, i], score)
    path = np.empty((batch, steps), dtype=np.intp)
    path[:, -1] = score.argmax(1)
    for i in range(steps-1, 0, -1):
        path[:, i-1] = back[i, rows, path[:, i]]
    return path


def _segments(path, probs, grid, names, minimum, *, protect_edges=False):
    """Merge short runs using neighboring emission evidence and midpoint boundaries."""
    if not len(grid):
        return []
    edges = np.r_[grid[0], (grid[:-1]+grid[1:])*.5, grid[-1]]
    breaks = np.r_[0, np.flatnonzero(np.diff(path))+1, len(path)]
    runs = [[a, b, path[a]] for a, b in zip(breaks[:-1], breaks[1:])]
    limits = np.broadcast_to(minimum, (len(names),))
    while len(runs) > 1:
        short = []
        for i, (a, b, label) in enumerate(runs):
            bound = limits[label]
            if protect_edges and (a == 0 or b == len(grid)) and b - a >= 2 and probs[a:b, label].mean() >= .78:
                bound *= .60
            duration = edges[b] - edges[a]
            if duration < bound:
                short.append((duration, i))
        if not short:
            break
        _, i = min(short)
        a, b, _ = runs[i]
        neighbors = [j for j in (i-1, i+1) if 0 <= j < len(runs)]
        j = max(neighbors, key=lambda j: probs[a:b, runs[j][2]].sum())
        runs[j][:2] = [min(a, runs[j][0]), max(b, runs[j][1])]
        runs.pop(i)
        if 0 < i < len(runs) and runs[i-1][2] == runs[i][2]:
            runs[i-1][1] = runs.pop(i)[1]
    segments = []
    for a, b, label in runs:
        mean = probs[a:b].mean(0)
        other = max((k for k in range(len(names)) if k != label), key=mean.__getitem__, default=None)
        segments.append(dict(label=names[label], start_rel_t=float(edges[a]), end_rel_t=float(edges[b]),
                             duration_s=float(edges[b]-edges[a]), confidence=float(mean[label]),
                             second_label=names[other] if other is not None else None,
                             second_prob=float(mean[other]) if other is not None else 0.))
    return segments


def _decode_head_segments(path, probs, grid, head, config):
    """Apply identical duration rules in validation and production inference."""
    names = HEADS[head]
    if len(grid) < 2:
        return _segments(path, probs, grid, names, 0.)
    duration = grid[-1] - grid[0]
    cadence = duration / (len(grid) - 1)
    base = float(config.get("min_duration_s", DECODE_CONFIG["min_duration_s"]))
    limit = min(max(base, .012 * duration), 85., max(2. * cadence, .25 * duration))
    limits = np.full(len(names), limit)
    if head in ("phase", "planar"):
        short = {"地面停放", "滑行", "起飞", "进近", "着陆"}
        limits[[label in short for label in names]] = min(limit, 50. - min(.35 * cadence, 9.))
    return _segments(path, probs, grid, names, limits, protect_edges=True)


def viterbi_decode_segments(probs: np.ndarray, grid_t: np.ndarray, class_names: tuple[str, ...],
                            stay_bonus: float = 2.5, min_duration_s: float = 40.0) -> list[dict]:
    """Decode class probabilities into contiguous intervals in relative seconds."""
    probs, grid_t = np.asarray(probs), np.asarray(grid_t, dtype=float)
    if grid_t.ndim != 1 or probs.shape != (len(grid_t), len(class_names)) or not class_names:
        raise ValueError("Expected a time vector and a matching (time,classes) matrix")
    if not (np.isfinite(grid_t).all() and np.all(np.diff(grid_t)>0) and np.isfinite(probs).all()
            and np.all(probs >= 0) and np.all(probs.sum(axis=1) > 0)):
        raise ValueError("Expected increasing finite timestamps and valid emissions")
    if not len(grid_t):
        return []
    probs = probs / probs.sum(axis=1, keepdims=True)
    path = _viterbi_paths(probs[None], np.array([len(grid_t)]), stay_bonus)[0]
    return _segments(path, probs, grid_t, class_names, min_duration_s)


def compute_segment_kinematics(track: CleanTrack, start_rel_t: float, end_rel_t: float) -> dict:
    """Summarize observed values and within-window steps on each scalar channel.

    Step and plateau evidence can bridge short gaps between valid fixes.
    Scalar summaries and mean rates use the original observations and pairs.
    """
    window = (track.rel_t >= start_rel_t) & (track.rel_t <= end_rel_t)
    ix = np.flatnonzero(window & ~track.pos_outlier)
    values, valid = _readings(track, ix)
    intervals = np.diff(track.rel_t[window])
    cadence = np.median(intervals) if intervals.size else 0.
    max_gap = max(60., 4.0 * cadence)
    stats = {}
    for j, (key, rate_key, threshold, jump) in enumerate((("alt", "climb_rate", .35, 15.), ("spd", "accel", .055, 2.))):
        available = valid[:, j] & np.isfinite(values[:, j])
        observed = values[available, j]
        fixes = ix[available]
        t = track.rel_t[fixes]
        dt, delta = np.diff(t), np.diff(observed)
        for name, op in (("mean", np.mean), ("min", np.min), ("max", np.max)):
            stats[f"{name}_{key}"] = float(op(observed)) if observed.size else None
        stats[f"delta_{key}"] = float(observed[-1]-observed[0]) if observed.size else None
        paired = np.diff(fixes) == 1
        stats[rate_key+"_mean"] = float(delta[paired].sum()/dt[paired].sum()) if paired.any() else None

        connected = dt <= max_gap
        triples = connected[:-1] & connected[1:]
        noise = 0.
        if np.count_nonzero(triples) >= 3:
            # A steady slope cancels in the error against the line through adjacent fixes.
            errors = (delta[:-1] * dt[1:] - delta[1:] * dt[:-1]) / (dt[:-1] + dt[1:])
            noise = 1.4826 * np.median(np.abs(errors[triples]))
        # Interpolate only isolated reversals whose two sides are anomalous.
        # A real one-edge step to a persistent new level has no return edge.
        signal = observed.copy()
        if triples.any():
            edge_rate = delta / dt
            middle = np.median(edge_rate[connected])
            mad = np.median(abs(edge_rate[connected] - middle))
            limit = max(6. * mad, 2. * abs(middle), 3. * threshold)
            left, right = edge_rate[:-1] - middle, edge_rate[1:] - middle
            spikes = np.flatnonzero(triples & (left * right < 0.)
                                    & (np.minimum(abs(left), abs(right)) > limit)) + 1
            signal[spikes] = observed[spikes-1] + (
                (observed[spikes+1] - observed[spikes-1]) * dt[spikes-1] / (dt[spikes-1] + dt[spikes]))
        changes = np.diff(signal)
        flat = connected & (np.abs(changes) <= np.maximum(threshold * dt, 1.35 * noise))
        active = connected & ~flat
        # Use two-edge secants inside ramps, keeping isolated transitions at
        # their actual observed duration, including across short dropouts.
        edges = np.flatnonzero(active)
        continuous = active[1:] & active[:-1] & (changes[1:] * changes[:-1] > 0.)
        first = edges - np.r_[False, continuous][edges]
        last = edges + 1 + np.r_[continuous, False][edges]
        signed_rates = (signal[last] - signal[first]) / (t[last] - t[first])
        active_rates = abs(signed_rates)
        if len(active_rates) >= 5:
            median = np.median(active_rates)
            spread = np.median(abs(active_rates - median))
            active_rates = np.minimum(active_rates, median + max(6. * spread, median))
        stats[rate_key+"_active_p85"] = float(np.percentile(active_rates, 85)) if active_rates.size else None
        stats["plateau_frac_"+key] = float(dt[flat].sum()/dt[connected].sum()) if connected.any() else None

        runs = np.flatnonzero(np.diff(np.r_[False, flat, False])).reshape(-1, 2)
        lengths = t[runs[:, 1]] - t[runs[:, 0]]
        stats["longest_plateau_s_"+key] = float(lengths.max(initial=0.))
        min_plateau = min(35., 2. * cadence)
        is_sustained = (runs[:, 1] - runs[:, 0] >= 2) | (lengths >= min_plateau)
        sustained = runs[is_sustained]
        jumps = np.empty(0)
        purity = 0.
        if len(sustained):
            # A window can begin or end on a ramp. Include these outer
            # transitions but never count changes across a coverage hole.
            end = np.r_[0, sustained[:, 1]]
            start = np.r_[sustained[:, 0], len(signal) - 1]
            gaps = np.r_[0, np.cumsum(~connected)]
            net = signal[-1] - signal[0]
            directed = np.sign(net) * (signal[start] - signal[end])
            jumps = directed[(gaps[start] == gaps[end]) & (directed >= max(jump, 2.5 * noise))]
            if len(jumps) >= 2:
                progress = abs(net) / max(np.ptp(signal), 1e-9)
                monotonic = min(1., abs(net) / max(abs(changes[active]).sum(), 1e-9))
                shelf = min(1., stats["plateau_frac_"+key] / .18, lengths.max() / 25.)
                coverage = dt[connected].sum() / (t[-1] - t[0])
                ordered_jumps = np.sort(jumps)
                second_jump, max_jump = float(ordered_jumps[-2]), float(ordered_jumps[-1])
                balance = min(1., (second_jump / max(max_jump, 1e-9)) / .35)
                dominance = min(1., max(0., (.88 - max_jump / max(abs(net), 1e-9)) / .20))
                purity = float(np.clip(progress * monotonic * shelf * coverage * balance * dominance, 0., 1.))
        stats["step_count_"+key] = int(jumps.size)
        stats["max_step_jump_"+key] = float(jumps.max(initial=0.)) if connected.any() else None
        stats["mean_step_jump_"+key] = float(jumps.mean()) if jumps.size else (0. if connected.any() else None)
        stats["staircase_purity_"+key] = purity

        if key == "alt":
            rates = delta[paired] / dt[paired]
            stats["max_abs_climb_rate"] = float(np.abs(rates).max()) if rates.size else None
            x, y = track.x_m[fixes], track.y_m[fixes]
            horizontal = np.hypot(x[last] - x[first], y[last] - y[first])
            climbing = (signed_rates > threshold) & (horizontal > 1.)
            rise = active_rates * (t[last] - t[first])
            angles = np.degrees(np.arctan2(rise[climbing], horizontal[climbing]))
            stats["climb_angle_p85_deg"] = float(np.percentile(angles, 85)) if angles.size else None
    if len(ix):
        x, y = track.x_m[ix], track.y_m[ix]
        turn, _ = _turn_steps(track, ix, x, y)
        length = np.hypot(np.diff(x), np.diff(y)).sum()
        stats.update(net_turn_deg=float(turn.sum()), abs_turn_deg=float(abs(turn).sum()),
                     straightness=float(np.hypot(x[-1]-x[0], y[-1]-y[0])/length) if length else 0.)
    else:
        stats.update(net_turn_deg=None, abs_turn_deg=None, straightness=None)
    return stats


def summarize_window_semantics(track_sem: dict, start_rel_t: float, end_rel_t: float) -> dict:
    """Clip each head's intervals and choose the label with most overlapping seconds."""
    if end_rel_t < start_rel_t:
        raise ValueError("Window end precedes start")
    result = {}
    for head in HEADS:
        intervals, totals = [], {}
        segments = track_sem.get(head+"_segments", ())
        for i, s in enumerate(segments):
            a, b = max(start_rel_t, s["start_rel_t"]), min(end_rel_t, s["end_rel_t"])
            point = start_rel_t == end_rel_t and a == b and (a < s["end_rel_t"] or i == len(segments)-1)
            if b > a or point:
                intervals.append(dict(s, start_rel_t=a, end_rel_t=b, duration_s=b-a))
                totals[s["label"]] = totals.get(s["label"], 0.) + b-a
        result[head] = dict(dominant_label=max(totals, key=totals.get, default=None), intervals=intervals)
    return result


# Keep the NumPy simulator, feature extractor and decoder usable on CPU-only
# preprocessing hosts that do not have the optional neural runtime installed.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from torch import nn
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

    class _TemporalBlock(nn.Module):
        """Two dilated convolutions with per-frame grouped channel normalization."""

        def __init__(self, channels, dilation):
            """Initialize a symmetric residual block at one temporal scale."""
            super().__init__()
            self.convs = nn.ModuleList(
                nn.Conv1d(channels, channels, 5, dilation=dilation, padding=2*dilation) for _ in range(2)
            )
            self.norms = nn.ModuleList(nn.GroupNorm(8, channels) for _ in range(2))
            self.dropout = nn.Dropout(.1)

        def forward(self, x, mask):
            """Keep padding from entering valid frames through successive convolutions."""
            h = x
            for conv, norm in zip(self.convs, self.norms):
                batch, channels, steps = h.shape
                frames = conv(h).transpose(1, 2).reshape(-1, channels)
                h = self.dropout(F.gelu(norm(frames))).reshape(batch, steps, channels).transpose(1, 2) * mask
            return h + x


    class TrajectorySemanticNet(nn.Module):
        """Multi-scale residual TCN and packed bidirectional GRU with four frame heads."""

        def __init__(self, *, channels: int = 256, dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                     gru_hidden: int = 128, gru_layers: int = 2, dropout: float = 0.1):
            """Initialize the shared encoder, semantic classifiers and embedding projection."""
            super().__init__()
            self.dilations = tuple(dilations)
            if not self.dilations or min(self.dilations) < 1:
                raise ValueError("Expected positive temporal dilations")
            if not 0. <= dropout <= 1.:
                raise ValueError("Dropout must be between zero and one")
            self.dropout = dropout
            self.input_proj = nn.Sequential(nn.Linear(FEATURE_DIM, channels), nn.LayerNorm(channels), nn.GELU())
            self.blocks = nn.ModuleList(_TemporalBlock(channels, d) for d in self.dilations)
            for block in self.blocks:
                block.dropout.p = dropout
            self.gru = nn.GRU(channels, gru_hidden, num_layers=gru_layers, batch_first=True,
                              bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
            width = 2 * gru_hidden
            self.skip = nn.Linear(channels, width)
            self.alt_head = nn.Linear(width, len(ALT_CLASSES))
            self.spd_head = nn.Linear(width, len(SPD_CLASSES))
            self.planar_head = nn.Linear(width, len(PLANAR_CLASSES))
            self.phase_head = nn.Linear(width, len(PHASE_CLASSES))
            self.embed_head = nn.Linear(width, 128)
            self.attention_score = nn.Linear(width, 1)

        def arch_config(self) -> dict:
            """Return JSON-compatible constructor arguments, including single-layer dropout."""
            return dict(channels=self.gru.input_size, dilations=list(self.dilations),
                        gru_hidden=self.gru.hidden_size, gru_layers=self.gru.num_layers, dropout=self.dropout)

        def count_parameters(self) -> int:
            """Count trainable model parameters."""
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def forward(self, features, lengths=None):
            """Return four frame classifiers and masked attention pooling of 128-D embeddings."""
            if lengths is None:
                valid = None
            else:
                lengths = torch.as_tensor(lengths, device="cpu", dtype=torch.long)
                valid = torch.arange(features.size(1), device=features.device) < lengths.to(features.device)[:, None]
            mask = 1. if valid is None else valid[:, None]
            h = self.input_proj(features).transpose(1, 2) * mask
            for block in self.blocks:
                h = block(h, mask)
            h = h.transpose(1, 2)
            if lengths is None:
                recurrent, _ = self.gru(h)
            else:
                packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
                recurrent, _ = self.gru(packed)
                recurrent, _ = pad_packed_sequence(recurrent, batch_first=True, total_length=h.size(1))
            h = recurrent + self.skip(h)
            embedding = F.normalize(self.embed_head(h).float(), dim=-1)
            attention = self.attention_score(h).squeeze(-1).float()
            if valid is not None:
                attention = attention.masked_fill(~valid, -torch.inf)
            pooled = F.normalize((attention.softmax(dim=1).unsqueeze(-1) * embedding).sum(dim=1), dim=-1)
            return {"alt": self.alt_head(h), "spd": self.spd_head(h), "planar": self.planar_head(h),
                    "phase": self.phase_head(h), "embedding": embedding, "track_embedding": pooled}


class TrajectorySegmenter:
    """Batched offline inference from a locally trained checkpoint."""

    summarize_window_semantics = staticmethod(summarize_window_semantics)

    def __init__(self, weights_path=DEFAULT_WEIGHTS, device=None):
        """Load weights and train-split feature normalization on the chosen device."""
        import os
        import torch
        env_dev = (os.getenv("B01_TORCH_DEVICE") or os.getenv("B01_NEURAL_DEVICE") or "").strip()
        chosen = device or env_dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(chosen)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        if ckpt["feature_dim"] != FEATURE_DIM:
            raise ValueError("Checkpoint feature dimension mismatch")
        self.config = ckpt["config"]
        self.arch = dict(ckpt.get("arch") or {})
        self.model = TrajectorySemanticNet(**self.arch)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        try:
            self.model.to(self.device)
            self.mean, self.std = (torch.as_tensor(ckpt[key], dtype=torch.float32, device=self.device)
                                   for key in ("feat_mean", "feat_std"))
        except torch.cuda.OutOfMemoryError:
            self.device = torch.device("cpu")
            torch.cuda.empty_cache()
            self.model.to(self.device)
            self.mean, self.std = (torch.as_tensor(ckpt[key], dtype=torch.float32, device=self.device)
                                   for key in ("feat_mean", "feat_std"))
        if any(v.shape != (FEATURE_DIM,) or not v.isfinite().all() for v in (self.mean, self.std)) or (self.std <= 0).any():
            raise ValueError("Invalid checkpoint normalization")

    def to_cpu(self) -> None:
        """Move weights off GPU and release cached CUDA blocks after batch preprocessing."""
        if self.device.type == "cuda":
            self.device = torch.device("cpu")
            self.model.to(self.device)
            self.mean = self.mean.to(self.device)
            self.std = self.std.to(self.device)
            torch.cuda.empty_cache()

    def segment_track(self, track: CleanTrack, keep_frame_probs=False) -> dict:
        """Segment one track with the same code path as batch inference."""
        return self.segment_tracks_batch([track], keep_frame_probs=keep_frame_probs)[0]

    def _long_record(self,track,keep_frame_probs):
        """Overlap windows of at most 512 frames, then decode once on the full timeline."""
        grid,features=extract_track_grid_features(track, max_frames=3072, spacing_s=12.)
        n=len(grid)
        if n<=512:
            return None
        starts=list(range(0,n-512,384))+[n-512]
        batch=torch.from_numpy(np.stack([features[i:i+512] for i in starts])).to(self.device)
        pred=self.model((batch-self.mean)/self.std, np.full(len(starts),512))
        weights=np.minimum(np.arange(512)+1,np.arange(512,0,-1)).clip(max=64).astype(np.float32)
        denom=np.zeros(n,np.float32)
        for i in starts:
            denom[i:i+512]+=weights
        vector=pred["track_embedding"].cpu().numpy().mean(0)
        record={"track_id":track.track_id,"track_embedding":vector/max(1e-8,float(np.linalg.norm(vector)))}
        for head,names in HEADS.items():
            values=pred[head].float().softmax(-1).cpu().numpy()
            probs=np.zeros((n,len(names)),np.float32)
            for i,window in zip(starts,values):
                probs[i:i+512]+=weights[:,None]*window
            probs/=denom[:,None]
            path=_viterbi_paths(probs[None],np.array([n]),self.config.get("stay_bonus",2.5))[0]
            self._record_head(record,track,head,path,probs,grid,keep_frame_probs)
        return record

    def _record_head(self,record,track,head,path,probs,grid,keep):
        """Store observed-frame confidence and a sparse runner-up summary, never interpolated certainty."""
        segments=_decode_head_segments(path,probs,grid,head,self.config)
        record[head+"_segments"]=segments
        if keep:
            record.update(grid_t=grid)
            record[head+"_probs"]=probs.copy()
        if not segments:
            return
        valid=~track.pos_outlier
        if head in ("alt","spd"):
            valid=valid & getattr(track,head+"_valid")
        fixes=track.rel_t[valid]
        if len(fixes):
            at=np.searchsorted(fixes,grid)
            gap=np.minimum(abs(grid-fixes[np.maximum(0,at-1)]),abs(grid-fixes[np.minimum(len(fixes)-1,at)]))
            observed=gap<=45.
        else:
            observed=np.zeros(len(grid),bool)
        for seg in segments:
            lo,hi=np.searchsorted(grid,[seg["start_rel_t"],seg["end_rel_t"]],side="left")
            hi=min(len(grid),hi+int(hi==len(grid)-1 and seg["end_rel_t"]>=grid[-1]))
            local=observed[lo:hi]
            frac=float(local.mean()) if len(local) else 0.
            seg["observed_fraction"]=round(frac,3)
            # Preserve the calibrated baseline emissions; report support separately.
            seg["observed_confidence"]=round(seg["confidence"]*(.55+.45*frac),3)
            # Aggregate peaks over credible observations. Peripheral evidence only affects the
            # candidate list when it is sustained, and never replaces a primary segment.
            if len(local) and local.any():
                valid_probs=probs[lo:hi][local]
                labels=HEADS[head]
                col=labels.index(seg["label"])
                seg["weak_fraction"]=round(float((valid_probs[:,col]<.55).mean()),3)
                support=(valid_probs>=.20).mean(0)
                seg["alternatives"]={labels[j]:round(float(support[j]),3) for j in np.argsort(-support)[:3]
                                     if j!=col and support[j]>=.15}
            else:
                seg["weak_fraction"]=1.
                seg["alternatives"]={}

    def segment_tracks_batch(self, tracks, batch_size=64, keep_frame_probs=False) -> list[dict]:
        """Decode padded minibatches and return records in input order, including empty tracks."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with torch.inference_mode():
            try:
                return self._segment_batches(tracks, batch_size, keep_frame_probs)
            except torch.cuda.OutOfMemoryError:
                self.to_cpu()
                return self._segment_batches(tracks, batch_size, keep_frame_probs)

    def _segment_batches(self, tracks, batch_size, keep_frame_probs):
        results = []
        for offset in range(0, len(tracks), batch_size):
            chunk = tracks[offset:offset+batch_size]
            long_rows={}
            for i,t in enumerate(chunk):
                times = t.rel_t[~t.pos_outlier]
                if len(times) > 1 and times[-1]-times[0] > 6144.:
                    row=self._long_record(t,keep_frame_probs)
                    if row is not None:
                        long_rows[i]=row
            data = [extract_track_grid_features(t) for t in chunk]
            lengths = np.array([len(g) for g, _ in data])
            # A masked dummy frame lets empty tracks share the packed GRU path.
            batch = pad_sequence([torch.from_numpy(f if len(f) else np.zeros((1, FEATURE_DIM), np.float32))
                                  for _, f in data], batch_first=True).to(self.device)
            outputs = self.model((batch-self.mean)/self.std, lengths.clip(1))
            embedding = outputs["track_embedding"].cpu().numpy()
            embedding[lengths == 0] = 0.
            records = [dict(track_id=t.track_id, track_embedding=e.copy()) for t,e in zip(chunk, embedding)]
            for head, names in HEADS.items():
                p = outputs[head].float().softmax(-1).cpu().numpy()
                paths = _viterbi_paths(p, lengths, self.config.get("stay_bonus", DECODE_CONFIG["stay_bonus"]))
                for row, ((g, _), record) in enumerate(zip(data, records)):
                    prob = p[row,:len(g)]
                    self._record_head(record,chunk[row],head,paths[row,:len(g)],prob,g,keep_frame_probs)
            for i,record in long_rows.items():
                # Window inference is auxiliary. Preserve the global event chain and its ordering.
                records[i]["window_segments"]={h:record[h+"_segments"] for h in HEADS}
            for track, record in zip(chunk, records):
                record["physics_segments"] = analyze_track_physics(track)
            results.extend(records)
        return results
