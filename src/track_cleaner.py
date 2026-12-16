"""Clean trajectory observations and derive kinematics without filling missing data."""

from dataclasses import dataclass

import numpy as np

if __package__:
    from .common import parse_iso_utc
else:
    from common import parse_iso_utc


_EARTH_RADIUS_M = 6_371_008.8
_MAX_GROUND_SPEED = 1200.0
_ALT_LIMITS = (-200.0, 25000.0)
_SPD_LIMITS = (-0.1, 900.0)
_HDG_LIMITS = (0.0, 360.0)
_MIN_MEASUREMENTS, _MAX_MEASUREMENTS = np.array([_ALT_LIMITS, _SPD_LIMITS, _HDG_LIMITS]).T


@dataclass(slots=True)
class CleanTrack:
    """Sorted raw observations, quality masks, and right-aligned derived features.

    Step features are stored at their ending fix and use elapsed time since the
    previous usable fix. The ENU origin is the first usable position. Airport
    anchors are longitude/latitude pairs.
    """

    track_id: str
    start_epoch: float
    rel_t: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    alt: np.ndarray
    spd: np.ndarray
    hdg: np.ndarray
    alt_valid: np.ndarray
    spd_valid: np.ndarray
    hdg_valid: np.ndarray
    alt_raw_valid: np.ndarray
    spd_raw_valid: np.ndarray
    pos_outlier: np.ndarray
    alt_outlier: np.ndarray
    spd_outlier: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    dt: np.ndarray
    step_dist_m: np.ndarray
    ground_speed_ms: np.ndarray
    derived_hdg_deg: np.ndarray
    climb_rate_ms: np.ndarray
    accel_ms2: np.ndarray
    turn_rate_dps: np.ndarray
    takeoff_anchor: tuple[float, float] | None
    landing_anchor: tuple[float, float] | None
    same_airport: bool


def _sort_and_merge(observations: np.ndarray) -> np.ndarray:
    """Stably sort fixes and prefer in-range observations within duplicate groups."""
    timestamps = observations[:, 0]
    if not np.isfinite(timestamps).all():
        raise ValueError("Track timestamps must be finite")
    if np.all(timestamps[1:] > timestamps[:-1]):
        return observations
    ordered = observations[np.argsort(timestamps, kind="stable")]
    duplicates = ordered[1:, 0] == ordered[:-1, 0]
    if not duplicates.any():
        return ordered
    first = np.flatnonzero(np.r_[True, ~duplicates])
    merged = ordered[first]
    for group in np.flatnonzero(np.diff(np.r_[first, len(ordered)]) > 1):
        start = first[group]
        stop = first[group + 1] if group + 1 < len(first) else len(ordered)
        for duplicate in ordered[start + 1:stop]:
            if not _valid_position(*merged[group, 1:3]) and _valid_position(*duplicate[1:3]):
                merged[group, 1:3] = duplicate[1:3]
            kept = merged[group, 3:]
            incoming = duplicate[3:]
            kept_valid = (kept >= _MIN_MEASUREMENTS) & (kept <= _MAX_MEASUREMENTS)
            incoming_valid = (incoming >= _MIN_MEASUREMENTS) & (incoming <= _MAX_MEASUREMENTS)
            replace = ~np.isfinite(kept) | (~kept_valid & incoming_valid)
            kept[replace] = incoming[replace]
    return merged


def _valid_position(lon: np.ndarray | float, lat: np.ndarray | float) -> np.ndarray | np.bool_:
    """Identify finite longitude/latitude pairs in the WGS84 coordinate ranges."""
    return (np.abs(lon) <= 180.0) & (np.abs(lat) <= 90.0)


def _distance_m(lon1, lat1, lon2, lat2):
    """Measure great-circle distance for pairs of fixes in degrees."""
    dlon = np.deg2rad(lon2 - lon1)
    dlat = np.deg2rad(lat2 - lat1)
    hav = np.sin(dlat / 2) ** 2 + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))


def _teleport_bursts(time: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Find brief, distant excursions bracketed by a plausible continuing track."""
    rejected = np.zeros(time.size, dtype=bool)
    bad_step = _distance_m(lon[:-1], lat[:-1], lon[1:], lat[1:]) > _MAX_GROUND_SPEED * np.diff(time)
    # Check the longer bypasses first so a real fix between spoofed fixes is retained.
    for width in range(min(6, time.size - 2), 0, -1):
        left = np.flatnonzero(bad_step[:-width] & bad_step[width:])
        right = left + width + 1
        span = time[right] - time[left]
        plausible = _distance_m(lon[left], lat[left], lon[right], lat[right]) <= 450.0 * span
        for a, b, elapsed in zip(left[plausible], right[plausible], span[plausible]):
            if rejected[a] or rejected[b]:
                continue
            excursion = np.arange(a + 1, b)
            flank = np.r_[max(0, a - 6):a + 1, b:min(time.size, b + 7)]
            flank = flank[~rejected[flank]]
            # Wrap about the left anchor before taking a median across the dateline.
            local_lon = (lon[flank] - lon[a] + 180.0) % 360.0 - 180.0
            center_lon = lon[a] + np.median(local_lon)
            center_lat = np.median(lat[flank])
            x, y = lon[excursion], lat[excursion]
            limit = max(25_000.0, 450.0 * elapsed)
            far = (
                (_distance_m(x, y, center_lon, center_lat) > limit)
                & (_distance_m(x, y, lon[a], lat[a]) > limit)
                & (_distance_m(x, y, lon[b], lat[b]) > limit)
            )
            rejected[excursion[far]] = True
    return rejected


def _adaptive_excursions(time, lon, lat, spd):
    """Reject short out-and-back offsets only when both flanks support the bypass."""
    bad = np.zeros(time.size, dtype=bool)
    if time.size < 3:
        return bad
    distances = _distance_m(lon[:-1], lat[:-1], lon[1:], lat[1:])
    speed = distances / np.diff(time)
    measured = spd[np.isfinite(spd) & (spd > 0.)]
    typical = max(40., float(np.median(measured if measured.size else speed)))
    fast = speed > max(380., 4.5 * typical)
    if not fast.any():
        return bad
    abrupt = (speed > 3.*typical) & (distances > 1500.)
    # Pair the two discontinuities. A continuous fast leg or a large forward
    # displacement across a coverage gap cannot establish an excursion.
    for width in range(1, min(5, time.size - 2) + 1):
        # A longer sampling interval can dilute one side of the jump.
        paired = abrupt[:-width] & abrupt[width:] & (fast[:-width] | fast[width:])
        for a in np.flatnonzero(paired):
            b = a + width + 1
            if bad[a:b+1].any():
                continue
            local = np.r_[speed[max(0, a-3):a], speed[b:b+3]]
            readings = spd[a:b+1]
            reported = readings[np.isfinite(readings) & (readings > 0.)]
            reference = max(typical, float(np.median(local)) if local.size else 0.)
            if reported.size:
                reference = max(reference, float(np.median(reported)))
            if min(speed[a], speed[b-1]) <= 3. * reference:
                continue
            span = time[b] - time[a]
            direct = _distance_m(lon[a], lat[a], lon[b], lat[b])
            if direct > 1.8 * reference * span or direct > .5 * (distances[a] + distances[b-1]):
                continue
            # Each suspect fix must be far from the interpolated continuation.
            frac = (time[a+1:b] - time[a]) / span
            dlon = (lon[b] - lon[a] + 180.) % 360. - 180.
            residual = _distance_m(lon[a+1:b], lat[a+1:b], lon[a] + frac * dlon,
                                   lat[a] + frac * (lat[b] - lat[a]))
            if np.all(residual > max(1000., .6 * reference * span)):
                bad[a+1:b] = True
    return bad


def _position_outliers(t: np.ndarray, lon: np.ndarray, lat: np.ndarray, *, detect_bursts: bool = True) -> np.ndarray:
    """Flag invalid positions and reject short teleports before deriving kinematics."""
    outlier = ~_valid_position(lon, lat)
    indices = np.flatnonzero(~outlier)
    if detect_bursts:
        bursts = _teleport_bursts(t[indices], lon[indices], lat[indices])
        outlier[indices[bursts]] = True
        indices = indices[~bursts]
    for width in (1, 2):
        if len(indices) < width + 2:
            break
        time, x, y = t[indices], lon[indices], lat[indices]
        step_time = np.diff(time)
        distance = _distance_m(x[:-1], y[:-1], x[1:], y[1:])
        speed = distance / step_time
        bad_step = speed > _MAX_GROUND_SPEED
        if not bad_step.any():
            break
        starts = np.flatnonzero(bad_step[:-width] & bad_step[width:])
        ends = starts + width + 1
        bypass = _distance_m(x[starts], y[starts], x[ends], y[ends]) / (time[ends] - time[starts])
        rejected = np.zeros(len(indices), dtype=bool)
        plausible = bypass <= _MAX_GROUND_SPEED
        starts = starts[plausible] + 1
        if np.any(np.diff(starts) <= width):
            # Overlapping bypasses can both look plausible if two bad fixes
            # share an offset. Preserve the supporting fixes of the best runs.
            stable = np.r_[True, ~bad_step, True]
            support = stable[starts - 1].astype(int) + stable[starts + width + 1]
            for a in starts[np.lexsort((bypass[plausible], -support))]:
                if not rejected[a-1:a+width+1].any():
                    rejected[a:a+width] = True
        else:
            for offset in range(width):
                rejected[starts + offset] = True
        for boundary, jump, stable in ((slice(0, width), width - 1, width),
                                       (slice(-width, None), len(indices) - width - 1, len(indices) - width - 2)):
            if (bad_step[jump] and not bad_step[stable] and
                    distance[jump] > max(1000., 4. * speed[stable] * step_time[jump]) and
                    not rejected[stable:stable + 2].any()):
                rejected[boundary] = True
        outlier[indices[rejected]] = True
        indices = indices[~rejected]
    return outlier


def _time_jump_outliers(time, lon, lat, alt, spd, pos_outlier):
    """Reject detached CSV blocks only when motion contradicts the clock gap.

    Orient the main run inwards from each gap. A genuine continuation lies
    *outside* that tangent, at a distance compatible with elapsed flight.
    """
    rejected = np.zeros(len(time), bool)
    ix = np.flatnonzero(~pos_outlier)
    if ix.size < 6:
        return rejected
    dt = np.diff(time[ix])
    if dt.max() <= 120.:
        return rejected
    cadence = float(np.median(dt))
    cuts = np.flatnonzero(dt > max(120., 10.*cadence))
    if not cuts.size:
        return rejected
    groups = np.split(ix, cuts + 1)
    center = max(range(len(groups)), key=lambda k: len(groups[k]))
    main = groups[center]
    if len(main) < .45 * len(ix):
        return rejected
    main_max_dt = float(np.diff(time[main]).max()) if len(main) > 1 else 0.0
    for k, sub in enumerate(groups):
        if k == center or len(sub) > 25 or len(sub) >= .30 * len(ix):
            continue
        sub_dur = float(time[sub[-1]] - time[sub[0]])
        if sub_dur > 200.:
            continue
        sub_spd = spd[sub][np.isfinite(spd[sub])]
        sub_alt = alt[sub][np.isfinite(alt[sub])]
        if sub_spd.size and float(np.median(sub_spd)) < 3. and (not sub_alt.size or float(np.max(sub_alt)) <= 80.):
            continue
        side = -1 if k < center else 1
        run = main if side < 0 else main[::-1]
        a, b = run[0], sub[0 if side > 0 else -1]
        gap = abs(time[b] - time[a])
        if gap > 1800.:
            continue
        has_hole = main_max_dt >= max(2.5*cadence, .5*sub_dur)
        dist = _distance_m(lon[a], lat[a], lon[b], lat[b])
        adjacent = sub[::-1] if side < 0 else sub
        local = np.concatenate((run[:5], adjacent[:5]))
        speeds = spd[local]
        speeds = speeds[(speeds >= 0.) & (speeds <= _SPD_LIMITS[1])]
        j = run[min(3, len(run)-1)]
        tangent_speed = _distance_m(lon[a], lat[a], lon[j], lat[j]) / abs(time[j]-time[a])
        speed = float(np.median(speeds)) if speeds.size else tangent_speed
        # Inward tangent versus displacement towards the detached block.
        scale = np.cos(np.deg2rad(lat[a]))
        u, v = ((lon[[j, b]] - lon[a] + 180.) % 360. - 180.) * scale
        w, z = lat[[j, b]] - lat[a]
        cosine = (u*v + w*z) / max(1e-18, np.hypot(u,w)*np.hypot(v,z))
        expected = speed * gap
        implied = dist / gap
        fast = implied > 3.*max(speed, tangent_speed, 30.)
        slow = implied < .15*speed and dist > 250.
        # A forward, speed-consistent flight can revisit earlier terrain.
        forward = cosine < -.5 and not fast
        if forward and (.35*speed <= implied <= 2.*max(speed, tangent_speed, 1.)
                        or (tangent_speed > 0. and .65*tangent_speed <= implied <= 1.5*tangent_speed)):
            continue
        interior = run[2:]
        ends = sub[[0,-1], None]
        near = _distance_m(lon[ends], lat[ends], lon[interior], lat[interior]).min(axis=1)
        boundary = _distance_m(lon[ends], lat[ends], lon[a], lat[a])
        overlap = np.any((near < .35*boundary) & (boundary > 50.))
        compressed = gap > 180. and expected > 3.*dist and near.min() < max(2500., 25.*speed)
        jump = abs(alt[b] - alt[a])
        vertical = (jump > max(400., 15.*cadence)
                    and (min(alt[a], alt[b]) <= 60. or np.any(abs(alt[interior]-alt[b]) < .25*jump)))
        backwards = cosine > .25 and dist > 50.
        backwards_corroborated = backwards and (
            near.min() < max(2000., 20.*speed)
            or implied < .35*speed
            or implied > 1.8*max(speed, tangent_speed, 30.)
        )
        edge_shifted = gap >= 400. and dist < max(2000., 2.5*speed*cadence)
        if slow and side > 0:
            # A returning flight can have a short chord despite a long path.
            # Keep the interior-hole checks for timestamp-shifted blocks.
            dx = ((np.diff(lon[main]) + 180.) % 360. - 180.) * scale
            dy = np.diff(lat[main])
            headings = np.unwrap(np.arctan2(dy, dx))
            turning = np.abs(np.diff(headings)).sum() >= np.deg2rad(120.)
            consistent = False
            if len(sub) >= 2 and sub_spd.size:
                pre = spd[run[:5]]
                pre = pre[np.isfinite(pre) & (pre > 0.)]
                reference = float(np.median(pre)) if pre.size else tangent_speed
                ground = _distance_m(lon[sub[:-1]], lat[sub[:-1]], lon[sub[1:]], lat[sub[1:]]) / np.diff(time[sub])
                consistent = reference > 0. and all(.5*reference <= v <= 2.*reference
                                                     for v in (np.median(sub_spd), np.median(ground)))
            if turning or consistent:
                slow = False
                edge_shifted = False
        if has_hole:
            is_outlier = (fast or overlap or backwards_corroborated or slow
                          or (compressed and speed > 2.)
                          or (vertical and (implied < .35*speed or cosine >= 0.)))
        else:
            is_outlier = fast or slow or edge_shifted
        if is_outlier:
            rejected[sub] = True
    return rejected


def _measurement_outliers(
    t: np.ndarray, values: np.ndarray, lo: float, hi: float, jump: float, rate: float,
    *, require_interior_rate: bool,
) -> np.ndarray:
    """Apply a nine-fix Hampel test to short excursions with a corroborated baseline."""
    outlier = (values < lo) | (values > hi)
    indices = np.flatnonzero(np.isfinite(values) & ~outlier)
    n = len(indices)
    if n < 3:
        return outlier
    v = values[indices]
    step = np.diff(v)
    rate_hit = np.abs(step) > rate * np.diff(t[indices])
    large = np.abs(step) > jump
    if not large.any():
        return outlier
    interior = np.zeros(n, dtype=bool)
    for width in (1, 2):
        if n < width + 2:
            break
        starts = np.flatnonzero(large[:-width] & large[width:])
        if require_interior_rate:
            starts = starts[rate_hit[starts] | rate_hit[starts + width]]
        group = starts[:, None] + 1 + np.arange(width)
        before, after = v[starts], v[starts + width + 1]
        separation = np.minimum(np.abs(v[group] - before[:, None]),
                                np.abs(v[group] - after[:, None])).min(axis=1)
        returned = (separation > jump) & (np.abs(before - after) <= .30 * separation)
        interior[group[returned]] = True
    suspect = interior.copy()
    for width in (1, 2):
        if n < width + 2:
            break
        for group, edge, near, support in ((np.arange(width), width - 1, width, width + 1),
                                            (np.arange(n - width, n), n - width - 1, n - width - 1, n - width - 2)):
            if not (large[edge] and rate_hit[edge]) or interior[near] or interior[support]:
                continue
            excursions = np.abs(v[group] - v[near])
            if excursions.min() > jump and abs(v[near] - v[support]) <= .30 * excursions.min():
                suspect[group] = True
    candidates = np.flatnonzero(suspect)
    if candidates.size:
        width = min(9, n)
        left = (candidates - width // 2).clip(0, n - width)
        window = v[left[:, None] + np.arange(width)]
        if n <= 4 and np.count_nonzero(~suspect) >= 2:
            window = np.broadcast_to(v[~suspect], (len(candidates), np.count_nonzero(~suspect)))
        med = np.median(window, axis=1)
        mad = np.median(np.abs(window - med[:, None]), axis=1)
        flagged = np.abs(v[candidates] - med) > np.maximum(jump, 6. * mad)
        outlier[indices[candidates[flagged]]] = True
    return outlier


def _moving_zero_outliers(spd: np.ndarray, good_pos: np.ndarray, ground_speed: np.ndarray,
                          spd_outlier: np.ndarray) -> np.ndarray:
    """Detect dropouts when two usable motion legs corroborate movement at the fix."""
    outlier = np.zeros(spd.size, dtype=bool)
    if good_pos.size < 3:
        return outlier
    step = ground_speed[good_pos[1:]]
    local = np.minimum(step[:-1], step[1:])
    local = np.r_[local[0], local, local[-1]]
    candidates = (spd[good_pos] >= _SPD_LIMITS[0]) & (spd[good_pos] <= .5)
    outlier[good_pos[candidates & (local > 12.)]] = True
    borderline = good_pos[candidates & (local > 10.) & (local <= 12.)]
    if borderline.size:
        width = min(9, spd.size)
        left = (borderline - width // 2).clip(0, spd.size - width)
        neighbors = left[:, None] + np.arange(width)
        usable = np.isfinite(spd[neighbors]) & ~spd_outlier[neighbors] & (neighbors != borderline[:, None])
        has_neighbor = usable.any(axis=1)
        if has_neighbor.any():
            med = np.nanmedian(np.where(usable[has_neighbor], spd[neighbors[has_neighbor]], np.nan), axis=1)
            outlier[borderline[has_neighbor]] = med > 15.
    return outlier


def _rates(t: np.ndarray, values: np.ndarray, valid: np.ndarray, *, angular: bool = False) -> np.ndarray:
    """Differentiate successive valid readings at their true elapsed times."""
    result = np.full_like(t, np.nan)
    indices = np.flatnonzero(valid)
    delta = np.diff(values[indices])
    if angular:
        delta = (delta + 180.0) % 360.0 - 180.0
    result[indices[1:]] = delta / np.diff(t[indices])
    return result


def _ground_fixes(
    alt: np.ndarray, spd: np.ndarray, spd_valid: np.ndarray, usable: np.ndarray, *, allow_elevated: bool = False,
) -> tuple[np.ndarray, float]:
    """Identify observed low, slow fixes and return the altitude ceiling used."""
    ground_alt = float(np.min(alt[usable])) if usable.any() else float("inf")
    if ground_alt <= 60.0:
        ceiling = max(0.0, ground_alt) + 25.0
        slow = np.where(spd_valid, spd <= 55.0, alt <= 30.0)
        return usable & (alt <= ceiling) & slow, ceiling
    ceiling = ground_alt + 20.0
    return usable & allow_elevated & (alt <= ceiling) & spd_valid & (spd <= 55.0), ceiling


def _airport_anchors(
    t: np.ndarray, lon: np.ndarray, lat: np.ndarray, alt: np.ndarray, spd: np.ndarray,
    pos_valid: np.ndarray, alt_valid: np.ndarray, spd_valid: np.ndarray,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, bool]:
    """Anchor confirmed surface fixes on their respective sides of airborne flight."""
    usable = pos_valid & alt_valid
    ground, ceiling = _ground_fixes(alt, spd, spd_valid, usable)
    surface = np.flatnonzero(ground)
    if not surface.size:
        return None, None, False
    fixes = np.flatnonzero(usable)
    airborne = alt[fixes] > ceiling + 120.0
    # Consecutive high fixes must corroborate the crossing, even at sparse ADS-B cadence.
    legs = np.flatnonzero(airborne[:-1] & airborne[1:])
    first, last = surface[0], surface[-1]
    if legs.size:
        has_departure = t[first] < t[fixes[legs[0]]]
        has_arrival = t[last] > t[fixes[legs[-1] + 1]]
    else:
        # Preserve two observed surface endpoints of a short, otherwise rejected trace.
        surface_endpoints = np.array_equal(surface, [0, t.size - 1])
        has_departure = has_arrival = (
            surface_endpoints and t.size > 2 and t[-1] - t[0] <= 15.0 and not pos_valid[1:-1].any()
        )
    takeoff = (float(lon[first]), float(lat[first])) if has_departure else None
    landing = (float(lon[last]), float(lat[last])) if has_arrival else None
    same_airport = takeoff is not None and landing is not None and bool(_distance_m(*takeoff, *landing) < 8000.0)
    return takeoff, landing, same_airport


def _clean_observations(
    track_id: str, observations: np.ndarray, start_epoch: float | None, *, detect_bursts: bool = True,
) -> CleanTrack:
    """Build the quality masks, local coordinates, and derivative arrays."""
    time, lon, lat, alt, spd, hdg = _sort_and_merge(observations).T
    inferred = start_epoch is None
    if inferred:
        start_epoch = float(time[0]) if len(time) else np.nan
        time = time - start_epoch

    pos_outlier = _position_outliers(time, lon, lat, detect_bursts=detect_bursts)
    usable = np.flatnonzero(~pos_outlier)
    excursion = _adaptive_excursions(time[usable], lon[usable], lat[usable], spd[usable])
    pos_outlier[usable[excursion]] = True
    if inferred:
        shifted = _time_jump_outliers(time, lon, lat, alt, spd, pos_outlier)
        pos_outlier |= shifted
    indices = np.flatnonzero(~pos_outlier)
    bad_finite = pos_outlier & np.isfinite(lon) & np.isfinite(lat)
    if inferred and indices.size and indices[0] and (shifted[:indices[0]].any() or bad_finite[:indices[0]].any()):
        shift = time[indices[0]]
        start_epoch += float(shift)
        time = time - shift

    # Keep raw readings available for audit without letting a detached block
    # supply the neighbors used to judge valid measurements at either edge.
    heights, speeds = alt, spd
    if inferred and shifted.any():
        heights = np.where(shifted, np.nan, alt)
        speeds = np.where(shifted, np.nan, spd)
    alt_outlier = _measurement_outliers(time, heights, *_ALT_LIMITS, jump=450., rate=120., require_interior_rate=True)
    spd_outlier = _measurement_outliers(time, speeds, *_SPD_LIMITS, jump=50., rate=18., require_interior_rate=False)
    spd_outlier &= (spd > .5) | (spd < _SPD_LIMITS[0])
    hdg_valid = (hdg >= _HDG_LIMITS[0]) & (hdg <= _HDG_LIMITS[1])

    x, y, dt, dist, ground_speed, derived_hdg = np.full((6, len(time)), np.nan)
    if len(indices):
        origin = indices[0]
        lon_rad = np.unwrap(np.deg2rad(lon[indices]))
        x[indices] = _EARTH_RADIUS_M * np.cos(np.deg2rad(lat[origin])) * (lon_rad - lon_rad[0])
        y[indices] = _EARTH_RADIUS_M * np.deg2rad(lat[indices] - lat[origin])
        end = indices[1:]
        dx, dy = np.diff(x[indices]), np.diff(y[indices])
        dt[end] = np.diff(time[indices])
        dist[end] = np.hypot(dx, dy)
        ground_speed[end] = dist[end] / dt[end]
        moving = dist[end] > 0.0
        derived_hdg[end[moving]] = np.rad2deg(np.arctan2(dx[moving], dy[moving])) % 360.0

    spd_outlier |= _moving_zero_outliers(speeds, indices, ground_speed, spd_outlier)
    alt_valid = np.isfinite(alt) & ~alt_outlier
    spd_valid = np.isfinite(spd) & ~spd_outlier
    if inferred:
        alt_valid &= ~pos_outlier
        spd_valid &= ~pos_outlier
        hdg_valid &= ~pos_outlier
    climb_rate = _rates(time, alt, alt_valid)
    acceleration = _rates(time, spd, spd_valid)
    if np.count_nonzero(hdg_valid) >= 2:
        turn_rate = _rates(time, hdg, hdg_valid, angular=True)
    else:
        turn_rate = _rates(time, derived_hdg, np.isfinite(derived_hdg), angular=True)
    takeoff, landing, same_airport = _airport_anchors(time, lon, lat, alt, spd, ~pos_outlier, alt_valid, spd_valid)
    return CleanTrack(
        track_id=track_id, start_epoch=start_epoch, rel_t=time, lon=lon, lat=lat, alt=alt, spd=spd, hdg=hdg,
        alt_valid=alt_valid, spd_valid=spd_valid, hdg_valid=hdg_valid,
        alt_raw_valid=np.isfinite(alt), spd_raw_valid=np.isfinite(spd),
        pos_outlier=pos_outlier, alt_outlier=alt_outlier, spd_outlier=spd_outlier,
        x_m=x, y_m=y, dt=dt, step_dist_m=dist, ground_speed_ms=ground_speed, derived_hdg_deg=derived_hdg,
        climb_rate_ms=climb_rate, accel_ms2=acceleration, turn_rate_dps=turn_rate,
        takeoff_anchor=takeoff, landing_anchor=landing, same_airport=same_airport,
    )


def clean_track_from_json(track_obj: dict) -> CleanTrack:
    """Clean B01 Task 1 fixes relative to the declared UTC start time."""
    track_obj = track_obj.get("航迹数据", track_obj)
    fields = ("时间戳", "经度", "纬度", "高度", "速度", "航向角")
    observations = np.asarray(
        [tuple(point.get(field) for field in fields) for point in track_obj["点位序列"]], dtype=np.float64,
    ).reshape(-1, len(fields))
    return _clean_observations(track_obj["航迹编号"], observations, parse_iso_utc(track_obj["起始时间"]))


def clean_track_from_arrays(
    track_id: str, ts_epoch: np.ndarray, lon: np.ndarray, lat: np.ndarray, alt: np.ndarray, spd: np.ndarray,
) -> CleanTrack:
    """Clean Task 2 CSV columns, using the first usable timestamp as the origin."""
    timestamps = np.asarray(ts_epoch, dtype=np.float64)
    if any(np.shape(column) != timestamps.shape for column in (lon, lat, alt, spd)) or timestamps.ndim != 1:
        raise ValueError("Track columns must be one-dimensional with equal lengths")
    observations = np.column_stack((timestamps, lon, lat, alt, spd, np.full_like(timestamps, np.nan))).astype(
        np.float64, copy=False,
    )
    return _clean_observations(track_id, observations, start_epoch=None, detect_bursts=False)
