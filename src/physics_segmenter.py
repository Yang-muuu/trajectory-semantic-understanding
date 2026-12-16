"""Deterministic evidence on native, usable fixes. Times are in seconds, distances in metres.

Independent intervals can overlap across heads and scales. No synthetic readings
enter a change point, and long coverage gaps delimit independent observations.
"""

import numpy as np

if __package__:
    from .track_cleaner import CleanTrack
else:
    from track_cleaner import CleanTrack


def _segment(label, start, end, confidence, fraction=1.):
    return dict(label=label, start_rel_t=float(start), end_rel_t=float(end),
                duration_s=float(end-start), confidence=confidence, source="physics",
                observed_fraction=float(fraction), observed_confidence=float(confidence*fraction))


def _runs(mask):
    """Pairs of inclusive endpoints of runs of true edges between successive fixes."""
    edges = np.empty(mask.size + 2, bool)
    edges[0] = edges[-1] = False
    edges[1:-1] = mask
    return np.flatnonzero(edges[1:] != edges[:-1]).reshape(-1, 2)


def _blocks(t, cadence, *, scalar=False):
    limit = max(35., 3.*cadence) if scalar else max(120., 10.*cadence)
    dt = np.diff(t)
    split = (dt > limit) | (dt >= 450.)
    if scalar:
        # Either side may start a new sampling regime. Never let the
        # interval under test determine its own local cadence.
        for i in np.flatnonzero((dt > 35.) & (dt < 450.)):
            left, right = dt[max(0, i-3):i], dt[i+1:i+4]
            local = max((np.median(side) for side in (left, right) if side.size), default=cadence)
            split[i] = dt[i] > max(35., 3.*local) and (dt[i] > limit or dt[i] >= 120.)
    cuts = np.flatnonzero(split)
    start = 0
    for stop in cuts:
        if stop > start:
            yield slice(start, stop+1)
        start = stop+1
    if len(t) > start+1:
        yield slice(start, len(t))


def _scalar(t, y, ix, cadence, altitude, out):
    """Extract level runs, then inspect the excursions *between* their endpoints.

    A staircase requires two supported changes separated by a real shelf.
    Extrema use a vertical deadband so jitter cannot count as reversals.
    """
    level, up, down, stairs_up, stairs_down, wave = (
        ("巡航保持", "爬升", "下降", "阶梯型上升", "阶梯型下降", "高度周期波动")
        if altitude else ("速度保持", "加速", "减速", "阶梯型加速", "阶梯型减速", "速度周期波动"))
    amplitude, step, ramp, rate = (40., 30., 120., .35) if altitude else (4., 3., 8., .055)
    shelf = max(15., 2*cadence)

    def emit(label, a, b, score):
        fraction = (b-a+1) / (ix[b]-ix[a]+1)
        out.append(_segment(label, t[a], t[b], score, fraction))

    if t[-1]-t[0] < 15.:
        return
    if np.ptp(y) < step:
        if t[-1]-t[0] >= shelf:
            emit(level, 0, len(t)-1, .91)
        return
    dt, dy = np.diff(t), np.diff(y)
    error = (dy[:-1]*dt[1:] - dy[1:]*dt[:-1]) / (dt[:-1]+dt[1:])
    noise = 1.4826*np.median(abs(error)) if error.size >= 3 else 0.
    if noise and np.count_nonzero(dy) < len(dy)/2:
        # Sparse exact shelves can dominate even the residual MAD on short traces.
        noise = 0.
    amplitude = max(amplitude, 4.*noise)
    step = max(step, 3.*noise)
    # For noisy channels compare short chords too. A large one-fix step
    # must still break a shelf even when surrounded by many level samples.
    flat = abs(dy) <= np.maximum(rate*dt, 2.5*noise)
    if noise > rate*cadence and len(y) >= 7:
        width = min(5, max(2, int(15./cadence)))
        a = np.maximum(np.arange(len(dy))-width//2, 0)
        b = np.minimum(a+width, len(y)-1)
        flat &= abs(y[b]-y[a]) <= np.maximum(rate*(t[b]-t[a]), 3.*noise)
    runs = _runs(flat)
    runs = runs[t[runs[:,1]]-t[runs[:,0]] >= shelf]
    # Find significant turning points, retaining the most extreme reading
    # in each direction. Only visit sign changes, never all native fixes.
    # A single noisy extremum on a shelf is not a direction reversal.
    # Median-of-three selects an observed value, only for counting turns.
    extrema = y
    if noise > .1*amplitude:
        extrema = y.copy()
        low = np.minimum(y[:-2], y[2:])
        high = np.maximum(y[:-2], y[2:])
        extrema[1:-1] = np.clip(y[1:-1], low, high)
    slope = dy if extrema is y else np.diff(extrema)
    moving = np.flatnonzero(slope)
    turns = moving[1:][slope[moving[1:]] * slope[moving[:-1]] < 0]
    pivots = [0]
    if len(turns) and np.ptp(y) >= amplitude:
        for j in (*turns, len(y)-1):
            last = pivots[-1]
            change = extrema[j]-extrema[last]
            if len(pivots) > 1 and change*(extrema[last]-extrema[pivots[-2]]) >= 0:
                pivots[-1] = j
            elif abs(change) >= amplitude:
                pivots.append(j)
    if len(pivots) >= 5:
        legs = np.diff(extrema[pivots])
        pos_legs = legs[legs > 0]
        neg_legs = -legs[legs < 0]
        total_swing = float(np.abs(legs).sum())
        net_change = abs(float(extrema[pivots[-1]] - extrema[pivots[0]]))
        span_t = max(1., float(t[pivots[-1]] - t[pivots[0]]))
        long_shelves = sum(float(t[b] - t[a]) for a, b in runs if t[b] - t[a] >= 300.)
        if (len(pos_legs) >= 2 and len(neg_legs) >= 2
                and long_shelves < .25 * span_t
                and min(float(pos_legs.max()), float(neg_legs.max())) >= .35 * max(float(pos_legs.max()), float(neg_legs.max()))
                and net_change <= .65 * total_swing):
            emit(wave, pivots[0], pivots[-1], .9)

    # Split excursions at both ends of a sustained shelf and at a single
    # reversal. Zero-length intervals at track boundaries are ignored.
    cuts = sorted({0, len(t)-1, *runs.ravel(), *pivots[1:-1]})
    plateaus = {int(a): int(b) for a, b in runs}
    active = []
    levels = []
    for a, b in zip(cuts, cuts[1:]):
        delta = y[b]-y[a]
        if plateaus.get(a) == b and abs(delta) < max(step, rate*(t[b]-t[a])*0.5, 4*noise):
            levels.append((a, b, .89))
        elif abs(delta) >= step:
            active.append((a, b, delta))
        elif t[b]-t[a] >= shelf:
            levels.append((a, b, .81))
    k = 0
    while k < len(active):
        a, b, delta = active[k]
        j = k+1
        while j < len(active):
            left, right, change = active[j]
            if change*delta <= 0 or plateaus.get(b) != left or (t[left] - t[b]) > 300.:
                break
            b = right
            j += 1
        if j > k+1:
            emit(stairs_up if delta > 0 else stairs_down, a, b, .94)
        elif t[b]-t[a] >= 15. and abs(delta) >= .5*ramp:
            emit(up if delta > 0 else down, a, b, .92 if abs(delta) >= ramp else .8)
        k = j

    # Keep the full span, including short interruptions, as each shelf grows.
    if levels:
        start, end, score = levels[0]
        low, high = y[start:end+1].min(), y[start:end+1].max()
        for a, b, confidence in levels[1:]:
            if t[a]-t[end] <= 45.:
                extra = y[end+1:b+1]
                lo, hi = min(low, extra.min()), max(high, extra.max())
                if hi-lo <= max(step, rate*(t[b]-t[start])*.5, 4.*noise):
                    end, score, low, high = b, min(score, confidence), lo, hi
                    continue
            emit(level, start, end, score)
            start, end, score = a, b, confidence
            low, high = y[a:b+1].min(), y[a:b+1].max()
        emit(level, start, end, score)


def _bridge_staircases_across_holes(track, head, block_slices, out):
    """Join supported scalar steps across one moderate gap on the original clock."""
    if head == "alt":
        values, minimum, step, rate = track.alt, 160., 40., .35
        up, down = "阶梯型上升", "阶梯型下降"
    else:
        values, minimum, step, rate = track.spd, 12., 3., .055
        up, down = "阶梯型加速", "阶梯型减速"
    times = track.rel_t
    for left, right in zip(block_slices, block_slices[1:]):
        gap = times[right[0]] - times[left[-1]]
        if not 0. < gap <= 240.:
            continue
        left = left[times[left].searchsorted(times[left[-1]]-300.):]
        right = right[:times[right].searchsorted(times[right[0]]+300., side="right")]
        jump = values[right[0]] - values[left[-1]]
        # Select the nearest extrema on either side, excluding outer holds
        # and any opposite-direction approach to or recovery from the steps.
        for sign, label in ((1., up), (-1., down)):
            if sign*jump < 0.:
                continue
            a = len(left)-1 - np.argmin(sign*values[left[::-1]])
            b = np.argmax(sign*values[right])
            ix = np.concatenate((left[a:], right[:b+1]))
            t, y = times[ix], sign*values[ix]
            duration, delta = t[-1]-t[0], y[-1]-y[0]
            if duration < 30. or delta < minimum:
                continue
            dy = np.diff(y)
            if abs(dy).sum() > 1.25*delta:
                continue
            edge = len(left)-a-1
            flat = abs(dy) <= rate*np.diff(t)
            flat[edge] = False  # A missing interval cannot establish a shelf.
            shelves = _runs(flat)
            # If both sides are at the same level, the whole intervening
            # cruise counts toward the cap, including the missing interval.
            if abs(jump) < step:
                moving = np.flatnonzero(~flat)
                before = moving[moving < edge]
                after = moving[moving > edge]
                if before.size and after.size and t[after[0]]-t[before[-1]+1] > 300.:
                    continue
            shelf = any(15. <= t[j]-t[i] <= 300. and y[i]-y[0] >= step and y[-1]-y[j] >= step
                        for i, j in shelves)
            left_dt, right_dt = max(1., float(t[edge]-t[0])), max(1., float(t[-1]-t[edge+1]))
            left_rate = (y[edge]-y[0]) / left_dt
            right_rate = (y[-1]-y[edge+1]) / right_dt
            gap_rate = (sign*jump) / max(1., float(gap))
            slope_flattened = (left_rate > 0. and right_rate > 0.
                               and gap_rate <= .72 * max(left_rate, right_rate))
            two_ramps = (sign*jump > 0. and y[edge]-y[0] >= step
                         and y[-1]-y[edge+1] >= step and slope_flattened)
            if not (shelf or two_ramps):
                continue
            if any(s["label"] == label and s["start_rel_t"] <= t[0] and s["end_rel_t"] >= t[-1]
                   for s in out):
                continue
            out.append(_segment(label, t[0], t[-1], .90, (duration-gap)/duration))


def classify_straight_vs_cruise(track: CleanTrack, start_t: float, end_t: float) -> str:
    """Reserve cruise for a leg with observed level altitude and stable speed."""
    lo, hi = track.rel_t.searchsorted([start_t, end_t])
    sl = slice(lo, hi + int(hi < len(track.rel_t) and track.rel_t[hi] == end_t))
    good = ~track.pos_outlier[sl]
    for values, valid, limit in ((track.alt, track.alt_valid, 120.), (track.spd, track.spd_valid, 8.)):
        v = values[sl][good & valid[sl]]
        if len(v) < 2 or np.ptp(v) >= limit:
            return "直线飞行"
    return "巡航"


def _phases(track, ix, out):
    """Detect ground regimes and sustained climbs or descents on paired observations."""
    if len(ix) < 2:
        return
    h, v, t = track.alt[ix], track.spd[ix], track.rel_t[ix]

    def emit(label, a, b, score):
        if b > a:
            out.append(_segment(label, t[a], t[b], score, (b-a+1)/(ix[b]-ix[a]+1)))

    ground = h <= 60.
    if ground.any():
        for label, mask in (("地面停放", ground & (v < 1.)), ("滑行", ground & (v >= 1.) & (v <= 25.))):
            for a, b in _runs(mask[:-1] & mask[1:]):
                emit(label, a, b, .94)
    if h.max() < 400. or len(h) < 3:
        return
    # Restrict initial climb to departure, ending at a sustained level,
    # the first peak, or the initial climb ceiling on through flights.
    airborne = np.flatnonzero(h >= 400.)
    first = airborne[0]
    if first and h[:first].min() <= 80.:
        a = int(np.argmin(h[:first]))
        roll = np.flatnonzero((h[a:first] > h[a]+8.) | (v[a:first] > 25.))
        if roll.size:
            a += max(0, roll[0]-1)
        stops = np.flatnonzero((h[first:] >= 3500.) | (h[first:] < 350.))
        b = first + stops[0] if len(stops) else len(h)-1
        b = first + np.argmax(h[first:b+1])
        if b > first:
            flat = abs(np.diff(h[first:b+1])) <= .35*np.diff(t[first:b+1])
            shelves = _runs(flat)
            long = shelves[t[first+shelves[:,1]]-t[first+shelves[:,0]] >= 40.]
            if len(long):
                b = first + long[0,0]
        gain = h[b]-h[a]
        if (gain >= 300. and t[b]-t[a] >= 15. and v[a] <= 100.
                and v[a:b+1].max() >= v[a]+3. and abs(np.diff(h[a:b+1])).sum() <= 1.5*gain):
            emit("起飞", a, b, .95)
    high = np.flatnonzero(h >= 700.)
    if not high.size or high[-1] == len(h)-1 or h[-1] > 450.:
        return
    # Walk back from final approach to the last peak, stopping at cruise.
    j = high[-1]
    breaks = np.flatnonzero((np.diff(h[:j+1]) > 15.) | (h[:j] >= 3500.))
    a = breaks[-1]+1 if len(breaks) else 0
    a = j - np.argmax(h[a:j+1][::-1])
    b = len(h)-1
    surface = np.flatnonzero(ground[j:] & (v[j:] <= 25.))
    if surface.size:
        b = j + surface[0]
    drop = h[a]-h[b]
    if (drop >= 400. and t[b]-t[a] >= 15. and (v[b] <= 100. or v[b] < v[a]-3.)
            and abs(np.diff(h[a:b+1])).sum() <= 1.5*drop):
        emit("进近", a, b, .93)


def _macro_reversals(t, x, y, speed):
    """Find straight runs on a smoothed clock grid and compare their shared corridors."""
    if len(t) < 12 or t[-1] - t[0] < 180.:
        return
    # Bound the distance covered by a smoothing bin at high speed.
    step = max(min(8., 1200./speed), float(np.median(np.diff(t))))
    grid = np.arange(t[0], t[-1], step)
    if len(grid) < 10:
        return
    # Average native positions in physical time bins before measuring path
    # length. Short back-and-forth GPS errors then contribute little length.
    edges = t.searchsorted(np.r_[grid, t[-1]+1.])
    count = np.diff(edges)
    keep = count > 0
    bins = np.flatnonzero(keep)
    def means(values):
        prefix = np.r_[0., values.cumsum()]
        return np.diff(prefix[edges])[keep] / count[keep]
    clock, px, py = map(means, (t, x, y))
    p = px + 1j*py
    path = np.r_[0., np.cumsum(abs(np.diff(p)))]
    # Select windows long enough to reject circular arcs and short enough
    # to retain the central portion of a fast straight leg.
    half = max(2, round(min(24., 2400./speed)/step))
    w = 2*half
    if len(p) <= w:
        return
    chord = abs(p[w:] - p[:-w])
    u, v = p[half:-half]-p[:-w], p[w:]-p[half:-half]
    straight = ((chord >= 1500.) & (chord >= .92*(path[w:]-path[:-w]))
                & ((u.conj()*v).real >= .94*abs(u)*abs(v)))
    legs = []
    for lo, stop in _runs(straight):
        hi = stop - 1 + w
        vector = p[hi] - p[lo]
        length = abs(vector)
        if length < 3000. or length < .92*(path[hi]-path[lo]):
            continue
        legs.append((lo, hi, vector/length, length))
    pairs = []
    for i, ((a, b, heading, d), (c, e, other, length)) in enumerate(zip(legs, legs[1:])):
        span = min(d, length)
        if (heading.conjugate()*other).real > -.94 or clock[c]-clock[b] > 300.:
            continue
        # Use the average axis so small heading errors do not translate
        # into a false lateral separation at the ends of long legs.
        axis = (heading-other)/abs(heading-other)
        offset = ((p[c]+p[e]-p[a]-p[b])*.5)*axis.conjugate()
        if abs(offset.real) > .5*(d+length) - .45*span or abs(offset.imag) > .85*span:
            continue
        pairs.append((i, a, e, offset.imag, span))
    for j, (i, a, e, offset, span) in enumerate(pairs):
        adjacent = [other for k, _, _, other, _ in pairs[max(0,j-1):j+2] if abs(k-i) == 1]
        # Same-sense turns return to the original line. Alternating turns
        # need clearly separated lanes to distinguish a patrolling pattern
        # from a shuttle retracing the same narrow corridor.
        oval = any(offset*other > 0. for other in adjacent)
        wide = abs(offset) >= np.clip(.09*span, 400., 1500.)
        if wide or (oval and abs(offset) >= 300.):
            label = "跑道巡逻"
        elif adjacent:
            label = "往返巡航"
        else:
            continue
        yield edges[bins[a]], edges[bins[e]+1]-1, label


def _planar(track, ix, cadence, out):
    """Evaluate overlapping windows together via prefix sums of turn and ENU moments."""
    t, x, y = track.rel_t[ix], track.x_m[ix], track.y_m[ix]
    duration = t[-1]-t[0]
    if duration < 30.:
        return
    dx, dy = np.diff(x), np.diff(y)
    length = np.hypot(dx, dy)
    total = length.sum()
    if total < 25.:
        return
    if duration <= 1800. and np.hypot(x[-1]-x[0], y[-1]-y[0]) >= .995*total:
        out.append(_segment(classify_straight_vs_cruise(track, t[0], t[-1]), t[0], t[-1], .92))
        return
    if len(t) < 4:
        return
    # Chords over several native points suppress high-frequency GPS jitter.
    stride = max(1, min(12, int(round(8./cadence))))
    i = np.arange(len(t))
    before, after = np.maximum(0, i-stride), np.minimum(len(t)-1, i+stride)
    u, v = x[after]-x[before], y[after]-y[before]
    turn = np.degrees(np.arctan2(u[:-1]*v[1:]-v[:-1]*u[1:], u[:-1]*u[1:]+v[:-1]*v[1:]))
    dt = np.diff(t)
    straight = abs(turn) < min(.14, .3*abs(turn).sum()/duration)*dt
    # The second angular harmonic measures alignment independent of direction.
    angle = np.arctan2(dy, dx)
    weight = length*straight
    data = np.column_stack((length, turn, abs(turn), weight, weight*np.cos(2*angle),
                            weight*np.sin(2*angle), x[1:], y[1:], x[1:]**2, y[1:]**2, x[1:]*y[1:]))
    sums = np.empty((len(t), data.shape[1]))
    sums[0] = 0.
    np.cumsum(data, axis=0, out=sums[1:])
    scales = [w for w in (120., 300., 600., 900., 1800.) if w < duration*.9]
    starts = [np.arange(t[0], t[-1]-w, max(w/5., cadence)) for w in scales]
    if duration <= 1800. or not scales:
        left = np.concatenate([*starts, [t[0]]])
        width = np.repeat([*scales, duration], [*(len(s) for s in starts), 1])
    else:
        left = np.concatenate(starts)
        width = np.repeat(scales, [len(s) for s in starts])
    a = t.searchsorted(left)
    b = np.minimum(t.searchsorted(t[a]+width), len(t)-1)
    if duration <= 1800. or not scales:
        b[-1] = len(t)-1
    distance, net, absolute, legs, cos2, sin2, sx, sy, xx, yy, xy = (sums[b]-sums[a]).T
    n = np.maximum(1, b-a)
    xx -= sx*sx/n
    yy -= sy*sy/n
    xy -= sx*sy/n
    gap = np.hypot(xx-yy, 2.*xy)
    aspect = np.sqrt(np.maximum(0., xx+yy-gap) / np.maximum(1., xx+yy+gap))
    coherence = abs(net)/np.maximum(absolute, 1.)
    cr = np.hypot(x[b]-x[a], y[b]-y[a])/np.maximum(distance, 1.)
    leg_fraction = legs/np.maximum(distance, 1.)
    parallel = np.hypot(cos2, sin2) >= .65*legs
    valid = (distance >= 25.) & (b-a >= 3)
    long = valid & (t[b]-t[a] >= 180.)
    loop = long & (cr < .75) & (absolute >= 180.)
    alternating = (absolute-abs(net))*.5
    shuttle = loop & (coherence < .4) & (leg_fraction >= .55) & (aspect < .35) & parallel & (alternating >= 145.)
    eight = (loop & (cr < .65) & (alternating >= 180.) & (coherence < .5)
             & (aspect > .12) & (absolute <= 3600.) & ~(parallel & (leg_fraction >= .55)))
    # Opposite signed totals alone are also produced by random wandering.
    # A real lobe has a sustained, largely unidirectional heading excursion.
    if eight.any():
        starts, stops = a[eight], b[eight]
        bounds = starts[:, None] + (stops-starts)[:, None]*np.arange(17)//16
        parts = sums[bounds, 1:3]
        arcs = parts[:, 3:] - parts[:, :-3]
        signed, amount = arcs.transpose(2, 0, 1)
        coherent = np.where(abs(signed) >= .80*amount, signed, 0.)
        smooth = abs(np.diff(parts[:, :, 0], axis=1)).sum(axis=1) >= .83*absolute[eight]
        eight[eight] = smooth & (coherent.max(axis=1) >= 105.) & (coherent.min(axis=1) <= -105.)
    race = loop & (absolute >= 240.) & (coherence >= .55) & (leg_fraction >= .25) & parallel
    orbit = loop & (absolute >= 270.) & (coherence >= .72) & (leg_fraction < .30) & (aspect >= .40) & ~race
    other = loop & ~(orbit | race | eight | shuttle)
    line = valid & (cr >= .9) & (absolute < 60.)
    # Unlike the edge moments, fix counts include both window endpoints.
    h, speed = track.alt[ix], track.spd[ix]
    hv, sv = track.alt_valid[ix], track.spd_valid[ix]
    ground_slow = ((hv & (h <= 120.) & (~sv | (speed <= 35.)))
                   | (~hv & sv & (speed <= 25.)))
    fixes = np.column_stack((~ground_slow, np.where(sv, speed, 0.), sv, hv & (h > 150.)))
    prefix = np.zeros((len(t)+1, 4))
    np.cumsum(fixes, axis=0, out=prefix[1:])
    airborne, speed_sum, count, high = (prefix[b+1]-prefix[a]).T
    edge_air = ~ground_slow[:-1] & ~ground_slow[1:]
    edge_prefix = np.zeros((len(t), 2))
    np.cumsum(np.column_stack((dt * edge_air, abs(turn) * edge_air)), axis=0, out=edge_prefix[1:])
    air_time, air_turn = (edge_prefix[b]-edge_prefix[a]).T
    flying = (
        (airborne/(b-a+1) >= .70)
        & (air_time >= .65 * np.maximum(t[b]-t[a], 1.))
        & (air_turn >= .70 * np.maximum(absolute, 1.))
        & ((count == 0) | (speed_sum > 25.*count) | (high > 0))
    )
    shuttle &= flying
    eight &= flying
    race &= flying
    orbit &= flying
    # Apply the same ground exclusion to the actual leg intervals. Keep
    # the angular detector for short, clean loops lacking enough chords.
    macro = []
    typical_speed = max(40., float(np.median(speed[sv])) if sv.any() else total/duration)
    for l, r, kind in _macro_reversals(t, x, y, typical_speed):
        if ((prefix[r+1, 0]-prefix[l, 0]) < .70*(r-l+1)
                or edge_prefix[r, 0]-edge_prefix[l, 0] < .65*(t[r]-t[l])):
            continue
        if macro and macro[-1][2] == kind and l <= macro[-1][1]:
            macro[-1] = (macro[-1][0], r, kind, macro[-1][3] + 1)
        else:
            macro.append((l, r, kind, 1))
    for l, r, kind, reversals in macro:
        if t[r]-t[l] < 180.:
            continue
        if kind == "跑道巡逻" and reversals < 2:
            # A wide U-turn alone cannot displace an orbit or figure eight.
            out.append(_segment(kind, t[l], t[r], .72))
            continue
        overlap = np.minimum(b, r) - np.maximum(a, l)
        covered = overlap >= .5*np.minimum(b-a, r-l)
        for mask in (race, shuttle, eight, orbit, other):
            mask[covered] = False
        out.append(_segment(kind, t[l], t[r], .91 if kind == "跑道巡逻" else .90))
    # Merge overlapping detections of the same kind, keeping independent
    # regimes separate. Do not label subwindows of a clean loop as complex.
    for mask, label, confidence in ((shuttle, "往返巡航", .9), (eight, "八字绕飞", .94),
                                     (race, "跑道巡逻", .91), (orbit, "盘旋绕飞", .91),
                                     (other, "其他复杂机动", .81), (line, "", .88)):
        if not mask.any():
            continue
        lo, hi = a[mask], b[mask]
        order = lo.argsort()
        lo, hi = lo[order], np.maximum.accumulate(hi[order])
        splits = np.flatnonzero(lo[1:] > hi[:-1])+1
        for l, r in zip(lo[np.r_[0, splits]], hi[np.r_[splits-1, len(hi)-1]]):
            if label:
                # Trim long pure-straight leading/trailing tails that belong to an adjacent straight stage.
                curved = np.flatnonzero(~straight[l:r])
                if curved.size:
                    first_c, last_c = int(l + curved[0]), int(l + curved[-1] + 1)
                    pad = 30. if label in ("盘旋绕飞", "八字绕飞") else 220.
                    if t[first_c] - t[l] > pad:
                        tail_dist = float(sums[first_c, 0] - sums[l, 0])
                        tail_turn = float(sums[first_c, 2] - sums[l, 2])
                        tail_cr = np.hypot(x[first_c]-x[l], y[first_c]-y[l]) / max(tail_dist, 1.)
                        if tail_cr >= .96 and tail_turn < 25.:
                            l = max(l, int(t.searchsorted(t[first_c] - min(pad, 30.))))
                    if t[r] - t[last_c] > pad:
                        tail_dist = float(sums[r, 0] - sums[last_c, 0])
                        tail_turn = float(sums[r, 2] - sums[last_c, 2])
                        tail_cr = np.hypot(x[r]-x[last_c], y[r]-y[last_c]) / max(tail_dist, 1.)
                        if tail_cr >= .96 and tail_turn < 25.:
                            r = min(r, int(t.searchsorted(t[last_c] + min(pad, 30.))))
                if r <= l or t[r] - t[l] < 120.:
                    continue
            if label == "其他复杂机动" and any(
                    s["start_rel_t"] <= t[l] and s["end_rel_t"] >= t[r]
                    for s in out if s["label"] in ("八字绕飞", "盘旋绕飞", "跑道巡逻", "往返巡航")):
                continue
            kind = label or classify_straight_vs_cruise(track, t[l], t[r])
            out.append(_segment(kind, t[l], t[r], confidence))


def analyze_track_physics(track: CleanTrack) -> dict:
    """Return independently supported intervals on the original relative clock."""
    result = {h + "_segments": [] for h in ("alt", "spd", "planar", "phase")}
    good = np.flatnonzero(~track.pos_outlier)
    if good.size < 2:
        return result
    t = track.rel_t[good]
    cadence = float(np.median(np.diff(t)))
    for sl in _blocks(t, cadence):
        ix = good[sl]
        paired = ix[track.alt_valid[ix] & track.spd_valid[ix]]
        if len(paired) and track.alt[paired].min() <= 450.:
            for span in _blocks(track.rel_t[paired], cadence, scalar=True):
                _phases(track, paired[span], result["phase_segments"])
        _planar(track, ix, cadence, result["planar_segments"])
    for head, values, valid in (("alt", track.alt, track.alt_valid), ("spd", track.spd, track.spd_valid)):
        observed = good[valid[good]]
        times = track.rel_t[observed]
        blocks = [observed[sl] for sl in _blocks(times, cadence, scalar=True)]
        out = result[head+"_segments"]
        for sub in blocks:
            _scalar(track.rel_t[sub], values[sub], sub, cadence, head == "alt", out)
        if len(blocks) > 1:
            _bridge_staircases_across_holes(track, head, blocks, out)
    result["planar_segments"].extend(s.copy() for s in result["phase_segments"])
    for intervals in result.values():
        intervals.sort(key=lambda s: s["start_rel_t"])
    return result
