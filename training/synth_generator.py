"""Generate reproducible synthetic B01 supervision and an independent-query benchmark.

Run from the project root with python training/synth_generator.py --seed 42.
The packed tensor file stores features (float16), four labels (uint8), uniform
grid endpoints (float64), and ragged offsets (int64), with no padded frames.
"""

import argparse
import json
import multiprocessing as mp
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT
sys.path.insert(0, str(PACKAGE / "src"))
from neural_segmenter import FEATURE_DIM, HEADS, extract_track_grid_features
from track_cleaner import clean_track_from_arrays, clean_track_from_json


@dataclass
class SyntheticTrack:
    """Corrupted raw fixes plus the independent continuous-time generating schedule."""

    track_id: str
    domain: str
    epoch: int
    observations: np.ndarray  # t, lon, lat, altitude, speed, heading
    edges: np.ndarray
    labels: np.ndarray  # one (alt, spd, planar, phase) row per interval

    def cleaned(self, with_heading=False):
        """Use the production CSV or Task 1 JSON cleaner, matching both course sources."""
        if with_heading:
            return clean_track_from_json(self.raw_json())
        t, lon, lat, alt, spd, _ = self.observations.T
        return clean_track_from_arrays(self.track_id, self.epoch+t, lon, lat, alt, spd)

    def grid_labels(self, grid):
        """Assign boundary samples to the next interval and the final sample to the last."""
        return self.labels[self.edges[1:-1].searchsorted(grid, side="right")]

    def raw_json(self):
        """Serialize a Task 1 track, encoding missing measurements as JSON null."""
        fields = ("时间戳", "经度", "纬度", "高度", "速度", "航向角")
        data = self.observations.round(7).astype(object)
        data[~np.isfinite(self.observations)] = None
        return {"航迹编号": self.track_id, "起始时间": datetime.fromtimestamp(self.epoch, UTC).isoformat(),
                "点位序列": [dict(zip(fields, row)) for row in data.tolist()]}


PARK, TAXI, TAKEOFF, CLIMB, CRUISE, DESCENT, APPROACH, LAND = range(8)
LINE, SHUTTLE, ORBIT, FIGURE_EIGHT, RACETRACK, PARKED, GROUND, DEPART, ARRIVE, COMPLEX = range(10)
AIR_PATTERNS = (LINE, SHUTTLE, ORBIT, FIGURE_EIGHT, RACETRACK, COMPLEX)
AIR_PROBABILITIES = (.39, .13, .16, .11, .12, .09)
CACHE_NAME = "train_val_tensors_v5.pt"
DATA_VERSION = 5  # v5 fixes cleaning start_epoch clock-offset alignment on labels (distributed v9 weights trained on pre-fix v4)
DEFAULT_N_TRAIN, DEFAULT_N_VAL = 36_000, 3_000


@dataclass(frozen=True)
class _Leg:
    """One continuous physical phase and planar maneuver in the flight schedule."""

    phase: int
    planar: int
    seconds: float
    hold: bool = False


def _schedule(rng, adsb):
    """Draw a simulator sortie or a transport lifecycle and its observation window."""
    if not adsb:
        if rng.random() < .26:
            phase = int(rng.choice([PARK, TAXI, TAKEOFF, APPROACH, LAND], p=[.10, .25, .23, .34, .08]))
            planar = {PARK: PARKED, TAXI: GROUND, TAKEOFF: DEPART, APPROACH: ARRIVE, LAND: ARRIVE}[phase]
            durations = {PARK: (80., 180.), TAXI: (60., 240.), TAKEOFF: (80., 240.),
                         APPROACH: (90., 240.), LAND: (80., 150.)}
            duration = rng.uniform(*durations[phase])
            if phase == APPROACH and rng.random() < .70:
                descent = rng.uniform(140., 280.)
                hold = rng.uniform(120., 780.)
                return [_Leg(phase, planar, descent), _Leg(phase, planar, hold, True)], 0., descent + hold
            return [_Leg(phase, planar, duration)], 0., duration
        duration = float(np.clip(rng.lognormal(np.log(1100.), .75), 100., 3600.))
        if duration >= 450. and rng.random() < .35:
            # Multi-stage straight flights with opposing or edge ramps (e.g. decel->accel, climb->cruise->descent).
            count = int(rng.choice([2, 3]))
            if count == 3 and rng.random() < .45:
                edge = rng.uniform(.08, .22)
                tail = rng.uniform(.08, .22)
                fractions = np.array([edge, 1. - edge - tail, tail])
            else:
                fractions = .35 / count + .65 * rng.dirichlet(np.full(count, 1.8))
            plans = np.full(count, LINE, dtype=int)
        else:
            count = int(rng.integers(1, min(4, max(1, int(duration // 170.))) + 1))
            fractions = .55 / count + .45 * rng.dirichlet(np.full(count, 1.5))
            plans = rng.choice(AIR_PATTERNS, count, p=AIR_PROBABILITIES)
        legs = [_Leg(CRUISE, int(planar), float(seconds)) for planar, seconds in zip(plans, duration * fractions)]
        return legs, 0., duration

    duration = rng.uniform(3200., 16000.)
    departure = [_Leg(PARK, PARKED, rng.uniform(65., 155.)), _Leg(TAXI, GROUND, rng.uniform(65., 180.)),
                 _Leg(TAKEOFF, DEPART, rng.uniform(60., 115.)), _Leg(CLIMB, LINE, rng.uniform(530., 950.))]
    arrival = [_Leg(DESCENT, LINE, rng.uniform(540., 950.)), _Leg(APPROACH, ARRIVE, rng.uniform(105., 235.)),
               _Leg(LAND, ARRIVE, rng.uniform(60., 110.)), _Leg(TAXI, GROUND, rng.uniform(65., 185.)),
               _Leg(PARK, PARKED, rng.uniform(65., 150.))]
    cruise = duration - sum(leg.seconds for leg in [*departure, *arrival])
    if cruise >= 900. and rng.random() < .53:
        count = 2 if cruise >= 1420. and rng.random() < .55 else 1
        patterns = rng.choice([RACETRACK, ORBIT, FIGURE_EIGHT, COMPLEX], size=count,
                              replace=False, p=[.31, .29, .25, .15])
        maneuvers = []
        remaining = cruise
        for i, pattern in enumerate(patterns):
            reserve = 220. + 600. * (count - i - 1)
            seconds = rng.uniform(600., min(2400., remaining - reserve))
            maneuvers.append(_Leg(CRUISE, int(pattern), seconds))
            remaining -= seconds
        before = rng.uniform(.2, .8) * remaining
        mid = [_Leg(CRUISE, LINE, before), *maneuvers, _Leg(CRUISE, LINE, remaining - before)]
    else:
        mid = [_Leg(CRUISE, LINE, cruise)]
    if rng.random() < .68:
        observed = rng.uniform(1800., duration)
        start = rng.choice([0., duration - observed, rng.uniform(0., duration - observed)])
        return departure + mid + arrival, float(start), float(start + observed)
    return departure + mid + arrival, 0., duration


def _boundary_steps(rng, duration):
    """Fit 2–3 ramps and 1–2 plateaus without stretching a plateau beyond 300 s."""
    if not 120. <= duration <= 810. or rng.random() >= .35:
        return 0
    if duration > 440.:
        return 3
    return 2 if duration < 195. or rng.random() < .6 else 3


def _shape(rng, u, label, duration, magnitude, is_speed, *, boundary_steps=None):
    """Draw a smooth ramp, a multi-step staircase (count >= 2), or multi-cycle oscillations (cycles >= 3)."""
    if label == 0:
        return np.zeros_like(u)
    if label in (1, 2):
        bend = rng.uniform(-.32, .32)
        base = u + bend*u*(1. - u)
        if rng.random() < .30:
            # Mild organic climb/accel rate modulation without staircase plateaus.
            base = np.clip(base + rng.uniform(.015, .045) * np.sin(2. * np.pi * u * rng.uniform(1.5, 3.5)), 0., 1.)
            base[0], base[-1] = 0., 1.
        return base
    if label == 5:
        cycles = int(rng.integers(3, min(7, max(3, int(duration // 90.))) + 1))
        wave = np.sin(2. * np.pi * u * cycles)
        return wave if rng.random() < .65 else np.arcsin(wave) * 2. / np.pi

    count = _boundary_steps(rng, duration) if boundary_steps is None else boundary_steps
    if count:
        leading, trailing = rng.uniform(0., 12., 2) * (rng.random(2) < .65)
        span = duration - leading - trailing
        # Small changes take longer to ramp. Spend the remaining time at constant levels.
        gentle = magnitude / count <= (8. if is_speed else 250.)
        width = rng.uniform(40., 65.) if gentle else rng.uniform(15., 32.)
        plateau = np.clip((span - count * width) / (count - 1), 45., 300.)
        width = (span - (count - 1) * plateau) / count
        starts = leading + np.arange(count) * (width + plateau)
        return np.clip((u[:, None] * duration - starts) / width, 0., 1.).mean(axis=1)

    style = int(rng.integers(6))
    count = int(rng.integers(2, min(5, max(2, int((duration - 40.) // 65.))) + 1))
    steps = rng.lognormal(0., .30, count)
    if style == 4:
        steps[rng.integers(count)] *= 3.0
    steps /= steps.sum()
    widths = np.maximum((1.5, 4., 2.5, 18., 7., 11.)[style], magnitude * steps / (4. if is_speed else 75.))
    min_hold = min(35., max(18., (duration - widths.sum()) / (count + 1.5)))
    available = max(duration - min_hold * (count + 1), 10.)
    if widths.sum() > available:
        widths *= available / widths.sum()
    weights = rng.dirichlet(np.full(count + 1, .65 if style == 5 else 2.4))
    holds = min_hold + (available - widths.sum()) * weights
    starts = np.cumsum(holds[:-1] + np.r_[0., widths[:-1]])
    ramps = np.clip((u[:, None] * duration - starts) / np.maximum(widths, 1e-3), 0., 1.)
    if style == 1:
        ramps = .55*np.clip(3.*ramps, 0., 1.) + .45*np.clip(3.*ramps - 2., 0., 1.)
    return ramps @ steps


def _air_profile(rng, u, start, floor, ceiling, duration, is_speed, adsb):
    """Evolve a bounded independent scalar signal at the current flight state."""
    room_up, room_down = ceiling - start, start - floor
    minimum = 8. if is_speed else 95.
    choices, probabilities = [0], [.65 if adsb else .33]
    for room, slope_label, step_label in ((room_up, 1, 3), (room_down, 2, 4)):
        if room >= minimum:
            choices.append(slope_label)
            probabilities.append(.18)
            if duration >= 195.:
                choices.append(step_label)
                probabilities.append(.08)
    if min(room_up, room_down) >= 2.*minimum and duration >= 280.:
        choices.append(5)
        probabilities.append(.10)
    label = int(rng.choice(choices, p=np.array(probabilities) / sum(probabilities)))
    if label == 0:
        wander = rng.uniform(.15, 1.5) if is_speed else rng.uniform(1., 13.)
        return start + wander * np.sin(2.*np.pi*u), label
    room = min(room_up, room_down) if label == 5 else (room_down if label in (2, 4) else room_up)
    rate = rng.uniform(.06, .60) if is_speed else rng.uniform(.9, 13.)
    if label == 5:
        rate *= .40
    cap = 75. if is_speed else 3500.
    if label in (3, 4) and rng.random() < .22:
        cap = rng.uniform(9., 25.) if is_speed else rng.uniform(100., 240.)
    magnitude = min(room, cap, max(minimum, duration*rate) * rng.uniform(.75, 1.))
    count = _boundary_steps(rng, duration) if label in (3, 4) else 0
    if count:
        # Use compact, high-amplitude steps or gentler changes separated by longer holds.
        steep = duration / count < rng.uniform(95., 165.)
        small, large = ((4., 8.), (14., 22.)) if is_speed else ((120., 250.), (500., 900.))
        low, high = large if steep and room >= count * large[0] else small
        if room >= count * low:
            magnitude = count * rng.uniform(low, min(high, room / count))
        else:
            count = 0
    direction = -1. if label in (2, 4) else 1.
    shape = _shape(rng, u, label, duration, magnitude, is_speed, boundary_steps=count)
    return start + direction*magnitude*shape, label


# Tangent of a lemniscate tabulated by traveled distance for constant-speed traversal.
_ANGLE = np.linspace(0., 2*np.pi, 513)
_ARC = np.r_[0., np.cumsum(np.hypot(np.diff(np.sin(_ANGLE)), np.diff(.5*np.sin(2*_ANGLE))))]
_ARC /= _ARC[-1]


def _course(rng, planar, u, speed, duration, start):
    """Generate a bearing with maneuver periods scaled by speed and distance."""
    s = np.r_[0., np.cumsum(.5*(speed[1:]+speed[:-1])*np.diff(u)*duration)]
    min_period = 2.*np.pi*max(speed.mean(), 20.) / 9.81
    min_period *= {SHUTTLE: 2.7, FIGURE_EIGHT: 3., RACETRACK: 2.4}.get(planar, 1.)
    cycles = min(duration / min_period, rng.uniform(1.1, 4.0))
    phase = s / max(s[-1], 1.) * cycles
    direction = rng.choice((-1., 1.))
    if planar in (LINE, PARKED, DEPART, ARRIVE):
        angle = rng.uniform(-.035, .035)*u
    elif planar == GROUND:
        angle = rng.uniform(.20, 1.45)*np.clip((u-.25)*3., 0., 1.)
    elif planar == SHUTTLE:
        # Reverse along the same axis. No semicircles that displace the return corridor.
        angle = np.pi * (np.floor(2. * phase) % 2)
    elif planar == RACETRACK:
        straight = rng.uniform(.45, .88)
        alternating = rng.random() < .35
        # Reserve enough arc length for a half-turn at the current speed. Aim for
        # two full laps with 8–30 km straights when distance and turn radius allow.
        arc = np.pi * max(speed.mean(), 20.)**2 / 9.81
        turns = 4 if alternating else 2
        straight = min(straight, max(.45, 1. - turns * arc / max(s[-1], 1.)))
        if alternating:
            straight_distance = s[-1] * straight
            cycles = max(2., straight_distance / 60000., min(cycles, straight_distance / 16000.))
        cycles = min(cycles, s[-1] * (1. - straight) / (2. * arc))
        phase = s / max(s[-1], 1.) * cycles
        half = 2.*phase
        leg = np.floor(half)
        bend = np.clip((half - leg - straight)/(1. - straight), 0., 1.)
        angle = np.pi * (np.where(leg % 2 == 0, bend, 1. - bend) if alternating else leg + bend)
    elif planar == ORBIT:
        growth = rng.uniform(.15, .5) if cycles >= 1.6 and rng.random() < .45 else 0.
        angle = 2.*np.pi*(np.log1p(growth*phase)/growth if growth else phase)
    elif planar == FIGURE_EIGHT:
        theta = np.interp(phase % 1., _ARC, _ANGLE)
        tangent = np.arctan2(np.cos(2.*theta), np.cos(theta))
        angle = np.unwrap(tangent)
    else:
        count = int(np.clip(duration / max(min_period*.45, 40.), 4, 10))
        angle = np.interp(u, np.linspace(0., 1., count), np.r_[0., np.cumsum(rng.uniform(-1.9, 1.9, count-1))])
    return start + direction*(angle-angle[0])


def _edge_profile(u, h0, h1, v0, v1):
    """Return physically continuous end-constrained profiles and their trend labels."""
    alt = h0 + (h1 - h0)*u
    spd = v0 + (v1 - v0)*u
    return alt, int(h1 > h0) + 2*int(h1 < h0), spd, int(v1 > v0) + 2*int(v1 < v0)


def _flight_profile(rng, leg, u, height, speed, ground, target, adsb, next_phase, low_hold):
    """Propagate one leg and independently annotate altitude, speed and flight phase."""
    phase = leg.phase
    if phase == CRUISE and (not adsb or rng.random() < .50):
        floor, ceiling = (4500., 11900.) if adsb else (300., 11500.)
        alt, hl = _air_profile(rng, u, height, floor, ceiling, leg.seconds, False, adsb)
        spd, sl = _air_profile(rng, u, speed, 25., 270., leg.seconds, True, adsb)
        if not adsb:
            phase = CLIMB if hl in (1, 3) else DESCENT if hl in (2, 4) else CRUISE
        return alt, hl, spd, sl, phase

    if phase == PARK:
        h1, v1 = ground, 0.
    elif phase == TAXI:
        h1 = ground
        v1 = {PARK: 0., TAKEOFF: rng.uniform(9., 17.)}.get(next_phase, rng.uniform(0., 17.))
        if speed > 1. and abs(speed - v1) < 2.:
            v1 = speed
    elif phase == TAKEOFF:
        h1 = ground + (rng.uniform(280., 670.) if adsb else min(1500., leg.seconds*rng.uniform(3.2, 8.5)))
        v1 = rng.uniform(88., 120.) if adsb else rng.uniform(40., 96.)
    elif phase == CLIMB:
        h1, v1 = target, rng.uniform(195., 250.)
    elif phase == DESCENT:
        h1, v1 = ground + rng.uniform(540., 1150.), rng.uniform(72., 100.)
    elif phase == APPROACH:
        if leg.hold:
            h1, v1 = height, speed
        elif low_hold:
            h1, v1 = 300., rng.uniform(30., 45.)
        elif adsb:
            h1, v1 = ground + rng.uniform(42., 120.), rng.uniform(53., 69.)
        else:
            h1, v1 = ground + rng.uniform(14., 40.), rng.uniform(22., 43.)
    elif phase == LAND:
        h1, v1 = ground, rng.uniform(5., 12.)
    else:
        h1, v1 = height, speed
    return (*_edge_profile(u, height, h1, speed, v1), phase)


def _initial_state(rng, legs, adsb, ground):
    """Initialize complete flights on the ground and standalone segments in context."""
    first = legs[0]
    if first.phase == PARK:
        return ground, 0.
    if first.phase == TAXI:
        return ground, rng.uniform(0., 17.)
    if first.phase == TAKEOFF:
        return ground, rng.uniform(8., 19.)
    if first.phase == LAND:
        return ground + rng.uniform(65., 135.), rng.uniform(36., 67.)
    if first.phase == APPROACH:
        if len(legs) > 1:
            return rng.uniform(2200., 3800.), rng.uniform(60., 95.)
        height = ground + rng.uniform(400., min(2000., first.seconds*17.))
        return height, rng.uniform(49., 84.)
    if not adsb and rng.random() < .46:
        return rng.uniform(420., 2200.), rng.uniform(31., 72.)
    return rng.uniform(2200., 10400.), rng.uniform(70., 225.)


def _spike_mask(rng, n, count, pairs):
    """Draw disjoint transient runs with one or two corrupted fixes per run."""
    mask = np.zeros(n, dtype=bool)
    for i in rng.permutation(n):
        width = 2 if i + 1 < n and count > 1 and rng.random() < pairs else 1
        if mask[max(i-1, 0):min(i+width+1, n)].any():
            continue
        mask[i:i+width] = True
        count -= width
        if count <= 0:
            break
    return mask


def _observe(rng, t, alt, spd, heading, adsb, shuttle=None):
    """Create noisy fixes and pass sensor failures through the production masks later."""
    dt = np.diff(t)
    distance = .5*(spd[1:] + spd[:-1])*dt
    heading_mid = heading[:-1] + .5*((np.diff(heading) + np.pi) % (2.*np.pi) - np.pi)
    jitter = np.deg2rad(rng.uniform(4., 12.) if not adsb else rng.uniform(.6, 3.5))
    motion_noise = rng.uniform(-jitter, jitter, len(dt))
    if shuttle is not None:
        # The reversal is unresolved between fixes. Integrate signed velocity along
        # the corridor instead of inserting a perpendicular midpoint displacement.
        corridor = shuttle[:-1] & shuttle[1:]
        reverse = corridor & (np.cos(np.diff(heading)) < 0.)
        distance[reverse] = .5 * (spd[:-1] - spd[1:])[reverse] * dt[reverse]
        heading_mid[corridor] = heading[:-1][corridor]
        motion_noise[corridor] = 0.
    heading_mid += motion_noise
    x = np.r_[0., np.cumsum(distance*np.sin(heading_mid))]
    y = np.r_[0., np.cumsum(distance*np.cos(heading_mid))]
    lat0, lon0 = rng.uniform(24., 40.), rng.uniform(100., 117.)
    airborne = not adsb and alt.mean() > 80.
    if airborne and rng.random() < .55:
        noise = rng.uniform(20., 320.)
    else:
        noise = rng.uniform(.4, 6.0 if not adsb else 2.5)
    lon = lon0 + np.degrees((x+rng.normal(0., noise, len(t)))/(6371008.8*np.cos(np.radians(lat0))))
    lat = lat0 + np.degrees((y+rng.normal(0., noise, len(t)))/6371008.8)
    alt_sigma = rng.uniform(.8, 8. if adsb else 25.)
    spd_sigma = rng.uniform(.08, .6 if adsb else 1.7)
    # Ground data retain much smaller observation error than airborne data.
    height = alt + rng.normal(0., alt_sigma, len(t)) * np.where(alt <= 50., .10, 1.)
    speed = np.maximum(0., spd + rng.normal(0., spd_sigma, len(t)) * np.where(spd <= 18., .25, 1.))
    if rng.random() < .50:
        quant = rng.choice([1., 5., 10., 15.]) if adsb else rng.choice([.1, 1., 5., 10.])
        height = np.where(alt > 50., np.round(height / quant) * quant, height)
        quant = rng.choice([.1, .25, .5, 1.])
        speed = np.round(speed / quant) * quant
    if adsb and rng.random() < .20:
        height[alt <= 50.] -= rng.uniform(10., 35.)

    n = len(t)
    bad_h, bad_v = np.zeros((2, n), dtype=bool)
    if rng.random() < (.10 if adsb else .232):
        bad_h = _spike_mask(rng, n, max(1, round(n*rng.uniform(.025, .07))), .34)
        height[bad_h] += rng.choice([-6000., 6000.])
    if rng.random() < (.11 if adsb else .247):
        bad_v = _spike_mask(rng, n, max(1, round(n*rng.uniform(.025, .07))), .34)
        speed[bad_v] += 220.
    if rng.random() < (.14 if adsb else .398):
        active = np.flatnonzero((spd > 17.) & ~bad_v)
        drop = rng.choice(active, size=round(len(active)*rng.uniform(.08, .12)), replace=False)
        speed[drop] = 0.
        bad_v[drop] = True
    for channel, corrupt in ((height, bad_h), (speed, bad_v)):
        missing_rate = rng.uniform(.025, .075) if adsb else rng.uniform(.08, .12)
        count = max(0, round(n*missing_rate) - int(corrupt.sum()))
        channel[rng.choice(np.flatnonzero(~corrupt), size=count, replace=False)] = np.nan
    bad_pos = round(n * (rng.uniform(.002, .012) if adsb else rng.uniform(.01, .03)))
    if airborne and n >= 8 and rng.random() < .16:
        width = int(rng.integers(2, 5))
        first = int(rng.integers(2, n - width - 1))
        burst = slice(first, first + width)
        radius, bearing = rng.uniform(15000., 70000.), rng.uniform(-np.pi, np.pi)
        lon[burst] += np.degrees(radius * np.sin(bearing) / (6371008.8 * np.cos(np.radians(lat0))))
        lat[burst] += np.degrees(radius * np.cos(bearing) / 6371008.8)
    elif bad_pos:
        patches = _spike_mask(rng, n, bad_pos, .27)
        lon[patches] += rng.choice((-1., 1.)) * rng.uniform(.48, .92)
        lat[patches] += rng.choice((-1., 1.)) * rng.uniform(.10, .29)
    hdg = np.degrees(heading + rng.uniform(-jitter, jitter, n)) % 360.
    return np.column_stack((t, lon, lat, height, speed, hdg))


def _sample_times(rng, duration, adsb, *, multi_stage=True):
    """Partition the observed span into irregular cadences within the domain bounds."""
    if not adsb and multi_stage and duration >= 300. and rng.random() < .15:
        change = rng.uniform(.35, .65) * duration
        dense = np.linspace(0., change, round(change / rng.uniform(2.1, 4.9)) + 1)
        sparse = []
        remaining = duration - change
        while remaining > 220.:
            limit = 350. if rng.random() < .10 else 220.
            remaining -= rng.uniform(40., min(limit, remaining - 40.))
            sparse.append(duration - remaining)
        return np.r_[dense, sparse, duration]
    low, high = (3., 24.) if adsb else (6., 15.)
    nominal = rng.uniform(low, high) if adsb else rng.triangular(low, 8., high)
    count = int(np.clip(round(duration / nominal), np.ceil(duration / high), np.floor(duration / low)))
    base = duration / count
    jitter = rng.uniform(-1., 1., count)
    jitter -= jitter.mean()
    local_dt = base + min(base - low, high - base, base*.23)*.5*jitter
    return np.r_[0., np.cumsum(local_dt)[:-1], duration]


def _draw_domain(rng):
    return "2025_sim" if rng.random() < .65 else "2026_adsb"


def generate_track(rng: np.random.Generator, track_id="synthetic", domain=None) -> SyntheticTrack:
    """Simulate an irregularly observed track and independent continuous four-head truth."""
    # Preserve the legacy mixed-domain benchmark's bounded cadence. The v4
    # dataset chooses its domain explicitly to enable uneven multi-stage sampling.
    explicit_domain = domain is not None
    if domain is None:
        domain = _draw_domain(rng)
    if domain not in ("2025_sim", "2026_adsb"):
        raise ValueError(f"Unknown domain {domain}")
    adsb = domain == "2026_adsb"
    legs, start, stop = _schedule(rng, adsb)
    edges = np.r_[0., np.cumsum([leg.seconds for leg in legs])]
    stop = min(stop, edges[-1])
    t = _sample_times(rng, stop - start, adsb, multi_stage=explicit_domain and len(legs) > 1)
    absolute = t + start
    absolute[-1] = stop
    alt, spd, heading = np.empty((3, len(t)))
    shuttle = np.zeros(len(t), dtype=bool)
    ground = rng.uniform(3., 45.)
    height, speed = _initial_state(rng, legs, adsb, ground)
    bearing = rng.uniform(-np.pi, np.pi)
    target = rng.uniform(7200., 11300.)
    low_hold = legs[0].phase == APPROACH and len(legs) > 1
    labels = []
    for i, leg in enumerate(legs):
        a = len(t) if edges[i] >= stop else absolute.searchsorted(edges[i])
        b = len(t) if edges[i+1] >= stop else absolute.searchsorted(edges[i+1])
        u = np.r_[0., (absolute[a:b] - edges[i])/leg.seconds, 1.].clip(0., 1.)
        next_phase = legs[i+1].phase if i+1 < len(legs) else None
        h, ha, v, sv, phase = _flight_profile(rng, leg, u, height, speed, ground, target, adsb, next_phase, low_hold)
        planar = leg.planar
        needed = {SHUTTLE: 2.7, ORBIT: 1., FIGURE_EIGHT: 3., RACETRACK: 2.4}.get(planar, 0.)
        if leg.seconds < needed * 2.*np.pi*max(v.mean(), 20.)/9.81:
            planar = LINE
        course = _course(rng, planar, u, v, leg.seconds, bearing)
        shuttle[a:b] = planar == SHUTTLE
        alt[a:b], spd[a:b], heading[a:b] = h[1:-1], v[1:-1], course[1:-1]
        height, speed, bearing = h[-1], v[-1], course[-1]
        labels.append((ha, sv, planar, phase))

    observed = (edges[:-1] < stop) & (edges[1:] > start)
    truth = np.asarray(labels, np.uint8)[observed]
    truth_edges = np.r_[start, edges[1:-1][(edges[1:-1] > start) & (edges[1:-1] < stop)], stop] - start
    obs = _observe(rng, t, alt, spd, heading, adsb, shuttle if shuttle.any() else None)
    if not adsb:
        dup = rng.integers(len(t), size=max(1, len(t)//100))
        obs = np.concatenate((obs, obs[dup]))
        rng.shuffle(obs)
    epoch = (1769904000 if adsb else 1735689600) + int(rng.integers(28*86400))
    return SyntheticTrack(track_id, domain, epoch, obs, truth_edges, truth)


def make_benchmark(tracks, rng):
    """Build B01-format questions with answers computed from latent intervals only."""
    names = [HEADS[head] for head in ("alt", "spd", "planar")]
    raw = [s.raw_json() for s in tracks]
    task1, task2, answers = [], [], {}
    for i in range(100):
        row = int(rng.integers(len(tracks)))
        s, head = tracks[row], i % 3
        seq = s.labels[:,head]
        seq = seq[np.r_[True, seq[1:] != seq[:-1]]].tolist()
        choices = [seq]
        while len(choices) < 4:
            alt = seq.copy()
            alt[rng.integers(len(seq))] = int(rng.integers(len(names[head])))
            if alt not in choices and all(a != b for a,b in zip(alt, alt[1:])):
                choices.append(alt)
        order = rng.permutation(4)
        opts = ["ABCD"[j]+". "+" → ".join(names[head][k] for k in choices[k0]) for j,k0 in enumerate(order)]
        qid = f"seg_{i+1:06}"
        task1.append({"样本编号": qid, "航迹数据": raw[row],
                      "文本指令": "按先后顺序选择该航迹的"+("高度","速度","平面")[head]+"阶段（合并相邻同类阶段）。\n"+"\n".join(opts)})
        answers[qid] = "ABCD"[int(np.flatnonzero(order==0)[0])]
    terms = [(h,c) for h,classes in enumerate(names) for c in range(len(classes))]
    for i in range(40):
        # Cycle through retrieval labels, then compare durations of pairs of behaviors.
        h,c = terms[i % len(terms)]
        h2 = (h+1)%3
        c2 = i % len(names[h2])
        desc = names[h][c]
        if i >= len(terms):
            desc += "或"+names[h2][c2]+"（重叠时段只计一次）"
        scores = []
        for s in tracks:
            mask = s.labels[:,h] == c
            if i >= len(terms):
                mask |= s.labels[:,h2] == c2
            scores.append((-float(np.diff(s.edges)[mask].sum()), s.track_id))
        top = min(10+i%6, len(tracks))
        qid = f"retrieval_{i+1:06}"
        task2.append({"样本编号": qid, "区域": [], "top_k": top, "文本查询":
                      f"按{desc}的累计时长从长到短检索前{top}条航迹，时长相同时按航迹编号升序。"})
        answers[qid] = [{"序号": j, "航迹编号": tid} for j,(_,tid) in enumerate(sorted(scores)[:top],1)]
    return {"tracks": raw, "task1": task1, "task2": task2, "answers": answers,
            "ground_truth": {s.track_id: {"domain":s.domain, "edges":s.edges.tolist(),
                                         "labels":s.labels.tolist()} for s in tracks},
            "classes": HEADS}


def _generate_chunk(job):
    """Spawn-safe worker. Return NumPy arrays so only the parent packs torch tensors."""
    split, size, first, stop, seed = job
    rng = np.random.default_rng(seed)
    features, labels, spans, benchmark = [], [], [], []
    for i in range(first, stop):
        track = generate_track(rng, f"{split}_{i:06}", _draw_domain(rng))
        if split == "val" and i < 400:
            benchmark.append(track)
        if i < size:
            cleaned = track.cleaned(with_heading=i % 5 == 0)
            grid, f = extract_track_grid_features(cleaned)
            clock_offset = cleaned.start_epoch - track.epoch
            features.append(f.astype(np.float16))
            labels.append(track.grid_labels(grid + clock_offset))
            spans.append((grid[0], grid[-1]))
    return features, labels, spans, benchmark


def _split_jobs(split, size, seed):
    """Fixed chunks keep RNG streams and track ordering independent of worker count."""
    total = max(size, 400) if split == "val" else size
    chunks = range(0, total, 64)
    return [(split, size, first, min(first + 64, total), child)
            for first, child in zip(chunks, seed.spawn(len(chunks)))]


def generate_dataset(n_train, n_val, seed, out_dir, workers=1):
    """Save contiguous ragged splits and a benchmark over 400 held-out tracks.

    Small smoke runs with fewer validation tracks extend the held-out stream
    for the benchmark only. Train, validation, and query RNGs are independent.
    """
    import torch

    if min(n_train, n_val) < 1:
        raise ValueError("Both splits must contain at least one track")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_seed, val_seed, query_seed = np.random.SeedSequence(seed).spawn(3)
    query_rng = np.random.default_rng(query_seed)
    bundle = {"version": DATA_VERSION, "feature_dim": FEATURE_DIM, "seed": seed, "classes": HEADS}
    benchmark = []
    with (mp.get_context("spawn").Pool(workers) if workers > 1 else nullcontext()) as pool:
        dispatch = pool.imap if pool else map
        for split, size, stream in (("train", n_train, train_seed), ("val", n_val, val_seed)):
            features, labels, spans = [], [], []
            for x, y, times, tracks in dispatch(_generate_chunk, _split_jobs(split, size, stream)):
                features.extend(x)
                labels.extend(y)
                spans.extend(times)
                benchmark.extend(tracks)
            offsets = np.cumsum([0, *map(len, features)], dtype=np.int64)
            bundle[split] = {"features": torch.from_numpy(np.concatenate(features)),
                             "labels": torch.from_numpy(np.concatenate(labels)),
                             "spans": torch.tensor(spans, dtype=torch.float64),
                             "offsets": torch.from_numpy(offsets)}
            del features, labels
    with (out_dir/"val_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(make_benchmark(benchmark, query_rng), f, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".pt.tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(bundle, temp)
        temp.replace(out_dir / CACHE_NAME)
    finally:
        temp.unlink(missing_ok=True)


def main():
    """Parse generator CLI options and materialize both requested outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--n-val", type=int, default=DEFAULT_N_VAL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT/"datasets_synth")
    parser.add_argument("--workers", type=int, default=6, help="parallel generation processes, 0/1 for serial")
    args = parser.parse_args()
    generate_dataset(args.n_train, args.n_val, args.seed, args.out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
