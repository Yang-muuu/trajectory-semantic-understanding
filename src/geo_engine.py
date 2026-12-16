"""Exact planar segment intersections and time-based B01 region accounting."""

import re
from collections.abc import Iterable, Iterator
from math import floor, fsum

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

if __package__:
    from .common import format_utc_cn, get_polygon_coords
    from .track_cleaner import CleanTrack
else:
    from common import format_utc_cn, get_polygon_coords
    from track_cleaner import CleanTrack


_MERGE_TOLERANCE = 1e-6
_DAY_SECONDS = 86400
_RULES_BLOCK = re.compile(r"^\s*\[区域规则\]\s*(.*?)(?=^[ \t]*\[[^\]\n]+\]|\Z)", re.MULTILINE | re.DOTALL)
_REGION_HEADER = re.compile(r"^[ \t]*区域[ \t]*([^：:\n]+?)[ \t]*[：:]", re.MULTILINE)
_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_SPEED_MAX = re.compile(rf"速度[ \t]*(?:不得超过|不超过|上限(?:为)?|须[ \t]*)?[ \t]*(?:<=|≤|[：:])?[ \t]*({_NUMBER})")
_ALTITUDE_RANGE = re.compile(
    rf"高度[ \t]*(?:须在|应在|范围(?:为)?|区间(?:为)?|在)?[ \t]*[：:]?[ \t]*[\[［]?[ \t]*"
    rf"({_NUMBER})[ \t]*(?:至|到|[,，、~～–—-])[ \t]*({_NUMBER})"
)


def _positive_line_parts(geometry) -> Iterator[LineString]:
    """Yield each positive-length line in a segment-polygon intersection."""
    if geometry.geom_type == "LineString" and not geometry.is_empty:
        yield geometry
    elif geometry.geom_type in {"MultiLineString", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from _positive_line_parts(part)


def _usable_fixes(
    rel_t: np.ndarray, lon: np.ndarray, lat: np.ndarray, pos_outlier: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending times and finite positions with flagged fixes removed."""
    t = np.asarray(rel_t, dtype=np.float64)
    xy = np.column_stack((lon, lat))
    if t.ndim != 1 or xy.shape != (len(t), 2):
        raise ValueError("Track time and position columns must have equal lengths")
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(t)
    if pos_outlier is not None:
        mask = np.asarray(pos_outlier, dtype=bool)
        if mask.shape != t.shape:
            raise ValueError("Position outlier mask must match track timestamps")
        valid &= ~mask
    t = t[valid]
    if np.any(t[1:] <= t[:-1]):
        raise ValueError("Usable track timestamps must be strictly ascending")
    return t, xy[valid]


def _region_polygon(polygon_coords: list[list[float]]) -> Polygon:
    """Build a valid polygon from the supplied region vertices."""
    polygon = Polygon(polygon_coords)
    if polygon.is_empty or not polygon.is_valid:
        raise ValueError("Region must be a valid non-empty polygon")
    return polygon


class _TrackSegments:
    """Index linear segments between consecutive usable positions with Shapely 2."""

    def __init__(self, rel_t: np.ndarray, lon: np.ndarray, lat: np.ndarray, pos_outlier: np.ndarray | None):
        """Drop invalid positions and connect the remaining fixes in time order."""
        self.t, self.xy = _usable_fixes(rel_t, lon, lat, pos_outlier)
        self.lines = [
            Point(first) if np.array_equal(first, last) else LineString((first, last))
            for first, last in zip(self.xy[:-1], self.xy[1:])
        ]
        self.index = STRtree(self.lines)

    def _segment_intervals(self, i: int, polygon: Polygon) -> Iterator[tuple[float, float]]:
        """Project intersection endpoints to a segment's linear time parameter."""
        segment = self.lines[i]
        start, end = map(float, self.t[i:i + 2])
        if isinstance(segment, Point):
            if polygon.covers(segment):
                yield start, end
            return
        intersection = polygon.intersection(segment)
        delta = self.xy[i + 1] - self.xy[i]
        axis = int(np.argmax(np.abs(delta)))
        origin = self.xy[i, axis]
        for part in _positive_line_parts(intersection):
            coords = part.coords
            u0, u1 = sorted((coords[j][axis] - origin) / delta[axis] for j in (0, -1))
            left = start if u0 <= 0.0 else float(start + u0 * (end - start))
            right = end if u1 >= 1.0 else float(start + u1 * (end - start))
            if right > left:
                yield left, right

    def intervals(self, polygon_coords: list[list[float]]) -> list[tuple[float, float, bool]]:
        """Return chronological visits, counting boundary travel as inside."""
        polygon = _region_polygon(polygon_coords)
        if not len(self.t):
            return []
        if len(self.t) == 1:
            single = float(self.t[0])
            return [(single, single, False)] if polygon.covers(Point(self.xy[0])) else []

        pieces = sorted(
            interval for i in self.index.query(polygon)
            for interval in self._segment_intervals(int(i), polygon)
        )
        merged: list[tuple[float, float, bool]] = []
        for left, right in pieces:
            if merged and left - merged[-1][1] <= _MERGE_TOLERANCE:
                start, end, entered = merged[-1]
                merged[-1] = (start, max(end, right), entered)
            else:
                merged.append((left, right, bool(left > self.t[0])))
        return merged


def compute_polygon_intervals(
    rel_t: np.ndarray, lon: np.ndarray, lat: np.ndarray, polygon_coords: list[list[float]],
    pos_outlier: np.ndarray | None = None,
) -> list[tuple[float, float, bool]]:
    """Intersect linear track segments with a closed polygon in relative seconds.

    Boundary travel can have positive dwell. A moving segment's isolated tangent
    contact produces no passage. Outlier fixes are skipped before connecting fixes.
    """
    return _TrackSegments(rel_t, lon, lat, pos_outlier).intervals(polygon_coords)


def _track_spans_days(track: CleanTrack) -> bool:
    """Check track times and their rounded display times against the UTC start day."""
    if not len(track.rel_t):
        return False
    origin_day = floor(track.start_epoch / _DAY_SECONDS)
    for offset in (track.rel_t[0], track.rel_t[-1]):
        epoch = track.start_epoch + offset
        if floor(epoch / _DAY_SECONDS) != origin_day or round(epoch * 10) // (10 * _DAY_SECONDS) != origin_day:
            return True
    return False


def locate_regions_at_rel_time(track: CleanTrack, regions: list[dict], rel_t: float) -> dict:
    """Locate the interpolated fix and return covering regions in input order.

    Coordinates are unavailable outside the usable track span. The UTC label
    is available whenever the track origin and query time are finite.
    """
    rel_t = float(rel_t)
    t, xy = _usable_fixes(track.rel_t, track.lon, track.lat, track.pos_outlier)
    lon = lat = None
    inside_regions = []
    if len(t) and t[0] <= rel_t <= t[-1]:
        right = t.searchsorted(rel_t)
        if t[right] == rel_t:
            position = xy[right]
        else:
            fraction = (rel_t - t[right - 1]) / (t[right] - t[right - 1])
            position = xy[right - 1] + fraction * (xy[right] - xy[right - 1])
        lon, lat = map(float, position)
        point = Point(lon, lat)
        inside_regions = [
            region["区域编号"] for region in regions
            if _region_polygon(get_polygon_coords(region)).covers(point)
        ]
    epoch = track.start_epoch + rel_t
    time_utc = format_utc_cn(epoch, _track_spans_days(track)) if np.isfinite(epoch) else None
    return {"rel_t": rel_t, "time_utc": time_utc, "inside_regions": inside_regions, "lon": lon, "lat": lat}


def analyze_regions_for_track(
    track: CleanTrack, regions: list[dict], window_rel: tuple[float, float] | None = None,
) -> dict:
    """Return regional visit accounting under ``regions`` and global ``entry_order``.

    Visits containing the start of a query window continue without a new entry.
    With no window, the first usable fix is the start for membership reporting.
    An exit requires the track to continue beyond the end of the visit, and the
    exit itself must occur inside the query window.
    """
    window_start, window_end = window_rel if window_rel is not None else (-np.inf, np.inf)
    if not window_start <= window_end:
        raise ValueError("Region window must be in ascending time order")
    track_segments = _TrackSegments(track.rel_t, track.lon, track.lat, track.pos_outlier)
    if window_rel is None and len(track_segments.t):
        window_start = float(track_segments.t[0])
    last_fix = track_segments.t[-1] if len(track_segments.t) else -np.inf
    include_day = _track_spans_days(track)
    window_clocks = [
        format_utc_cn(track.start_epoch + t, include_day) if window_rel is not None and np.isfinite(t) else None
        for t in (window_start, window_end)
    ]
    stats = {}
    entry_events = []
    for region_index, region in enumerate(regions):
        region_id = region["区域编号"]
        entries, exits, clipped = [], [], []
        for left, right, entered in track_segments.intervals(get_polygon_coords(region)):
            start, end = max(left, window_start), min(right, window_end)
            if end < start - _MERGE_TOLERANCE:
                continue
            enters_in_window = entered and left > window_start + _MERGE_TOLERANCE
            clipped.append((start, max(start, end), enters_in_window))
            if enters_in_window:
                entries.append(left)
                entry_events.append((round(left, 4), region_index, region_id))
            if right <= window_end + _MERGE_TOLERANCE and right < last_fix:
                exits.append(right)
        stats[region_id] = {
            "visited": bool(clipped), "entry_times_rel": entries, "exit_times_rel": exits,
            "inside_at_window_start": bool(clipped and abs(clipped[0][0] - window_start) <= _MERGE_TOLERANCE),
            "inside_at_window_end": bool(clipped and abs(clipped[-1][1] - (window_end if window_rel else last_fix)) <= _MERGE_TOLERANCE),
            "window_start_utc": window_clocks[0],
            "window_end_utc": window_clocks[1],
            "entry_times_utc": [format_utc_cn(track.start_epoch + t, include_day) for t in entries],
            "exit_times_utc": [format_utc_cn(track.start_epoch + t, include_day) for t in exits],
            "dwell_seconds": fsum(end - start for start, end, _ in clipped),
            "display_dwell_seconds": sum(round((track.start_epoch + end) * 10) -
                                         round((track.start_epoch + start) * 10)
                                         for start, end, _ in clipped) / 10,
            "outside_entry_count": len(entries), "intervals_rel": clipped,
        }
    return {"regions": stats, "entry_order": [rid for _, _, rid in sorted(entry_events)]}


def parse_region_rules_text(text: str) -> dict[str, dict]:
    """Parse rules into ``speed_max`` and inclusive ``altitude_range`` per region."""
    rules = {}
    for block in _RULES_BLOCK.finditer(text):
        content = block[1]
        headers = list(_REGION_HEADER.finditer(content))
        for i, header in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(content)
            description = content[header.end():end]
            region_rules = rules.setdefault(header[1].strip(), {})
            if speed := _SPEED_MAX.search(description):
                region_rules["speed_max"] = float(speed[1])
            if altitude := _ALTITUDE_RANGE.search(description):
                lo, hi = map(float, altitude.groups())
                if lo > hi:
                    raise ValueError(f"Region {header[1]} has an inverted altitude range")
                region_rules["altitude_range"] = (lo, hi)
    return rules


def _below_limit(t0: float, t1: float, v0: float, v1: float, limit: float) -> tuple[float, float] | None:
    """Return the part of a linear observation pair below the inclusive limit."""
    if v0 < limit and v1 < limit:
        return t0, t1
    if v0 >= limit and v1 >= limit:
        return None
    crossing = t0 + (t1 - t0) * ((limit - v0) / (v1 - v0))
    return (t0, crossing) if v0 < limit else (crossing, t1)


def _violation_intervals(
    t: np.ndarray, values: np.ndarray, valid: np.ndarray, visits: list[tuple[float, float, bool]],
    lower: float, upper: float,
) -> list[tuple[float, float]]:
    """Integrate linear threshold violations only between adjacent usable readings."""
    violations = []
    for visit_start, visit_end, _ in visits:
        first = max(int(t.searchsorted(visit_start, side="right")) - 1, 0)
        stop = min(int(t.searchsorted(visit_end)), len(t) - 1)
        visit_violations = []
        for i in range(first, stop):
            if not (valid[i] and valid[i + 1]):
                continue
            t0, t1 = float(t[i]), float(t[i + 1])
            v0, v1 = float(values[i]), float(values[i + 1])
            pieces = (_below_limit(t0, t1, v0, v1, lower), _below_limit(t0, t1, -v0, -v1, -upper))
            for start, end in sorted(piece for piece in pieces if piece is not None):
                start, end = max(start, visit_start), min(end, visit_end)
                if end <= start:
                    continue
                if visit_violations and visit_violations[-1][1] == start == t0 and (v0 < lower or v0 > upper):
                    visit_violations[-1] = (visit_violations[-1][0], end)
                else:
                    visit_violations.append((start, end))
        violations.extend(visit_violations)
    return violations


def _observed_extrema(
    track: CleanTrack, values: np.ndarray, valid: np.ndarray,
    visits: list[tuple[float, float, bool]], include_day: bool,
) -> tuple[dict | None, dict | None]:
    """Return minimum and maximum observed values with time and visit fraction."""
    low = high = None
    for visit_index, (start, end, _) in enumerate(visits):
        first = track.rel_t.searchsorted(start, side="left")
        stop = track.rel_t.searchsorted(end, side="right")
        indices = np.flatnonzero(valid[first:stop]) + first
        if not len(indices):
            continue
        for is_min, i in ((True, indices[np.argmin(values[indices])]), (False, indices[np.argmax(values[indices])])):
            value, time = float(values[i]), float(track.rel_t[i])
            previous = low if is_min else high
            if previous is not None and (value >= previous["value"] if is_min else value <= previous["value"]):
                continue
            observation = {
                "value": value, "time_rel": time, "time_utc": format_utc_cn(track.start_epoch + time, include_day),
                "visit_index": visit_index, "visit_fraction": (time - start) / (end - start) if end > start else 0.0,
            }
            if is_min:
                low = observation
            else:
                high = observation
    return low, high


def evaluate_region_rules(track: CleanTrack, regions: list[dict], rules_by_region: dict[str, dict]) -> dict:
    """Add violation intervals, durations, and extrema to the region visit analysis.

    Durations use linear changes between consecutive valid observations. Missing
    measurements and position outliers contribute no violation time. Extrema use
    only observed values, with timestamps relative to the track and visit.
    """
    analysis = analyze_regions_for_track(track, regions)
    include_day = _track_spans_days(track)
    speed_valid = track.spd_valid & ~track.pos_outlier
    altitude_valid = track.alt_valid & ~track.pos_outlier
    for region_id, stats in analysis["regions"].items():
        rules = rules_by_region.get(region_id, {})
        visits = stats["intervals_rel"]
        alt_lo, alt_hi = rules.get("altitude_range", (-np.inf, np.inf))
        speed_hi = rules.get("speed_max", np.inf)
        for name, values, valid, lo, hi in (
            ("speed", track.spd, speed_valid, -np.inf, speed_hi),
            ("altitude", track.alt, altitude_valid, alt_lo, alt_hi),
        ):
            violations = _violation_intervals(track.rel_t, values, valid, visits, lo, hi)
            stats[f"{name}_violation_intervals_rel"] = violations
            stats[f"{name}_violation_seconds"] = fsum(end - start for start, end in violations)
            stats[f"{name}_min"], stats[f"{name}_max"] = _observed_extrema(track, values, valid, visits, include_day)
    return analysis


class TrackSpatialIndex:
    """Store vectorized bounding boxes, time spans, and observed ranges per track."""

    def __init__(self, tracks: Iterable[CleanTrack]):
        """Build index arrays in the input order, using NaN for unavailable bounds."""
        self.tracks = tuple(tracks)
        self.track_ids = tuple(track.track_id for track in self.tracks)
        bounds = np.full((10, len(self.tracks)), np.nan)
        (
            self.min_lon, self.max_lon, self.min_lat, self.max_lat, self.start_epoch, self.end_epoch,
            self.alt_min, self.alt_max, self.spd_min, self.spd_max,
        ) = bounds
        for i, track in enumerate(self.tracks):
            self.start_epoch[i] = track.start_epoch
            if len(track.rel_t):
                self.end_epoch[i] = track.start_epoch + track.rel_t[-1]
            for values, valid, minimum, maximum in (
                (track.lon, ~track.pos_outlier, self.min_lon, self.max_lon),
                (track.lat, ~track.pos_outlier, self.min_lat, self.max_lat),
                (track.alt, track.alt_valid, self.alt_min, self.alt_max),
                (track.spd, track.spd_valid, self.spd_min, self.spd_max),
            ):
                usable = values[valid]
                if len(usable):
                    minimum[i], maximum[i] = np.min(usable), np.max(usable)

    def query_polygon_candidates(self, polygon_coords: list[list[float]]) -> np.ndarray:
        """Return indices whose position bounding box intersects the polygon's box."""
        vertices = np.asarray(polygon_coords, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or not np.isfinite(vertices).all():
            raise ValueError("A polygon requires at least three finite longitude/latitude vertices")
        left, bottom = vertices.min(axis=0)
        right, top = vertices.max(axis=0)
        return np.flatnonzero(
            (self.min_lon <= right) & (self.max_lon >= left) & (self.min_lat <= top) & (self.max_lat >= bottom)
        )
