"""Regression tests for the B01 Phase 1 IO, LLM, and geometry APIs."""

import io
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import common
import geo_engine as geo
import llm_client as llm
from track_cleaner import clean_track_from_arrays, clean_track_from_json


def _box(left=0.0, right=0.002, bottom=-0.001, top=0.001):
    """Return a small polygon using the official vertex ordering and units."""
    return [[left, bottom], [right, bottom], [right, top], [left, top]]


def _track(t, lon, *, lat=None, alt=None, spd=None, start="2026-01-29T21:50:30Z", track_id="fixture"):
    """Build a cleaned track with explicitly missing measurements by default."""
    blank = np.full(len(t), np.nan)
    return clean_track_from_arrays(
        track_id, common.parse_iso_utc(start) + np.asarray(t), lon,
        np.zeros(len(t)) if lat is None else lat, blank if alt is None else alt, blank if spd is None else spd,
    )


def _region(region_id="a", coords=None):
    """Build a Task 1 polygon record with a selectable ID."""
    return {"区域编号": region_id, "坐标": _box() if coords is None else coords}


def _response(content):
    """Wrap a mocked completion as a file-like gateway response."""
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"))


@pytest.fixture
def gateway(monkeypatch):
    """Isolate LLM state and supply placeholder configuration via environment only."""
    monkeypatch.setattr(llm, "_logged_startup", False)
    monkeypatch.setattr(llm, "_supports_chat_template_kwargs", {})
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_SIMULATE", "LLM_VERBOSE_LOG", "LLM_MAX_WORKERS"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_jsonl_roundtrip_and_atomic_failure(tmp_path):
    """Write compact UTF-8/LF records and preserve the prior file on failure."""
    path = tmp_path / "out" / "submission.jsonl"
    records = [{"样本编号": "测试甲", "结果": "A"}, {"样本编号": "测试乙", "结果": "C"}]
    common.write_jsonl(path, iter(records))
    original = path.read_bytes()
    assert original == '{"样本编号":"测试甲","结果":"A"}\n{"样本编号":"测试乙","结果":"C"}\n'.encode()
    assert common.read_jsonl(str(path)) == records
    path.write_bytes(b"\xef\xbb\xbf" + original)
    assert common.read_jsonl(path) == records
    with pytest.raises(ValueError, match="Out of range float"):
        common.write_jsonl(path, [records[0], {"样本编号": "broken", "结果": float("nan")}])
    assert path.read_bytes() == b"\xef\xbb\xbf" + original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("lines", [
    [{"样本编号": "repeat"}, {"样本编号": "repeat"}], [{"样本编号": " "}],
    [{"样本编号": 12}], [{"结果": "B"}], [[]],
])
def test_jsonl_rejects_invalid_sample_ids(tmp_path, lines):
    """Reject duplicate, blank, nonstring, and missing IDs."""
    path = tmp_path / "input.jsonl"
    common.write_jsonl(path, lines)
    with pytest.raises(ValueError, match="样本编号"):
        common.read_jsonl(path)


def test_dual_field_names():
    """Use the actual task-specific spellings for text and polygons."""
    assert common.get_query_text({"文本查询": "检索"}) == "检索"
    assert common.get_query_text({"文本指令": "判断"}) == "判断"
    assert common.get_polygon_coords({"坐标": _box()}) == _box()
    assert common.get_polygon_coords({"边界": _box()}) == _box()


def test_iso_utc_and_chinese_rounding():
    """Parse both UTC suffixes and carry rounded tenths into the next day."""
    epoch = common.parse_iso_utc("2026-01-29T21:50:31Z")
    assert common.format_utc_cn(epoch) == "21时50分31秒"
    epoch = common.parse_iso_utc("2026-01-29T22:00:48.600+00:00")
    assert epoch == common.parse_iso_utc("2026-01-29T22:00:48.6Z")
    assert common.format_utc_cn(epoch) == "22时00分48.6秒"
    epoch = common.parse_iso_utc("2026-01-29T23:59:59.96Z")
    assert common.format_utc_cn(epoch, include_day=True) == "30日00时00分0秒"
    assert common.format_utc_cn(epoch) == "00时00分0秒"
    assert common.format_utc_cn(common.parse_iso_utc("2026-01-29T23:40:21.91Z"), True) == "29日23时40分21.9秒"
    assert common.format_duration_cn(3.98) == "4秒"
    assert common.format_duration_cn(59.96) == "60秒"
    assert common.format_duration_cn(3.06) == "3.1秒"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "gb18030"])
def test_csv_encoding_and_missing_cells(tmp_path, encoding):
    """Stream both encodings with quoted IDs, interleaved groups, and empty cells."""
    path = tmp_path / "tracks.csv"
    path.write_text(
        '航迹编号,时间戳,经度,纬度,高度,速度\n'
        '"测试,甲",2025-04-09T02:00:06Z,118,25,,215.889\n'
        '乙,2025-04-09T02:00:00.5Z,118.5,25.4,6254.4,\n'
        '"测试,甲",2025-04-09T02:00:00+00:00,119,26,-30.5,\n', encoding=encoding,
    )
    data = common.load_tracks_csv(path)
    assert list(data) == ["测试,甲", "乙"]
    group = data["测试,甲"]
    assert all(column.dtype == np.float64 and column.flags.c_contiguous for column in group.values())
    np.testing.assert_allclose(group["alt"], [np.nan, -30.5])
    np.testing.assert_allclose(group["spd"], [215.889, np.nan])
    assert group["ts_epoch"][0] - group["ts_epoch"][1] == 6.0
    assert data["乙"]["ts_epoch"][0] % 1 == 0.5


def test_submission_validation():
    """Require official answer fields, sample coverage, exact top_k, and valid ranks."""
    mcq = {"样本编号": "question", "结果": "B"}
    hit = {"序号": 1, "航迹编号": "flight-a"}
    retrieval = {"样本编号": "search", "结果": [hit, {"序号": 2, "航迹编号": "flight-b"}]}
    assert common.validate_submission([retrieval, mcq], ["question"], {"search": 2}, {"flight-a", "flight-b"}) == []
    errors = common.validate_submission(
        [{**mcq, "结果": "b"}, mcq, {"样本编号": "unknown"}, {"样本编号": []},
         {**retrieval, "结果": [{**hit, "序号": True}, {**hit, "序号": 2}, {"序号": 3, "航迹编号": []}]}],
        ["question", "missing-question"], {"search": 2}, {"flight-a", "flight-b"},
    )
    for failure in ("A/B/C/D", "duplicate 样本编号", "unexpected", "non-empty", "top_k=2", "序号 1",
                    "duplicate 航迹编号", "invalid 航迹编号", "missing 样本编号"):
        assert any(failure in error for error in errors)


def test_llm_simulation_and_required_environment(gateway, capsys):
    """Use offline simulation explicitly or by override and require env in live mode."""
    def forbidden_request(*args, **kwargs):
        """Fail the test if simulation or missing config leads to a request."""
        pytest.fail("network should be idle")

    gateway.setattr(llm, "urlopen", forbidden_request)
    assert llm.call_llm_json([], sample_id="first", simulate=True) == {"simulated": True}
    with pytest.raises(ValueError, match="LLM_BASE_URL, LLM_API_KEY, LLM_MODEL"):
        llm.call_llm_json([], sample_id="second")
    gateway.setenv("LLM_SIMULATE", "1")
    gateway.setenv("LLM_VERBOSE_LOG", "1")
    assert llm.call_llm_json([], sample_id="third") == {"simulated": True}
    with pytest.raises(ValueError, match="LLM_BASE_URL, LLM_API_KEY, LLM_MODEL"):
        llm.call_llm_json([], sample_id="fourth", simulate=False)
    output = capsys.readouterr().out
    assert output.count("[启动] 模型配置") == 1
    assert "[third] 模型配置" in output


def test_llm_request_json_and_masked_log(gateway, capsys):
    """Send env-only configuration, disable thinking, redact URL secrets, and parse the fenced answer."""
    gateway.setenv("LLM_BASE_URL", "https://user:urlsecret@test.invalid/v1/?token=querysecret")
    gateway.setenv("LLM_API_KEY", "example-secret")
    gateway.setenv("LLM_MODEL", "env-injected-model")
    messages = [{"role": "user", "content": "选择一项"}]

    def request_once(request, *, timeout):
        """Check the outbound payload and provide a well-formed completion."""
        assert request.full_url == "https://user:urlsecret@test.invalid/v1/chat/completions?token=querysecret"
        assert request.get_header("Authorization") == "Bearer example-secret"
        assert timeout == 7
        assert json.loads(request.data) == {
            "model": "env-injected-model", "messages": messages, "temperature": 0, "seed": 42,
            "max_tokens": 56, "stream": False, "chat_template_kwargs": {"enable_thinking": False},
        }
        return _response('<THINK>\n{"decoy": 0}\n</THINK>\n说明\n```json\n{"结果": "C"}\n```\n结束')

    gateway.setattr(llm, "urlopen", request_once)
    assert llm.call_llm_json(messages, sample_id="question", max_tokens=56, timeout=7) == {"结果": "C"}
    output = capsys.readouterr().out
    assert "example-secret" not in output
    assert "urlsecret" not in output
    assert "querysecret" not in output
    assert "<已设置，长度 14>" in output
    assert "env-injected-model" in output
    assert llm._extract_json_object('note [{"wrong":1}] then {"correct":{"x":2}} end') == {"correct": {"x": 2}}


@pytest.mark.parametrize(("template_status", "retry_status"), [(400, 429), (422, 503)])
def test_llm_template_fallback_backoff_and_json_repair(gateway, template_status, retry_status):
    """Cache rejected template options and separately retry transport and invalid JSON."""
    gateway.setenv("LLM_BASE_URL", "https://test.invalid/chat/completions")
    gateway.setenv("LLM_API_KEY", "token")
    gateway.setenv("LLM_MODEL", "fixture-model")
    requests, sleeps = [], []
    gateway.setattr(llm.time, "sleep", sleeps.append)

    def mock_request(request, *, timeout):
        """Inject a field rejection, three transient failures, and a malformed answer."""
        requests.append(json.loads(request.data))
        attempt = len(requests)
        if attempt == 1:
            raise HTTPError(request.full_url, template_status, "bad request", {},
                            io.BytesIO(b'unknown field chat_template_kwargs'))
        if attempt == 2:
            raise HTTPError(request.full_url, retry_status, "busy", {}, io.BytesIO())
        if attempt == 3:
            raise URLError("temporarily unavailable")
        if attempt == 4:
            raise TimeoutError
        if attempt == 5:
            return _response('<think>private reasoning</think> {"nested":{"decoy":1},}')
        return _response('output: {"fixed":true}')

    gateway.setattr(llm, "urlopen", mock_request)
    messages = [{"role": "user", "content": "Answer in JSON"}]
    assert llm.call_llm_json(messages, sample_id="first") == {"fixed": True}
    assert llm.call_llm_json(messages, sample_id="second") == {"fixed": True}
    assert len(requests) == 7
    assert sleeps == [0.5, 1, 2]
    assert "chat_template_kwargs" in requests[0] and all("chat_template_kwargs" not in request for request in requests[1:])
    assert requests[5]["messages"][1] == {"role": "assistant", "content": '{"nested":{"decoy":1},}'}
    assert "Repair" in requests[5]["messages"][2]["content"]
    assert requests[6]["messages"] == messages and len(messages) == 1


@pytest.mark.parametrize(("token_kwargs", "budget"), [({}, 2048), ({"max_tokens": 3072}, 3072)])
def test_llm_native_thinking_preserves_budget_and_json_repair(gateway, token_kwargs, budget):
    """Pass thinking settings through both attempts and keep reasoning out of repaired JSON."""
    gateway.setenv("LLM_BASE_URL", "https://test.invalid/v1")
    gateway.setenv("LLM_API_KEY", "fixture-token")
    gateway.setenv("LLM_MODEL", "fixture-model")
    requests = []

    def mock_request(request, *, timeout):
        requests.append(json.loads(request.data))
        if len(requests) == 1:
            return _response('{"decoy":0}</think> malformed')
        return _response('<think>{"decoy":1}</think> {"analysis":"核验完成","answer":"B"}')

    gateway.setattr(llm, "urlopen", mock_request)
    answer = llm.call_llm_json([], sample_id="thinking", enable_thinking=True, **token_kwargs)
    assert answer == {"analysis": "核验完成", "answer": "B"}
    assert len(requests) == 2
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert requests[0]["max_tokens"] == budget
    assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[1]["max_tokens"] == min(budget, 768)
    assert requests[1]["messages"][0]["content"] == "malformed"


def test_llm_batch_order(gateway):
    """Return batch results in input order regardless of worker count."""
    gateway.setenv("LLM_MAX_WORKERS", "2")
    assert llm.batch_execute(iter([3, 2, 1]), abs) == [3, 2, 1]
    assert llm.batch_execute([-3, 0, -1], abs, max_workers=1) == [3, 0, 1]


def test_cleaner_sorts_merges_and_preserves_invalid_measurements():
    """Merge duplicate fixes without overwriting measured or missing raw values."""
    alt = np.array([-5999.5, np.nan, -5999.5, -30.5, np.nan])
    spd = np.array([-945.2, 20.0, np.nan, np.nan, np.nan])
    track = _track([2, 0, 0, 0, 1], [0.0001, 0.0, 0.0, 0.0, 0.00005], alt=alt, spd=spd)
    np.testing.assert_array_equal(track.rel_t, [0, 1, 2])
    np.testing.assert_array_equal(track.alt, [-30.5, np.nan, -5999.5])
    np.testing.assert_array_equal(track.spd, [20.0, np.nan, -945.2])
    for mask in (track.alt_valid, track.spd_valid):
        assert mask.tolist() == [True, False, False]
    for mask in (track.alt_outlier, track.spd_outlier):
        assert mask.tolist() == [False, False, True]
    for mask in (track.alt_raw_valid, track.spd_raw_valid):
        assert mask.tolist() == [True, False, True]
    assert np.isnan(track.hdg).all()
    assert np.isnan(track.accel_ms2).all() and np.isnan(track.climb_rate_ms).all()
    assert alt.tolist()[0] == -5999.5 and spd.tolist()[0] == -945.2


def test_json_heading_unwrap_and_precision():
    """Retain JSON subsecond times, optional headings, and signed turn rates."""
    track = clean_track_from_json({
        "航迹编号": "with-headings", "起始时间": "2026-01-29T21:50:30Z",
        "点位序列": [
            {"时间戳": 2.1, "经度": 0.001, "纬度": 0, "航向角": 355},
            {"时间戳": 0.1, "经度": 0, "纬度": 0, "航向角": 355},
            {"时间戳": 1.1, "经度": 0.0005, "纬度": 0},
            {"时间戳": 1.1, "经度": 0.0005, "纬度": 0, "航向角": 5},
        ],
    })
    np.testing.assert_array_equal(track.rel_t, [0.1, 1.1, 2.1])
    np.testing.assert_array_equal(track.hdg, [355.0, 5.0, 355.0])
    np.testing.assert_allclose(track.turn_rate_dps, [np.nan, 10, -10])
    np.testing.assert_allclose(track.derived_hdg_deg, [np.nan, 90, 90])
    assert track.hdg_valid.all() and np.isnan(track.alt).all()


def test_cleaner_isolated_spikes_and_ground_anchors():
    """Flag teleports and transient sensor jumps while deriving across clean fixes."""
    track = _track([0, 1, 2], [0, 30, 0.001], alt=[0, 3500, 5], spd=[20, 350, 30])
    for mask in (track.pos_outlier, track.alt_outlier, track.spd_outlier):
        assert mask.tolist() == [False, True, False]
    assert track.alt[1] == 3500 and track.spd[1] == 350 and track.lon[1] == 30
    np.testing.assert_allclose(track.dt, [np.nan, np.nan, 2])
    np.testing.assert_allclose(track.climb_rate_ms, [np.nan, np.nan, 2.5])
    np.testing.assert_allclose(track.accel_ms2, [np.nan, np.nan, 5.0])
    assert track.x_m[0] == track.y_m[0] == 0 and np.isnan(track.x_m[1])
    assert track.takeoff_anchor == (0, 0) and track.landing_anchor == (0.001, 0) and track.same_airport


@pytest.mark.parametrize("operation", ["departure", "arrival", "airborne"])
def test_airport_anchors_require_ground_on_the_corresponding_side(operation):
    t = np.arange(8) * 20.
    lon = np.arange(t.size) * .003
    alt = np.array([-152., -15., 0., 180., 300., 450., 550., 640.])
    spd = np.array([0., 8., 22., 58., 62., 65., 66., 67.])
    if operation == "arrival":
        lon, alt, spd = lon[::-1], alt[::-1], spd[::-1]
    elif operation == "airborne":
        alt[:3] = [99., 110., 140.]
        spd[:3] = [30., 34., 50.]
    track = _track(t, lon, alt=alt, spd=spd)
    assert track.takeoff_anchor == ((lon[0], 0.) if operation == "departure" else None)
    assert track.landing_anchor == ((lon[-1], 0.) if operation == "arrival" else None)
    assert not track.same_airport


@pytest.mark.parametrize("spoof", [[5, 6, 7, 8, 9], [5, 6, 8, 9, 10]])
def test_cleaner_rejects_five_fix_teleport_without_losing_real_fixes(spoof):
    t = np.arange(18) * 20.
    lon = np.degrees(110. * t / 6_371_008.8)
    lon[spoof] += 20.
    track = clean_track_from_json({
        "航迹编号": "teleport", "起始时间": "2026-01-29T21:50:30Z",
        "点位序列": [{"时间戳": time, "经度": x, "纬度": 0., "高度": 6300., "速度": 110.}
                 for time, x in zip(t, lon, strict=True)],
    })
    np.testing.assert_array_equal(np.flatnonzero(track.pos_outlier), spoof)
    np.testing.assert_array_equal(track.lon, lon)
    np.testing.assert_allclose(track.ground_speed_ms[~track.pos_outlier][1:], 110.)


@pytest.mark.parametrize("positions", [(0,), (0, 1), (6,), (6, 7), (13, 14), (14,)])
@pytest.mark.parametrize("altitude_pulse", [6000., -6000.])
def test_cleaner_rejects_brief_altitude_speed_and_position_pulses(positions, altitude_pulse):
    """Reject interior and edge pulses at eight-second cadence without rewriting fixes."""
    t = np.arange(15)*8.
    spikes = np.isin(np.arange(len(t)), positions)
    alt, spd = 6600. + 2.*t + spikes*altitude_pulse, 29.6 + spikes*220.
    lon = np.degrees(29.6*t/6_371_008.8) + spikes*.65
    cleaned = _track(t, lon, alt=alt, spd=spd)
    for outliers in (cleaned.alt_outlier, cleaned.spd_outlier, cleaned.pos_outlier):
        np.testing.assert_array_equal(outliers, spikes)
    np.testing.assert_array_equal(cleaned.alt_valid, ~spikes)
    np.testing.assert_array_equal(cleaned.spd_valid, ~spikes)
    for actual, original in ((cleaned.alt, alt), (cleaned.spd, spd), (cleaned.lon, lon)):
        np.testing.assert_array_equal(actual, original)


def test_cleaner_rejects_speed_pulse_at_long_adsb_cadence():
    """Use the corroborated return for interior speed pulses at 24-second cadence."""
    t = np.arange(12)*24.
    spd = np.full(t.size, 110.)
    spd[5:7] += 220.
    cleaned = _track(t, np.degrees(110.*t/6_371_008.8), alt=np.full(t.size, 3000.), spd=spd)
    np.testing.assert_array_equal(np.flatnonzero(cleaned.spd_outlier), [5, 6])


def test_cleaner_rejects_adjacent_altitude_pulses_with_opposite_signs():
    """Recognize a return to baseline after a pair of opposite-sign sensor failures."""
    t = np.arange(15)*8.
    alt = np.full(t.size, 7000.)
    alt[5:7] += [6000., -6000.]
    cleaned = _track(t, np.zeros(t.size), alt=alt)
    np.testing.assert_array_equal(np.flatnonzero(cleaned.alt_outlier), [5, 6])
    np.testing.assert_array_equal(cleaned.alt, alt)


@pytest.mark.parametrize(("motion", "expected"), [(0., []), (6., []), (11., [0, 5, 6]), (29.6, [0, 5, 6])])
def test_cleaner_corroborates_motion_before_rejecting_zero_speed(motion, expected):
    """Preserve zero-speed ground readings and mask only corroborated moving dropouts."""
    t = np.arange(15)*8.
    spd = np.full(t.size, 29.6 if motion > 8. else motion)
    spd[[0, 5, 6]] = 0.
    cleaned = _track(t, np.degrees(motion*t/6_371_008.8), spd=spd)
    np.testing.assert_array_equal(np.flatnonzero(cleaned.spd_outlier), expected)
    np.testing.assert_array_equal(cleaned.spd, spd)
    assert cleaned.spd_valid.sum() == t.size - len(expected)


def test_cleaner_preserves_three_fix_rule_violations_and_a_sustained_step():
    """Retain sustained out-of-rule values even when their transitions are abrupt."""
    t = np.arange(16)*8.
    alt, spd = np.full(t.size, 300.), np.full(t.size, 35.)
    alt[5:8], spd[5:8] = 6300., 255.
    alt[11:], spd[11:] = 4200., 105.
    track = _track(t, np.full(t.size, .001), alt=alt, spd=spd)
    assert track.alt_valid.all() and track.spd_valid.all()
    stats = geo.evaluate_region_rules(track, [_region()], {"a": {"altitude_range": (100., 500.), "speed_max": 100.}})["regions"]["a"]
    assert stats["altitude_max"]["value"] == 6300. and stats["speed_max"]["value"] == 255.
    assert stats["altitude_violation_seconds"] > 48. and stats["speed_violation_seconds"] > 48.


def test_exact_crossing_and_skipped_position():
    """Get sub-sample entry and exit times by connecting the usable fixes."""
    intervals = geo.compute_polygon_intervals(
        np.array([0.0, 0.5, 1.0]), np.array([-0.001, 40, 0.009]), np.zeros(3), _box(),
        pos_outlier=np.array([False, True, False]),
    )
    assert len(intervals) == 1
    left, right, entered = intervals[0]
    assert (left, right) == pytest.approx((0.1, 0.3), abs=1e-12)
    assert entered is True


def test_locate_regions_interpolates_across_outlier_in_input_order():
    """Interpolate both coordinates across a rejected fix and test each polygon in order."""
    track = _track([0, 1, 4], [0, 30, 0.004], lat=[0, 20, 0.002])
    regions = [
        {"区域编号": "z", "边界": _box()},
        _region("unvisited", _box(left=0.005, right=0.006)),
        _region("a"),
    ]
    assert track.pos_outlier.tolist() == [False, True, False]
    location = geo.locate_regions_at_rel_time(track, regions, 1)
    assert location == {
        "rel_t": 1.0, "time_utc": "21时50分31秒", "inside_regions": ["z", "a"],
        "lon": 0.001, "lat": 0.0005,
    }
    outside = geo.locate_regions_at_rel_time(track, regions, 4.0)
    assert outside["inside_regions"] == []
    assert (outside["lon"], outside["lat"]) == (0.004, 0.002)


def test_locate_regions_includes_boundary_at_exact_fix():
    """Include a fix on the closed polygon boundary even for brief point contact."""
    track = _track([0, 1, 2], [-0.001, 0.0, -0.001])
    location = geo.locate_regions_at_rel_time(track, [_region()], 1.0)
    assert location["inside_regions"] == ["a"]
    assert (location["lon"], location["lat"]) == (0.0, 0.0)


def test_locate_regions_with_one_usable_fix():
    """A lone usable fix provides a position only at its own timestamp."""
    track = _track([0, 1, 2], [np.nan, 0.001, np.nan])
    regions = [_region()]
    assert geo.locate_regions_at_rel_time(track, regions, 1) == {
        "rel_t": 1.0, "time_utc": "21时50分31秒", "inside_regions": ["a"],
        "lon": 0.001, "lat": 0.0,
    }
    assert geo.locate_regions_at_rel_time(track, regions, 1.5) == {
        "rel_t": 1.5, "time_utc": "21时50分31.5秒", "inside_regions": [],
        "lon": None, "lat": None,
    }


@pytest.mark.parametrize(("query", "utc"), [(0.0, "21时50分30秒"), (3.0, "21时50分33秒")])
def test_locate_regions_outside_usable_span(query, utc):
    """Keep the query time and report unavailable coordinates before or after usable fixes."""
    track = _track([0, 1, 2, 3], [np.nan, 0.001, 0.001, np.nan])
    assert geo.locate_regions_at_rel_time(track, [_region()], query) == {
        "rel_t": query, "time_utc": utc, "inside_regions": [], "lon": None, "lat": None,
    }


def test_region_start_inside_and_window_clipping():
    """Count dwell and exits for continued visits and keep the real exit time."""
    track = _track([0, 2, 4], [0.0005, 0.0005, 0.0025])
    regions = [_region(coords=_box(right=0.001))]
    all_stats = geo.analyze_regions_for_track(track, regions)["regions"]["a"]
    assert all_stats["visited"] is True
    assert all_stats["inside_at_window_start"] is True and all_stats["window_start_utc"] is None
    assert all_stats["outside_entry_count"] == 0 and all_stats["entry_times_rel"] == []
    assert all_stats["exit_times_rel"] == [2.5]
    assert all_stats["dwell_seconds"] == 2.5
    stats = geo.analyze_regions_for_track(track, regions, (1.0, 3.0))["regions"]["a"]
    assert stats["intervals_rel"] == [(1.0, 2.5, False)]
    assert stats["inside_at_window_start"] is True and stats["window_start_utc"] == "21时50分31秒"
    assert stats["dwell_seconds"] == 1.5 and stats["exit_times_rel"] == [2.5]
    cut = geo.analyze_regions_for_track(track, regions, (1.0, 2.0))["regions"]["a"]
    assert cut["exit_times_rel"] == [] and cut["dwell_seconds"] == 1.0
    after = geo.analyze_regions_for_track(track, regions, (3.0, 4.0))["regions"]["a"]
    assert after["visited"] is False and after["inside_at_window_start"] is False
    assert after["window_start_utc"] == "21时50分33秒"


def test_region_continues_to_last_fix_and_entry_at_window_start():
    """Suppress entry at the closed window start and exit at an inside final fix."""
    track = _track([0, 1, 2], [-0.001, 0.0, 0.001])
    region = _region()
    full = geo.analyze_regions_for_track(track, [region])["regions"]["a"]
    assert full["intervals_rel"] == [(1.0, 2.0, True)] and full["exit_times_rel"] == []
    assert full["inside_at_window_start"] is False and full["window_start_utc"] is None
    clipped = geo.analyze_regions_for_track(track, [region], (1.0, 2.0))["regions"]["a"]
    assert clipped["intervals_rel"] == [(1.0, 2.0, False)] and clipped["entry_times_rel"] == []
    assert clipped["inside_at_window_start"] is True and clipped["window_start_utc"] == "21时50分31秒"


def test_region_uses_first_usable_fix_only_for_implicit_window():
    """Use the first usable fix for the whole track and honor explicit earlier starts."""
    track = _track([0, 1, 2], [np.nan, 0.001, 0.001])
    regions = [_region()]
    full = geo.analyze_regions_for_track(track, regions)["regions"]["a"]
    explicit = geo.analyze_regions_for_track(track, regions, (0.0, 2.0))["regions"]["a"]
    assert full["inside_at_window_start"] is True
    assert explicit["visited"] is True and explicit["inside_at_window_start"] is False
    assert explicit["outside_entry_count"] == 0


def test_window_starts_at_visit_end():
    """A visit ending at the window start covers that instant with zero remaining dwell."""
    track = _track([0, 2], [0.001, 0.003], start="2026-01-29T01:01:50Z")
    stats = geo.analyze_regions_for_track(track, [_region()], (1, 2))["regions"]["a"]
    assert stats["window_start_utc"] == "01时01分51秒"
    assert stats["inside_at_window_start"] is True
    assert stats["outside_entry_count"] == 0
    assert stats["dwell_seconds"] == 0


def test_location_and_window_start_include_day_on_cross_day_track():
    """Format location and window starts with calendar days across UTC midnight."""
    track = _track([0, 3], [0.001, 0.001], start="2026-01-29T23:59:59Z")
    regions = [_region()]
    assert geo.locate_regions_at_rel_time(track, regions, 0.5)["time_utc"] == "29日23时59分59.5秒"
    assert geo.locate_regions_at_rel_time(track, regions, 1.5)["time_utc"] == "30日00时00分0.5秒"
    stats = geo.analyze_regions_for_track(track, regions, (1.5, 2.0))["regions"]["a"]
    assert stats["inside_at_window_start"] is True
    assert stats["window_start_utc"] == "30日00时00分0.5秒"


def test_concave_polygon_multiple_crossings_in_one_segment():
    """Keep each inside component of the intersection with a concave polygon."""
    polygon = [(0, 0), (1, 0), (1, 2), (3, 2), (3, 0), (4, 0), (4, 3), (0, 3)]
    intervals = geo.compute_polygon_intervals(np.array([0, 6]), np.array([-1, 5]), np.array([1, 1]), polygon)
    assert intervals == [(1.0, 2.0, True), (4.0, 5.0, True)]


def test_boundary_travel_tangency_and_stationary_fix():
    """Distinguish travel along a boundary from an instantaneous moving tangency."""
    polygon = _box(left=0, right=2, bottom=0, top=2)
    assert geo.compute_polygon_intervals([0, 3, 4], [-1, 2, 3], [0, 0, 0], polygon) == [(1, 3, True)]
    assert geo.compute_polygon_intervals([0, 2], [-1, 1], [1, -1], polygon) == []
    assert geo.compute_polygon_intervals([0, 2], [0, 0], [0, 0], polygon) == [(0, 2, False)]
    assert geo.compute_polygon_intervals([7], [0], [0], polygon) == [(7, 7, False)]


def test_merge_microsecond_gap():
    """Merge intervals across tiny time gaps within the requested tolerance."""
    times = [0, 1, 1.0000004, 1.0000008, 2]
    assert geo.compute_polygon_intervals(times, [1, 0, -1, 0, 1], [0] * 5, _box(right=2)) == [(0, 2, False)]


def test_cross_day_timestamps_and_rounded_tie_breaking():
    """Use day prefixes everywhere and break rounded entry ties by input order."""
    track = _track([0, 1, 2], [-0.001, 0.009, -0.001], start="2026-01-29T23:59:59.8Z")
    regions = [_region("z", _box(left=0.0000002)), _region("a", _box(left=0.0000001))]
    analysis = geo.analyze_regions_for_track(track, regions)
    assert analysis["entry_order"] == ["z", "a", "z", "a"]
    stats = analysis["regions"]["a"]
    assert stats["entry_times_rel"] == pytest.approx([0.10001, 1.7])
    assert stats["entry_times_utc"] == ["29日23时59分59.9秒", "30日00时00分1.5秒"]
    assert stats["exit_times_utc"] == ["30日00时00分0.1秒", "30日00时00分1.7秒"]


def test_dwell_accounting_uses_displayed_edge_tenths():
    """Expose both continuous dwell and the sum from rounded entry and exit clocks."""
    track = _track([0, 1], [-0.00044, 0.00956], start="2026-01-29T23:59:59.9Z")
    region = _region(coords=_box(left=0.00002, right=0.00102))
    stats = geo.analyze_regions_for_track(track, [region])["regions"]["a"]
    assert stats["dwell_seconds"] == pytest.approx(0.1)
    assert stats["display_dwell_seconds"] == pytest.approx(0.1)
    region = _region(coords=_box(left=0.00002, right=0.00112))
    stats = geo.analyze_regions_for_track(track, [region])["regions"]["a"]
    assert stats["dwell_seconds"] == pytest.approx(0.11)
    assert stats["display_dwell_seconds"] == pytest.approx(0.2)


def test_llm_rejects_overflowing_json_float():
    """Treat exponent overflow as an invalid response before JSON serialization."""
    with pytest.raises(ValueError):
        llm._extract_json_object('{"confidence":1e400}')


def test_region_rules_inclusive_limits_and_missing_values():
    """Integrate threshold crossings without bridging missing speed or altitude."""
    rules = geo.parse_region_rules_text(
        "[区域规则]\n区域a：\n规则 1. 速度不得超过 100 m/s（等于上限算满足）\n"
        "规则 2. 高度须在 100 至 200 米内（含端点）\n区域 b:\n速度 <= 200\n高度范围 [-30.5, 300]\n"
        "\n[题目内容]\n区域c：速度不得超过 4 m/s"
    )
    assert rules == {"a": {"speed_max": 100, "altitude_range": (100, 200)},
                     "b": {"speed_max": 200, "altitude_range": (-30.5, 300)}}
    track = _track(
        np.arange(9), [0.001] * 9, spd=[100, 100, 120, np.nan, 120, 120, 100, 120, 100],
        alt=[100, 200, 300, np.nan, 50, 50, 100, 200, 200],
    )
    stats = geo.evaluate_region_rules(track, [_region()], rules)["regions"]["a"]
    assert stats["speed_violation_intervals_rel"] == [(1, 2), (4, 6), (6, 8)]
    assert stats["speed_violation_seconds"] == 5
    assert stats["altitude_violation_intervals_rel"] == [(1, 2), (4, 6)]
    assert stats["altitude_violation_seconds"] == 3
    assert stats["altitude_min"] == {
        "value": 50, "time_rel": 4, "time_utc": "21时50分34秒", "visit_index": 0, "visit_fraction": 0.5,
    }
    assert stats["altitude_max"]["visit_fraction"] == 0.25
    assert stats["speed_min"]["time_rel"] == 0 and stats["speed_max"]["time_rel"] == 2


def test_rule_threshold_interpolates_only_inside_dwell():
    """Intersect a linear speed threshold crossing with the geometric visit."""
    track = _track([0, 10], [-0.001, 0.003], spd=[0, 200])
    stats = geo.evaluate_region_rules(track, [_region()], {"a": {"speed_max": 100}})["regions"]["a"]
    assert stats["intervals_rel"] == [(2.5, 7.5, True)]
    assert stats["speed_violation_intervals_rel"] == [(5, 7.5)]
    assert stats["speed_violation_seconds"] == 2.5
    assert stats["speed_min"] is None and stats["altitude_max"] is None


def test_spatial_index_bad_fixes_empty_tracks_and_inclusive_bounds():
    """Filter boxes using usable fixes, and store only valid summary observations."""
    tracks = [
        _track([0, 1, 2], [-0.001, 30, 0.0], alt=[-30.5, -5999.5, 30], spd=[3, -945.2, np.nan], track_id="near"),
        _track([0, 1], [30, 30.001], track_id="far"),
        _track([], [], track_id="empty"),
        _track([0, 1], [0.001, 0.002], lat=[2, 2], track_id="north"),
    ]
    index = geo.TrackSpatialIndex(tracks)
    np.testing.assert_array_equal(index.query_polygon_candidates(_box()), [0])
    np.testing.assert_array_equal(index.query_polygon_candidates(_box(left=30, right=30.002)), [1])
    assert index.track_ids == ("near", "far", "empty", "north")
    assert index.max_lon[0] == 0 and np.isnan(index.min_lon[2])
    assert index.alt_min[0] == -30.5 and index.alt_max[0] == 30 and index.spd_min[0] == index.spd_max[0] == 3
    assert index.end_epoch[0] - index.start_epoch[0] == 2
