"""Unit and real-data contract tests for Phase 3 Task 1 multi-type solver."""

from pathlib import Path
import json
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import common
import neural_segmenter as ns
import task1_solver as t1
from track_cleaner import clean_track_from_arrays, clean_track_from_json


class _DummySegmenter:
    """Minimal fast stub segmenter for deterministic unit tests."""

    def segment_track(self, track, keep_frame_probs=False):
        t0 = float(track.rel_t[0]) if track.rel_t.size else 0.0
        t1 = float(track.rel_t[-1]) if track.rel_t.size else 100.0
        mid = 0.5 * (t0 + t1)
        return {
            "track_id": track.track_id,
            "track_embedding": np.zeros(128, dtype=np.float32),
            "alt_segments": [
                {"label": "爬升", "start_rel_t": t0, "end_rel_t": mid, "duration_s": mid - t0, "confidence": 0.9, "second_label": "巡航保持", "second_prob": 0.08},
                {"label": "巡航保持", "start_rel_t": mid, "end_rel_t": t1, "duration_s": t1 - mid, "confidence": 0.92, "second_label": "下降", "second_prob": 0.05},
            ],
            "spd_segments": [
                {"label": "加速", "start_rel_t": t0, "end_rel_t": mid, "duration_s": mid - t0, "confidence": 0.88, "second_label": "速度保持", "second_prob": 0.1},
                {"label": "速度保持", "start_rel_t": mid, "end_rel_t": t1, "duration_s": t1 - mid, "confidence": 0.91, "second_label": "减速", "second_prob": 0.06},
            ],
            "planar_segments": [
                {"label": "起飞", "start_rel_t": t0, "end_rel_t": mid, "duration_s": mid - t0, "confidence": 0.85, "second_label": "直线飞行", "second_prob": 0.12},
                {"label": "直线飞行", "start_rel_t": mid, "end_rel_t": t1, "duration_s": t1 - mid, "confidence": 0.95, "second_label": "跑道巡逻", "second_prob": 0.03},
            ],
        }

    def segment_tracks_batch(self, tracks, batch_size=64, keep_frame_probs=False):
        return [self.segment_track(t, keep_frame_probs=keep_frame_probs) for t in tracks]


def _fixture_track():
    times = np.arange(11) * 20.
    return clean_track_from_arrays(
        "phase_b", common.parse_iso_utc("2025-03-15T09:00:00Z") + times,
        116. + times / 10000, np.full(11, 39.), 3000. + times, 100. + times / 10,
    )


@pytest.mark.parametrize(("stem", "head", "profile_fields", "kinematics"), [
    ("观察高度变化，选择正确顺序。", "alt", {"t", "alt"}, {"delta_alt", "step_count_alt"}),
    ("辨别速度层序列。", "spd", {"t", "spd"}, {"delta_spd", "step_count_spd"}),
    ("观察平面航迹，选择正确顺序。", "planar", {"t", "x_m", "y_m"}, {"straightness"}),
])
def test_single_layer_prompt_contains_only_the_requested_axis(stem, head, profile_fields, kinematics):
    track = _fixture_track()
    text = stem + "\nA. 爬升\nB. 加速\nC. 起飞\nD. 下降"
    subtype, evidence, _ = t1.build_task1_evidence(
        {"文本查询": text}, track, _DummySegmenter().segment_track(track),
    )
    assert subtype == "1B"
    _, user = t1._BUILDERS[subtype](text, evidence)
    payload = json.loads(user["content"].split("\n核验证据（JSON）\n")[1])
    expected_keys = {
        "predicted_sequence", f"{head}_segments", "profile_10pts",
        "option_alignment_cost", "min_cost_options", "parsed_option_sequences",
    }
    if head in ("alt", "spd"):
        expected_keys.add("edge_fixes")
    else:
        expected_keys.update({"blocks_5", "dp_alignment_cost", "stage_physical_profile"})
    assert set(payload) == expected_keys
    assert len(payload["profile_10pts"]) == 10
    assert all(set(row) == profile_fields and row["t"] in track.rel_t for row in payload["profile_10pts"])
    rows = payload[f"{head}_segments"]
    assert len(rows) == 2
    assert {"start_rel_t", "end_rel_t", "confidence", "label"} | kinematics <= rows[0].keys()
    other_kinematics = set().union(*(keys for axis, keys in t1._SEQ_KINEMATICS.items() if axis != head))
    assert not rows[0].keys() & other_kinematics


def test_joint_evidence_uses_aligned_three_head_timeline():
    track = _fixture_track()
    sem = _DummySegmenter().segment_track(track)
    sem["phase_segments"] = [{"label": "着陆", "start_rel_t": 40., "end_rel_t": 160.}]
    text = "综合观察三个维度的变化，选择联合状态。\nA. 加速爬升\nB. 定速平飞\nC. 减速下降\nD. 定速起飞"
    _, evidence, _ = t1.build_task1_evidence({"文本查询": text}, track, sem)
    assert set(evidence) == {
        "joint_timeline", "blocks_8", "early_blocks_4",
        "option_alignment_cost", "min_cost_options", "parsed_option_sequences",
        "dp_alignment_cost", "stage_physical_profile",
    }
    first, second = evidence["joint_timeline"]
    assert (first["end_rel_t"], second["start_rel_t"]) == (100., 100.)
    assert (first["planar"], first["alt"], first["spd"]) == ("起飞", "爬升", "加速")


def test_short_answer_prompt_preserves_long_options_and_small_evidence_tables():
    clause = "区域a的高度违规时间比超速时间更长，并在盘旋前出现。"
    question = "\n".join(f"{key}. {clause * 16}" for key in "ABCD")
    rows = [{"label": "巡航保持", "t": i} for i in range(12)]
    system, user = t1.prompts.build_task1_seq_messages(question, {"short": rows[:5], "long": rows})
    contract = json.loads(system["content"].split("格式为")[1].split("。")[0])
    assert list(contract) == ["answer"]
    original, encoded = user["content"].split("\n核验证据（JSON）\n")
    assert original == question
    payload = json.loads(encoded)
    assert payload["short"] == rows[:5]
    assert payload["long"] == {"列": ["label", "t"], "行": [["巡航保持", i] for i in range(12)]}


def test_region_phase_head_coverage_and_cross_region_chronology():
    track = _fixture_track()
    sem = _DummySegmenter().segment_track(track)

    def run(label, start, end):
        return {"label": label, "start_rel_t": start, "end_rel_t": end,
                "duration_s": end - start, "confidence": 0.9}

    sem["phase_segments"] = [run("航路下降", 0., 80.), run("航路巡航", 80., 140.), run("着陆", 140., 200.)]
    sem["planar_segments"] = [run("八字绕飞", 0., 60.), run("盘旋绕飞", 60., 200.)]

    def region(start, end, speeds, altitudes):
        return dict(visited=True, dwell_seconds=end - start, intervals_rel=[(start, end, True)],
                    speed_violation_seconds=sum(b - a for a, b in speeds), speed_violation_intervals_rel=speeds,
                    altitude_violation_seconds=sum(b - a for a, b in altitudes), altitude_violation_intervals_rel=altitudes,
                    speed_min={"value": 108., "time_rel": 80., "visit_index": 0, "visit_fraction": .4} if start < 80 else None,
                    speed_max=None, altitude_min=None, altitude_max=None)

    regions = {"a": region(20., 160., [(25., 35.), (130., 150.)], [(20., 120.), (140., 160.)]),
               "b": region(100., 180., [(115., 125.)], [])}
    with patch.object(t1.geo_engine, "evaluate_region_rules", return_value={"regions": regions}):
        evidence = t1._region_rules(track, sem, [], "区域a和区域b")
    a, b = evidence["regions"]["a"], evidence["regions"]["b"]
    assert a["longer_violation"] == "altitude" and b["longer_violation"] == "speed"
    assert a["speed_min"]["flight_phase"] == "航路巡航"
    assert a["speed_min"]["maneuver"] == "盘旋绕飞"
    descending, cruising, landing = a["visits"][0]["phases"]
    assert (descending["flight_phase"], cruising["flight_phase"], landing["flight_phase"]) == ("航路下降", "航路巡航", "着陆")
    assert [row["maneuver"] for row in descending["maneuvers"]] == ["八字绕飞", "盘旋绕飞"]
    assert descending["altitude_violation"] == {"overlap_s": 60., "full_coverage": True,
        "intersections": [{"interval_index": 0, "overlap_s": 60., "full_coverage": True}]}
    assert cruising["altitude_violation"]["overlap_s"] == 40.
    assert cruising["altitude_violation"]["full_coverage"] is False
    assert landing["speed_violation"]["overlap_s"] == 10.
    timing = evidence["cross_region_timing"]
    assert timing["earlier_first_speed_violation"] == [{"regions": ["a", "b"], "earlier_region": "a"}]
    assert [(row["first_rel_t"], row["first_utc"]) for row in timing["first_speed_violations"]] == [
        (25., "15日09:00:25"), (115., "15日09:01:55")]
    assert [(row["region"], row["time_rel"], row["time_utc"]) for row in timing["phase_switches"]] == [
        ("a", 80., "15日09:01:20"), ("a", 140., "15日09:02:20"), ("b", 140., "15日09:02:20")]
    assert t1._longer_violation(0., 0.) == "none"
    assert t1._longer_violation(10., 10.) == "equal"
    narrative = t1._window_card(track, sem, t1._flight_phases(sem, 0., 200.), 80., 120.)
    assert narrative["speed_min"]["flight_phase"] == "航路巡航"
    assert narrative["altitude_max"]["maneuver"] == "盘旋绕飞"


def test_closed_layer_sequence_ignores_other_heads():
    """Compare option tokens against only the named layer, including repeated labels."""
    spd = [
        {"label": "减速", "duration_s": 300.},
        {"label": "速度保持", "duration_s": 300.},
        {"label": "减速", "duration_s": 300.},
    ]
    evidence = {"spd_segments": spd, "planar_segments": [{"label": "起飞", "duration_s": 999.}]}
    options = {"A": "加速—速度保持—减速", "B": "减速—速度保持—减速", "C": "减速—减速", "D": "速度保持—减速"}
    assert t1._fallback_choice("1B", options, evidence) == "B"


def test_joint_sequence_matches_simultaneous_states():
    """Use joint state boundaries to distinguish options with the same head-wise ordering."""
    evidence = {"joint_timeline": [
        {"start_rel_t": 0., "end_rel_t": 300., "planar": "直线飞行", "alt": "巡航保持", "spd": "加速"},
        {"start_rel_t": 300., "end_rel_t": 600., "planar": "盘旋绕飞", "alt": "爬升", "spd": "速度保持"},
    ]}
    options = {"A": "定速平飞 → 加速盘旋爬升", "B": "加速平飞 → 定速盘旋爬升",
               "C": "加速爬升 → 定速盘旋", "D": "加速盘旋 → 定速直线爬升"}
    assert t1._fallback_choice("1B", options, evidence) == "B"


def test_llm_client_rescue_timeout_not_clamped_to_120():
    """Truncated <think> rescue uses a generous non-thinking timeout instead of 120s."""
    import llm_client as lc

    seen = []
    def _fake_req(endpoint, api_key, payload, timeout, *, enable_thinking):
        seen.append((timeout, enable_thinking, payload["max_tokens"]))
        if len(seen) == 1:
            return "<think>reasoning cut off before closing"
        return '{"analysis":"ok","answer":"B","confidence":0.9}'

    with patch.dict("os.environ", {"LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_API_KEY": "k", "LLM_MODEL": "m"}):
        with patch.object(lc, "_request_content", side_effect=_fake_req):
            out = lc.call_llm_json([{"role": "user", "content": "hi"}], sample_id="t1", max_tokens=1536, timeout=900, enable_thinking=True)
    assert out["answer"] == "B"
    assert seen[0] == (900, True, 1536)
    assert seen[1][0] == 600.0 and seen[1][1] is False and seen[1][2] == 768


def _observed_track(times, altitude, speed, *, start="2025-02-01T19:00:00Z", lon=None):
    times = np.asarray(times, dtype=float)
    return clean_track_from_arrays(
        "observed", common.parse_iso_utc(start) + times, times / 10000 if lon is None else lon,
        np.zeros(times.size), altitude, speed,
    )


def test_narrative_speed_scales_and_motion_gated_turns():
    track = _observed_track(np.arange(6) * 20., [0., 0., 0., np.nan, 0., 0.],
                            [0., 0., 1250., np.nan, 0., 0.], lon=np.zeros(6))
    track.hdg[:] = [10., 165., 350., 225., 20., 115.]
    track.hdg_valid[:] = True
    sem = _DummySegmenter().segment_track(track)
    parked = t1._window_card(track, sem, [], 0., 100.)
    assert parked["net_turn_deg"] == parked["abs_turn_deg"] == 0.
    assert parked["hdg_start"] is None
    assert parked["spd_outlier_count"] == 1 and parked["missing_spd_count"] == 1
    assert parked["mean_accel_ms2"] == 0.

    moving = _fixture_track()
    sem = _DummySegmenter().segment_track(moving)
    card = t1._window_card(moving, sem, [], 0., 200.)
    assert card["spd_start"] == 100. and card["spd_kmh_start"] == 360.
    assert card["spd_kmh_end"] == card["spd_kmh_max"] == 432.
    assert card["mean_accel_ms2"] == pytest.approx(.1)
    assert t1._compact_window(card)["speed_max"][2] == "15日09:03:20"
    evidence = t1._narrative(moving, sem, {})
    assert evidence["global"]["spd_max"] == {"ms": 120., "kmh": 432., "rel_t": 200., "utc": "15日09:03:20"}
    system, _ = t1.prompts.build_task1_narrative_messages("速度与转角", evidence)
    assert "km/h（=3.6×m/s）" in system["content"]
    assert "垂直升降速率为m/s" in system["content"]
    assert "正转角(+)=右转/顺时针，负转角(-)=左转/逆时针" in system["content"]


def test_negative_ground_milestones_ignore_flickers_and_include_utc():
    times = [0, 10, 20, 30, 31, 40, 55, 70, 80, 110, 160, 190, 205, 220, 240, 250, 280]
    alt = [-152, -15, 0, 0, 60, 0, 0, 15, 190, 320, 600, 350, 190, 10, -15, 0, 0]
    speed = [0, 0, 0, 0, 0, 10, 12, 20, 60, 65, 75, 65, 60, 48, 15, 0, 0]
    lon = np.where(np.array(times) <= 31, 0., np.minimum(times, 250.) / 10000)
    track = _observed_track(times, alt, speed, lon=lon)
    milestones = t1._ground_milestones(track)
    assert milestones == {"park": [[0., 31.], [250., 280.]], "taxi": [[40., 70.], [220., 240.]],
                          "liftoff": [70., 80.], "touchdown": [205., 220.]}
    summary = t1._narrative(track, _DummySegmenter().segment_track(track), {})["global"]
    assert summary["ground_milestones_utc"]["liftoff"] == ["01日19:01:10", "01日19:01:20"]
    assert summary["ground_milestones_utc"]["touchdown"] == ["01日19:03:25", "01日19:03:40"]
    inbound = _observed_track(times[8:], alt[8:], speed[8:], lon=lon[8:])
    assert t1._ground_milestones(inbound)["liftoff"] is None
    assert t1._ground_milestones(inbound)["touchdown"] is not None


def test_mentioned_windows_resolve_semicolons_rollover_durations_and_track_end():
    track = _observed_track(np.arange(0., 601., 40.), np.zeros(16), np.full(16, 10.),
                            start="2025-02-01T23:58:00Z")
    options = {
        "A": "23时59分0秒前后速度回升；00时00分40秒进入平飞；00时02分0秒至轨迹结束继续平飞。",
        "B": "00时03分0秒至00时04分0秒约23时59分0秒保持速度。",
        "C": "00时00分40秒仍在爬升。",
        "D": "00时08分5秒达到巡航速度。",
    }
    bounds = [(a, b) for a, b, _, _ in t1._mentioned_windows(options, track)]
    assert bounds[:2] == [(240., 600.), (300., 360.)]
    assert (60., 160.) in bounds and (160., 240.) in bounds
    assert (145., 175.) not in bounds and (360., 60.) not in bounds
    assert (570., 600.) in bounds
    # A standalone duration would incorrectly add a near-start clock at 208 s.
    track = _observed_track(np.arange(16) * 600., np.zeros(16), np.full(16, 10.))
    option = "20时27分35.61秒至20时31分3.85秒约19时03分28秒高于150 m/s。"
    assert len(t1._mentioned_windows({"A": option}, track)) == 1


def test_joint_inference_staircase_equivalence_and_runner_up_credit():
    options = {"A": "减速爬升 -> 等速跑道形巡逻再阶梯减速下降",
               "B": "减速盘旋爬升 → 恒速8字形绕飞"}
    parsed = t1._parse_option_sequences(options)
    assert parsed["A"] == [("直线飞行", "爬升", "减速"), ("跑道巡逻", None, "速度保持"),
                            ("直线飞行", "下降", "阶梯型减速")]
    assert parsed["B"] == [("盘旋绕飞", "爬升", "减速"), ("八字绕飞", None, "速度保持")]
    row = {"start_rel_t": 0., "end_rel_t": 100., "planar": "直线飞行", "alt": "阶梯型下降",
           "spd": "阶梯型减速", "second_choices": [(None, 0.), (None, 0.), ("速度保持", .3)]}
    scores = t1._sequence_option_costs({"A": "减速下降", "B": "减速爬升", "C": "定速下降", "D": "加速下降"},
                                      {"joint_timeline": [row]})
    assert scores["A"] == pytest.approx(0.1 / 3.)
    assert scores["A"] < scores["C"] < scores["B"]
    assert scores["C"] < scores["D"]


def test_joint_neural_tie_uses_measured_vertical_trend():
    timeline = [{"start_rel_t": 0., "end_rel_t": 200., "planar": "八字绕飞", "alt": "巡航保持", "spd": "速度保持"}]
    options = {"A": "定速直线下降", "B": "定速直线爬升"}
    evidence = {"joint_timeline": timeline}
    scores = t1._sequence_option_costs(options, evidence)
    assert scores["A"] == scores["B"]
    evidence["blocks_8"] = t1._point_blocks(_fixture_track(), 8)
    scores = t1._sequence_option_costs(options, evidence)
    assert scores["B"] < scores["A"]


def test_cruise_requires_cooccurrence_and_sustained_level_altitude():
    assert not t1._distinguish_planar_cruise({"A": "巡航 → 跑道巡逻", "B": "直线飞行 → 跑道巡逻"})
    assert not t1._distinguish_planar_cruise({"A": "往返巡航 → 直线飞行 → 巡航保持"})
    assert t1._distinguish_planar_cruise({"A": "巡航 → 直线飞行"})
    assert t1._sequence_distance(["巡航"], [{"label": "直线飞行", "duration_s": 300.}]) == .35
    t = np.arange(46) * 20.
    alt = 7200. + (t >= 60.) * 850. + (t >= 500.) * 820. + (t >= 860.) * 1010.
    track = _observed_track(t, alt, np.full(46, 110.))
    assert np.max(t1._local_vertical_rates(t, alt)) >= 10.
    straight = {"label": "直线飞行", "start_rel_t": 0., "end_rel_t": 900., "duration_s": 900.}
    altitude = [{"label": "阶梯型上升", "start_rel_t": 0., "end_rel_t": 900.}]
    assert [row["label"] for row in t1._split_straight_for_cruise(track, straight, altitude)] == ["直线飞行"]


def test_joint_timeline_merging_preserves_contiguous_coverage_and_elapsed_blocks():
    times = [0., 1., 2., 3., 4., 5., 25., 50., 75., 100., 200., 300.]
    track = _observed_track(times, 500. + 2. * np.array(times), 30. + .08 * np.array(times))
    block = t1._point_blocks(track, 1)[0]
    assert block["alt_start"] == 502. and block["alt_end"] == 900.
    assert block["alt_slope_ms"] == pytest.approx(2.) and block["spd_slope_ms2"] == pytest.approx(.08)
    assert block["straightness"] == pytest.approx(1.) and block["abs_turn_deg"] == pytest.approx(0.)
    time_blocks = t1._early_time_blocks(track, frac=1 / 3)
    assert [row["t1"] for row in time_blocks] == [25., 50., 75., 100.]

    edges = np.r_[0., 100., 110., np.arange(210., 2010., 100.)]
    timeline = [dict(start_rel_t=a, end_rel_t=b, planar="直线飞行", alt=("爬升" if i % 2 else "下降"),
                     spd="速度保持") for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    smoothed = t1._smooth_joint(timeline)
    assert all(row["end_rel_t"] - row["start_rel_t"] >= 30. for row in smoothed)
    compact = t1._compact_joint_timeline(smoothed)
    assert len(compact) == 12 and compact[0]["start_rel_t"] == 0. and compact[-1]["end_rel_t"] == edges[-1]
    assert all(a["end_rel_t"] == b["start_rel_t"] for a, b in zip(compact, compact[1:]))


def test_adsb_phase_priority_clipping_and_model_one_fallback():
    track = _fixture_track()
    sem = _DummySegmenter().segment_track(track)
    assert t1._task1_flight_phases(track, {**sem, "adsb_phase_segments": []}) == t1._flight_phases(sem, 0., 200.)
    model_one = {"label": "着陆", "start_rel_t": 0., "end_rel_t": 200.}
    model_two = {"label": "航路爬升", "start_rel_t": -30., "end_rel_t": 240., "duration_s": 270.,
                 "confidence": 0.91, "second_label": "航路巡航", "second_prob": 0.07}
    sem["phase_segments"] = [model_one]
    assert t1._task1_flight_phases(track, sem)[0]["label"] == "着陆"
    sem["adsb_phase_segments"] = [model_two]
    phases = t1._task1_flight_phases(track, sem)
    assert phases == [dict(model_two, start_rel_t=0., end_rel_t=200., duration_s=200.)]
    assert sem["adsb_phase_segments"][0]["start_rel_t"] == -30.
    summary = t1._narrative(track, sem, {})["global"]
    assert summary["phase_segments"][0][:3] == ["15日09:00:00", "15日09:03:20", "航路爬升"]


def test_round1_p1_1c_preserves_subsecond_liftoff_touchdown_brackets():
    ev = {
        "ground_milestones_rel": {
            "park": [[0.0, 0.5], [10.0, 200.0]],
            "taxi": [[200.0, 200.8], [210.0, 400.0]],
            "liftoff": [1168.9, 1169.0],
            "touchdown": [5000.0, 5000.2],
        },
        "regions": {},
        "track_speed_max": 250.0,
        "cross_region_timing": {
            "first_speed_violations": [],
            "first_altitude_violations": [],
            "earlier_first_speed_violation": [],
            "earlier_first_altitude_violation": [],
            "phase_switches": [],
        },
    }
    compact = t1.prompts._compact_region_rules(ev)
    gm = compact["ground_milestones_rel"]
    assert gm["liftoff"] == [1168.9, 1169.0]
    assert gm["touchdown"] == [5000.0, 5000.2]
    assert gm["park"] == [[10.0, 200.0]]
    assert gm["taxi"] == [[210.0, 400.0]]


def test_round1_p1_1a_out_of_track_clock_returns_empty_card_without_clamping():
    track = _fixture_track()
    options = {
        "A": "在00时01分00秒至00时02分00秒期间正常飞行。",
        "B": "在03时00分00秒执行了特殊机动。",
        "C": "在00时00分30秒正常爬升。",
        "D": "在00时02分30秒正常巡航。",
    }
    ev = t1._narrative(track, _DummySegmenter().segment_track(track), options)
    oot = [w for w in ev["windows"] if w.get("out_of_track")]
    assert oot, f"Expected an out_of_track card in {ev['windows']}"
    assert oot[0]["n_points"] == 0 and "03" in str(oot[0].get("cited_utc", ""))


def test_round1_p1_1d_unrecognized_exit_count_does_not_short_circuit():
    ev = {
        "mode": "window",
        "target_regions": ["a"],
        "regions": {
            "a": {
                "visited": True,
                "outside_entry_count": 1,
                "intervals_rel": [[10.0, 50.0]],
                "entry_times_utc": ["00时00分10秒"],
                "exit_times_utc": ["00时00分50秒"],
                "dwell_seconds": 40.0,
            }
        },
    }
    options = {
        "A": "航迹进入区域a，共离开2次。",
        "B": "航迹从未进入区域a。",
        "C": "航迹从未进入区域a且停留0秒。",
        "D": "航迹进入区域b。",
    }
    assert t1._unique_region_choice(options, ev) is None


def test_round1_p0_strict_no_fallback_and_llm_client_json_guards():
    import llm_client as lc

    # P1 #6: competing top-level answer JSON objects must raise ValueError instead of picking first example
    try:
        lc._extract_json_object('example {"answer":"A"} final {"answer":"D"}', required_keys=("answer",))
        assert False, "Expected ValueError on competing answer JSON objects"
    except ValueError:
        pass

    # P1 #5: reasoning-only completion with content=None routes cleanly to non-thinking repair
    calls = []
    class _FakeResp:
        def __init__(self, body):
            self._body = json.dumps(body).encode("utf-8")
        def read(self):
            return self._body
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=None):
        calls.append(json.loads(req.data.decode("utf-8")))
        if len(calls) == 1:
            return _FakeResp({"choices": [{"finish_reason": "length", "message": {"content": None, "reasoning_content": "step1 compare"}}]})
        return _FakeResp({"choices": [{"finish_reason": "stop", "message": {"content": '{"analysis":"ok","answer":"C","confidence":0.9}'}}]})

    with patch.dict("os.environ", {"LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_API_KEY": "k", "LLM_MODEL": "m"}):
        with patch.object(lc, "urlopen", side_effect=_fake_urlopen):
            out = lc.call_llm_json([{"role": "user", "content": "hi"}], sample_id="r1_p5", enable_thinking=True, required_keys=("answer",))
    assert out["answer"] == "C" and len(calls) == 2

    # P0 #1: strict no-fallback raises instead of silently writing 'A' on unresolved 1A failure
    track = _fixture_track()
    sample = {
        "样本编号": "t1a_strict",
        "航迹数据": {},
        "文本指令": "判断航迹叙述。\nA. 00时00分10秒至00时01分00秒加速。\nB. 00时01分00秒至00时02分00秒减速。\nC. 00时00分10秒至00时01分00秒爬升。\nD. 00时00分10秒至00时01分00秒下降。",
    }
    with patch.dict("os.environ", {"B01_STRICT_NO_FALLBACK": "1"}):
        with patch.object(t1, "call_llm_json", side_effect=RuntimeError("hub down")):
            try:
                t1.solve_task1_sample(sample, _DummySegmenter(), precomputed_track=track, precomputed_sem=_DummySegmenter().segment_track(track), simulate=False)
                assert False, "Expected RuntimeError under B01_STRICT_NO_FALLBACK=1"
            except RuntimeError:
                pass
