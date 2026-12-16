"""Regression tests for every HIGH and MEDIUM finding from the v10 adversarial review."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import llm_client as llm
import task1_solver as t1
import task2_parser as parser
import task2_retriever as retrieval
from track_cleaner import clean_track_from_arrays


def _make_track(tid: str, t: np.ndarray, *, alt=3000., spd=60., x=None, y=None):
    x = 60. * t if x is None else np.asarray(x, dtype=float)
    y = np.zeros_like(t, dtype=float) if y is None else np.asarray(y, dtype=float)
    alt_a = np.full_like(t, alt, dtype=float) if np.isscalar(alt) else np.asarray(alt, dtype=float)
    spd_a = np.full_like(t, spd, dtype=float) if np.isscalar(spd) else np.asarray(spd, dtype=float)
    lon = 115.0 + np.degrees(x / 6371008.8)
    lat = 30.0 + np.degrees(y / 6371008.8)
    return clean_track_from_arrays(tid, 1735689600.0 + t, lon, lat, alt_a, spd_a)


def test_pass2_preserves_exact_ordering_outside_focus_slots_on_15_equal_candidates():
    """HIGH #1: 15 equal-scoring candidates with identical Pass 1 & Pass 2 must keep 1..15 intact."""
    t = np.arange(0., 305., 5.)
    tracks = [_make_track(f"t{i:02d}", t) for i in range(1, 16)]
    sem = {"planar_segments": [{"label": "直线飞行", "start_rel_t": 0., "end_rel_t": 300., "duration_s": 300.,
                                "confidence": 0.95, "second_label": "", "second_prob": 0.0}]}
    import geo_engine
    corpus = retrieval.TrackCorpusIndex(tracks, [dict(sem, track_id=tr.track_id) for tr in tracks],
                                        geo_engine.TrackSpatialIndex(tracks))
    q = {"样本编号": "q_eq15", "文本查询": "筛选精准直线飞行的航迹", "top_k": 15, "区域": []}
    parsed = parser.ParsedRetrievalQuery(events=[parser.BehaviorEventSpec(canonical_label="直线飞行", modifiers=["精准"])])
    p1_order = [tr.track_id for tr in tracks]
    p2_order = p1_order[:6]
    with patch.object(retrieval, "parse_retrieval_query", return_value=parsed), \
         patch.object(retrieval, "_ask_ranking", side_effect=[(p1_order, []), (p2_order, [])]) as ask:
        res = retrieval.retrieve_for_question(q, corpus, simulate=False, think_deadline=time.monotonic() + 300.)
    got = [x["航迹编号"] for x in res["结果"]]
    assert got == p1_order, f"Pass 2 corrupted ordering outside focus: {got}"
    assert ask.call_count == 2


def test_pass2_skips_speed_only_empty_event_queries():
    """MEDIUM #7: Pass 2 must not fire when parsed.events is empty."""
    t = np.arange(0., 125., 5.)
    tracks = [_make_track(f"s{i}", t, spd=20. + i) for i in range(6)]
    import geo_engine
    corpus = retrieval.TrackCorpusIndex(tracks, [{"track_id": tr.track_id} for tr in tracks],
                                        geo_engine.TrackSpatialIndex(tracks))
    q = {"样本编号": "q_spd", "文本查询": "筛选龟速航迹", "top_k": 5, "区域": []}
    parsed = parser.ParsedRetrievalQuery(speed_modifier="龟速")
    with patch.object(retrieval, "parse_retrieval_query", return_value=parsed), \
         patch.object(retrieval, "_ask_ranking", return_value=([tr.track_id for tr in tracks[:5]], [])) as ask:
        retrieval.retrieve_for_question(q, corpus, simulate=False, think_deadline=time.monotonic() + 300.)
    assert ask.call_count == 1  # Pass 1 only; Pass 2 skipped


def test_run_wide_deadline_env_vars_enforced(monkeypatch):
    """HIGH #2: B01_RUN_DEADLINE_EPOCH and B01_TASK2_THINK_BUDGET_S bound shared think deadline."""
    monkeypatch.setenv("B01_TASK2_THINK_BUDGET_S", "120")
    monkeypatch.delenv("B01_RUN_DEADLINE_EPOCH", raising=False)
    d1 = retrieval._shared_think_deadline(None)
    assert 100. <= d1 - time.monotonic() <= 125.
    monkeypatch.setenv("B01_RUN_DEADLINE_EPOCH", str(time.time() + 30.))
    d2 = retrieval._shared_think_deadline(None)
    assert 20. <= d2 - time.monotonic() <= 35.


def test_joint_dp_does_not_penalize_distinct_joint_states_with_same_planar():
    """HIGH #3: Consecutive stages with same planar but different alt/spd must not incur +.12 penalty."""
    t = np.arange(0., 721., 4.)
    theta = 2. * np.pi * t / 360.
    radius = 3000.
    alt = np.where(t <= 360., 1000. + 5. * t, 2800.)
    tr = _make_track("orb", t, alt=alt, spd=60., x=radius * np.cos(theta), y=radius * np.sin(theta))
    seqs = {
        "A": [("盘旋绕飞", "爬升", "速度保持"), ("盘旋绕飞", "巡航保持", "速度保持")],
        "B": [("盘旋绕飞", "爬升", "速度保持"), ("跑道巡逻", "巡航保持", "速度保持")],
    }
    scores, _ = t1._dp_stage_alignment(tr, seqs, None)
    assert scores["A"] < scores["B"]


def test_compound_narrative_does_not_bridge_across_transition_connector():
    """HIGH #4: '00时00分后高度保持在100至120米，随后爬升至00时10分' must not bind 00:00..00:10 as one hold."""
    t = np.arange(0., 605., 5.)
    alt = np.where(t <= 300., 110., 110. + 2. * (t - 300.))
    tr = _make_track("cmp", t, alt=alt, spd=60.)
    text = "00时00分00秒后高度保持在100至120米，随后爬升至00时10分00秒。"
    spans = list(t1._claim_spans(text, tr))
    assert not any(a == 0. and b == 600. for a, b, _ in spans)


def test_numeric_claim_monotonic_breach_and_negation():
    """MEDIUM #14: Tightening upper bound stays 矛盾; negated range claims abstain."""
    t = np.arange(0., 105., 5.)
    tr = _make_track("num", t, alt=np.linspace(1105., 1400., len(t)))
    ix = np.arange(len(t))
    c1 = t1._narrative_checks(tr, {"A": "00时00分00秒至00时01分40秒高度在1000至1100米"})["A"]
    c2 = t1._narrative_checks(tr, {"A": "00时00分00秒至00时01分40秒高度在1000至1099米"})["A"]
    c_neg = t1._narrative_checks(tr, {"A": "00时00分00秒至00时01分40秒高度未在1000至1100米"})["A"]
    assert any(x.startswith("矛盾") for x in c1)
    assert any(x.startswith("矛盾") for x in c2)
    assert not any(x.startswith("矛盾") for x in c_neg)


def test_violation_start_motion_requires_bracketing_fixes():
    """HIGH #5: 5 fixes clustered 56-60s before onset must NOT trigger straight-flight contradiction."""
    t = np.array([100., 101., 102., 103., 104., 300.])
    tr = _make_track("sparse", t)
    visit = {"start_rel_t": 0., "end_rel_t": 300.}
    assert t1._violation_start_motion(tr, visit, 160.) is None


def test_extremum_checks_uses_unclipped_orig_phase_start():
    """HIGH #6: Clipped region entry at 40s must compare against unclipped phase start at 10s."""
    r = {
        "speed_min": {"value": 55., "time_rel": 40.},
        "visits": [{
            "start_rel_t": 40., "end_rel_t": 200.,
            "phases": [{"flight_phase": "进近", "start_rel_t": 40., "end_rel_t": 200.,
                        "orig_start_rel_t": 10., "orig_end_rel_t": 220.}],
        }],
    }
    res = list(t1._extremum_checks("最低速度出现在进近阶段开始之后", "a", r, r["visits"], []))
    assert res and res[0][0] is True


def test_block_speed_changes_ignores_zero_net_micro_oscillation():
    """MEDIUM #1: Repeated 100->100.9 m/s resets with zero net change must not sum into +8.4 m/s ramp."""
    blocks = [
        {"t0": i * 10., "t1": (i + 1) * 10., "spd_start": 100.0, "spd_end": 100.9,
         "delta_spd": 0.9, "spd_slope_ms2": 0.09}
        for i in range(10)
    ]
    deltas = t1._block_speed_changes(blocks)
    assert all(abs(d) < 1.5 for d in deltas)


def test_allowed_choices_restricts_schema_and_validation():
    """MEDIUM #2: allowed_choices restricts JSON schema enum and rejects excluded letters."""
    with patch.object(llm, "_read_config", return_value=("http://localhost", "k", "m")), \
         patch.object(llm, "_request_content", return_value='{"answer":"B"}') as req:
        with pytest.raises(llm.OutputError, match="invalid_choice"):
            llm.call_llm_json([], sample_id="v4", choice_mode="primary", allowed_choices=["A", "C", "D"], simulate=False)
    schema = req.call_args.args[2]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["answer"]["enum"] == ["A", "C", "D"]


def test_parser_preserves_explicitly_repeated_modifier_across_events():
    """MEDIUM #7: '先平缓爬升，随后加速，且加速过程也要求平缓' keeps 平缓 on both events."""
    text = "先平缓爬升，随后加速，且加速过程也要求平缓"
    lexical = parser.parse_retrieval_query({"样本编号": "p1", "文本查询": text, "区域": []}, simulate=True)
    model_parsed = lexical.model_copy(deep=True)
    model_parsed.events[1].modifiers = ["平缓"]
    parser._validate_model_parse(model_parsed, lexical, text)
    assert "平缓" in model_parsed.events[0].modifiers and "平缓" in model_parsed.events[1].modifiers


def test_long_loop_sibling_rejects_tiny_second_prob_corroboration():
    """MEDIUM #4: second_prob=0.0001 must not receive corroborated 0.72 weight."""
    ev = parser.BehaviorEventSpec(canonical_label="跑道巡逻", min_duration_s=900.)
    sem = {"planar_segments": [{"label": "八字绕飞", "start_rel_t": 0., "end_rel_t": 1200., "duration_s": 1200.,
                                "confidence": 0.98, "second_label": "跑道巡逻", "second_prob": 0.0001}]}
    cands = retrieval._merged_matching_segments(sem, ev)
    assert cands and not cands[0]["corroborated"] and cands[0]["match_weight"] == pytest.approx(0.58 * 0.98)


def test_coarse_alt_ramp_direct_transition_requires_40m_displacement():
    """MEDIUM #6: -0.1m over 300s must NOT qualify as direct descent-to-hold handoff."""
    sa = {"label": "阶梯型下降", "start_rel_t": 0., "end_rel_t": 300., "duration_s": 300.,
          "primary_match": False, "coarse_alt_ramp": True, "delta_alt": -0.1}
    sb = {"label": "巡航保持", "start_rel_t": 300., "end_rel_t": 600., "duration_s": 300., "primary_match": True}
    _, ok_tiny = retrieval._transition_evidence(sa, sb, direct=True, cross_layer=False, cadence=5.)
    assert not ok_tiny
    sa["delta_alt"] = -250.
    _, ok_real = retrieval._transition_evidence(sa, sb, direct=True, cross_layer=False, cadence=5.)
    assert ok_real


def test_taxi_cannot_leak_into_straight_flight():
    """MEDIUM #8: Ground taxiing must not leak into airborne 直线飞行 via second_label."""
    ev = parser.BehaviorEventSpec(canonical_label="直线飞行")
    sem = {"planar_segments": [{"label": "滑行", "start_rel_t": 0., "end_rel_t": 300., "duration_s": 300.,
                                "confidence": 0.85, "second_label": "直线飞行", "second_prob": 0.25}]}
    assert not retrieval._merged_matching_segments(sem, ev)
