"""Unit tests for Phase 4 Task 2 parser, Allen-interval retriever, and main CLI."""

from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import common
import geo_engine
import task2_parser as tp
import task2_retriever as trv
from track_cleaner import clean_track_from_arrays


def _make_track(tid: str, start_iso: str, n: int = 120, dt: float = 20.0,
                lon0: float = 116.0, lat0: float = 39.0, dlon: float = 0.002,
                alt_val: float = 5000.0, spd_val: float = 180.0):
    t0 = common.parse_iso_utc(start_iso)
    ts = t0 + np.arange(n, dtype=np.float64) * dt
    lon = lon0 + np.arange(n, dtype=np.float64) * dlon
    lat = np.full(n, lat0, dtype=np.float64)
    alt = np.full(n, alt_val, dtype=np.float64)
    spd = np.full(n, spd_val, dtype=np.float64)
    return clean_track_from_arrays(tid, ts, lon, lat, alt, spd)


def _sem(tid: str, planar_segs, alt_segs=None, spd_segs=None):
    return {
        "track_id": tid,
        "track_embedding": np.zeros(128, dtype=np.float32),
        "planar_segments": planar_segs,
        "alt_segments": alt_segs or [{"label": "巡航保持", "start_rel_t": 0.0, "end_rel_t": 2400.0, "duration_s": 2400.0, "confidence": 0.95, "second_label": "爬升", "second_prob": 0.03}],
        "spd_segments": spd_segs or [{"label": "速度保持", "start_rel_t": 0.0, "end_rel_t": 2400.0, "duration_s": 2400.0, "confidence": 0.95, "second_label": "加速", "second_prob": 0.03}],
    }


def _segment(label, start, end, confidence=.9, **extra):
    return dict(label=label, start_rel_t=start, end_rel_t=end, duration_s=end-start, confidence=confidence, **extra)


def test_parser_unit_conversion_negation_and_region_norm():
    """Post-parse sanity guards fix km/h units, region spacing, and explicit negations."""
    q = {
        "样本编号": "demo_query_01",
        "区域": [
            {"区域编号": "区域 A", "类型": "多边形", "边界": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            {"区域编号": "区域 E", "类型": "多边形", "边界": [[5, 5], [6, 5], [6, 6], [5, 6]]},
        ],
        "文本查询": "筛选起始时间在2025年2月25日10:00:00至18:00:00、经过区域A且不满足“经过区域 E”、速度不高于200千米/小时、先跑道形机动随后盘旋机动的航迹。",
        "top_k": 10,
    }
    mock_llm_out = {
        "date_iso": None,
        "global_spd_max": 200.0,  # intentionally forgot ÷ 3.6!
        "events": [
            {"event_id": "e1", "layer": "planar", "canonical_label": "跑道形机动"},
            {"event_id": "e2", "layer": "planar", "canonical_label": "盘旋机动"},
        ],
        "transitions": [{"from_event": "e1", "to_event": "e2", "direct": False}],
        "overlaps": [],
        "region_relations": [
            {"region_id": "区域A", "relation": "pass_through"},
            {"region_id": "区域E", "relation": "pass_through"},  # intentionally missed negation!
        ],
    }
    with patch.object(tp, "call_llm_json", return_value=mock_llm_out):
        parsed = tp.parse_retrieval_query(q)
    assert parsed.date_iso == "2025-02-25"
    assert parsed.start_time_hms == "10:00:00" and parsed.end_time_hms == "18:00:00"
    assert parsed.global_spd_max == pytest.approx(200.0 / 3.6, rel=1e-3)
    assert [e.canonical_label for e in parsed.events] == ["跑道巡逻", "盘旋绕飞"]
    rel_map = {r.region_id: r.relation for r in parsed.region_relations}
    assert rel_map == {"区域 A": "pass_through", "区域 E": "not_pass_through"}


def test_allen_interval_dwell_overlap_and_exit_offset_ranking():
    """Track matching cruise->racetrack, region dwell overlap, and exit offset ranks #1."""
    # Polygon covers lon in [116.05, 116.20], lat in [38.9, 39.1]
    # Track 1 enters at step 25 (t=500s) and exits at step 100 (t=2000s):
    # Racetrack starts at t=400s (dur=1200s -> 400..1600s); exit=2000s => exit - start = 1600s = 26.7 min (in [24, 30] min!)
    poly_a = [[116.05, 38.9], [116.20, 38.9], [116.20, 39.1], [116.05, 39.1]]
    tracks = []
    sems = []
    # Exact match track
    t_good = _make_track("traj_good", "2026-02-01T10:00:00Z", n=130, dt=20.0, lon0=116.0, dlon=0.002)
    tracks.append(t_good)
    sems.append(_sem("traj_good", [
        {"label": "直线飞行", "start_rel_t": 0.0, "end_rel_t": 400.0, "duration_s": 400.0, "confidence": 0.95, "second_label": "跑道巡逻", "second_prob": 0.02},
        {"label": "跑道巡逻", "start_rel_t": 400.0, "end_rel_t": 1600.0, "duration_s": 1200.0, "confidence": 0.94, "second_label": "盘旋绕飞", "second_prob": 0.03},
    ]))
    # 14 distractors (wrong behavior or wrong region)
    for i in range(14):
        tid = f"traj_dist_{i:02d}"
        lon0 = 116.0 if i < 5 else 120.0
        tracks.append(_make_track(tid, "2026-02-01T10:00:00Z", n=130, dt=20.0, lon0=lon0, dlon=0.002))
        sems.append(_sem(tid, [
            {"label": "盘旋绕飞", "start_rel_t": 0.0, "end_rel_t": 2580.0, "duration_s": 2580.0, "confidence": 0.9, "second_label": "直线飞行", "second_prob": 0.05},
        ]))

    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    q = {
        "样本编号": "retrieval_test_01",
        "区域": [{"区域编号": "区域 A", "类型": "多边形", "边界": poly_a}],
        "文本查询": "先航路巡航至少5分钟直接转跑道形机动不少于10分钟，在区域 A滞留重叠至少5分钟，离开区域 A在跑道形机动开始后24至30分钟。",
        "top_k": 10,
    }
    parsed_mock = {
        "events": [
            {"event_id": "e1", "layer": "planar", "canonical_label": "直线飞行", "min_duration_s": 300},
            {"event_id": "e2", "layer": "planar", "canonical_label": "跑道巡逻", "min_duration_s": 600},
        ],
        "transitions": [{"from_event": "e1", "to_event": "e2", "direct": True}],
        "overlaps": [],
        "region_relations": [
            {"region_id": "区域 A", "relation": "dwell_overlap", "target_event_ids": ["e2"], "min_overlap_s": 300},
            {"region_id": "区域 A", "relation": "dwell_exit_offset_from_event_start", "target_event_ids": ["e2"], "offset_min_s": 1440, "offset_max_s": 1800},
        ],
    }
    with patch.object(tp, "call_llm_json", return_value=parsed_mock), \
         patch.object(trv, "call_llm_json", return_value={"ranked_indices":[1,2]}):
        res = trv.retrieve_for_question(q, corpus)
    assert len(res["结果"]) == 10
    assert res["结果"][0]["序号"] == 1
    assert res["结果"][0]["航迹编号"] == "traj_good"
    assert len({r["航迹编号"] for r in res["结果"]}) == 10


def test_negative_region_exclusion_and_graceful_padding():
    """Tracks entering forbidden region rank strictly below valid tracks and exact top_k is preserved."""
    poly_a = [[116.05, 38.9], [116.15, 38.9], [116.15, 39.1], [116.05, 39.1]]
    poly_e = [[116.18, 38.9], [116.25, 38.9], [116.25, 39.1], [116.18, 39.1]]
    tracks, sems = [], []
    # 3 valid tracks pass A only
    for i in range(3):
        tid = f"traj_ok_{i}"
        tracks.append(_make_track(tid, "2025-02-25T12:00:00Z", n=60, dt=10.0, lon0=116.04, dlon=0.002))  # 116.04..116.158
        sems.append(_sem(tid, [{"label": "直线飞行", "start_rel_t": 0.0, "end_rel_t": 590.0, "duration_s": 590.0, "confidence": 0.9, "second_label": "盘旋绕飞", "second_prob": 0.05}]))
    # 9 forbidden tracks pass BOTH A and E
    for i in range(9):
        tid = f"traj_bad_{i}"
        tracks.append(_make_track(tid, "2025-02-25T12:00:00Z", n=120, dt=10.0, lon0=116.04, dlon=0.002))  # 116.04..116.278
        sems.append(_sem(tid, [{"label": "直线飞行", "start_rel_t": 0.0, "end_rel_t": 1190.0, "duration_s": 1190.0, "confidence": 0.9, "second_label": "盘旋绕飞", "second_prob": 0.05}]))

    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    q = {
        "样本编号": "retrieval_test_neg",
        "区域": [
            {"区域编号": "区域 A", "类型": "多边形", "边界": poly_a},
            {"区域编号": "区域 E", "类型": "多边形", "边界": poly_e},
        ],
        "文本查询": "筛选2025年2月25日10:00:00至18:00:00经过区域 A但不满足“经过区域 E”的航迹。",
        "top_k": 10,
    }
    res = trv.retrieve_for_question(q, corpus, simulate=True)
    assert len(res["结果"]) == 10
    top3 = {r["航迹编号"] for r in res["结果"][:3]}
    assert top3 == {"traj_ok_0", "traj_ok_1", "traj_ok_2"}


def test_codex_review_regression_observed_window_speed_mod_and_rerank_guards():
    """Verify observed_window, overlap during_alt, speed_modifier, None-event rerank, and truncated LLM order."""
    poly_a = [[116.05, 38.9], [116.20, 38.9], [116.20, 39.1], [116.05, 39.1]]
    tracks = [
        _make_track("traj_slow_match", "2025-02-25T12:00:00Z", n=100, dt=20.0, lon0=116.0, dlon=0.002, alt_val=4200.0, spd_val=22.0),
        _make_track("traj_fast_high", "2025-02-25T12:00:00Z", n=100, dt=20.0, lon0=116.0, dlon=0.002, alt_val=8200.0, spd_val=240.0),
    ]
    sems = [
        _sem(
            "traj_slow_match",
            [{"label": "跑道巡逻", "start_rel_t": 800.0, "end_rel_t": 1800.0, "duration_s": 1000.0, "confidence": 0.92, "second_label": "直线飞行", "second_prob": 0.05}],
            alt_segs=[{"label": "下降", "start_rel_t": 800.0, "end_rel_t": 1500.0, "duration_s": 700.0, "confidence": 0.90, "second_label": "巡航保持", "second_prob": 0.05}],
        ),
        _sem(
            "traj_fast_high",
            [{"label": "跑道巡逻", "start_rel_t": 800.0, "end_rel_t": 1800.0, "duration_s": 1000.0, "confidence": 0.92, "second_label": "直线飞行", "second_prob": 0.05}],
            alt_segs=[{"label": "下降", "start_rel_t": 800.0, "end_rel_t": 1500.0, "duration_s": 700.0, "confidence": 0.90, "second_label": "巡航保持", "second_prob": 0.05}],
        ),
    ]
    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    q = {
        "样本编号": "retrieval_codex_reg",
        "区域": [{"区域编号": "区域 A", "类型": "多边形", "边界": poly_a}],
        "文本查询": "龟速飞行，2025-02-25，跑道形机动与下降重合至少5分钟且重合高度3500m至5000m，该次进入区域 A的观测时间范围在开始重合前4至6分钟。",
        "top_k": 2,
    }
    parsed_mock = {
        "events": [
            {"event_id": "e1", "layer": "planar", "canonical_label": "跑道巡逻", "min_duration_s": 300},
            {"event_id": "e2", "layer": "alt", "canonical_label": "下降", "min_duration_s": 300},
        ],
        "overlaps": [{"event_a": "e1", "event_b": "e2", "min_overlap_s": 300, "during_alt_min": 3500.0, "during_alt_max": 5000.0}],
        "region_relations": [
            {"region_id": "区域 A", "relation": "dwell_enter_offset_before_overlap_start", "target_event_ids": ["e1", "e2"], "offset_min_s": 240.0, "offset_max_s": 360.0},
        ],
    }
    with patch.object(tp, "call_llm_json", return_value=parsed_mock):
        parsed = tp.parse_retrieval_query(q)
    assert parsed.date_iso == "2025-02-25"
    assert parsed.speed_modifier == "龟速"
    assert parsed.region_relations[0].observed_window is True

    # Test truncated LLM rerank list (< top_k) preserves Stage B ranking and handles None assigned events cleanly
    with patch.object(tp, "call_llm_json", return_value=parsed_mock), \
         patch.object(trv, "call_llm_json", return_value={"ranked_indices":[2]}):
        res = trv.retrieve_for_question(q, corpus)
    assert [r["航迹编号"] for r in res["结果"]] == ["traj_slow_match", "traj_fast_high"]

    # Direct check of _rerank_messages when one event is unassigned (None)
    unmatched_item = trv._evaluate_track_against_query(
        corpus, 0,
        tp.ParsedRetrievalQuery(events=[
            tp.BehaviorEventSpec(event_id="e1", layer="planar", canonical_label="八字绕飞"),
            tp.BehaviorEventSpec(event_id="e2", layer="alt", canonical_label="下降"),
        ]),
        {}, 1.0,
    )
    msgs = trv._rerank_messages(corpus, [unmatched_item], q["文本查询"], parsed, 2)
    assert len(msgs) == 2 and "traj_slow_match" not in msgs[1]["content"] and json.loads(msgs[1]["content"].splitlines()[2])[0]==1


def test_offline_parser_retains_local_units_and_joint_observed_offset():
    """Repeated mentions bind to the same events and retain explicit constraint scopes."""
    question = {
        "样本编号": "joint_offset_fixture",
        "文本查询": ("一次持续至少10分钟的跑道形机动期间，速度始终不高于180千米/小时；"
                 "一段持续至少5分钟的高度下降。两者需重合不少于2分钟。"
                 "在此重合时段内，高度在1000至3000米之间。"
                 "在区域 A内有一段持续停留，该停留与上述跑道形机动及下降过程重合至少1分钟。"
                 "进入区域 A的观测时间范围应在开始重合前3至6分钟之间。"),
        "区域": [{"区域编号": "区域 A"}],
    }
    parsed = tp.parse_retrieval_query(question, simulate=True)
    assert [ev.canonical_label for ev in parsed.events] == ["跑道巡逻", "下降"]
    assert [ev.min_duration_s for ev in parsed.events] == [600., 300.]
    assert parsed.global_spd_max is None
    assert parsed.events[0].during_spd_max == pytest.approx(50.)
    assert (parsed.overlaps[0].during_alt_min, parsed.overlaps[0].during_alt_max) == (1000., 3000.)
    relations = {r.relation: r for r in parsed.region_relations}
    offset = relations["dwell_enter_offset_before_overlap_start"]
    assert offset.observed_window and offset.offset_min_s == 180. and offset.offset_max_s == 360.
    assert set(offset.target_event_ids) == {ev.event_id for ev in parsed.events}
    assert relations["dwell_overlap"].min_overlap_s == 60.


def test_model_parser_retries_wrong_transition_instead_of_silently_accepting_it():
    """The repair turn identifies the missing ordered pair and keeps ordinary transitions non-direct."""
    question = {"样本编号": "parse_repair_fixture", "文本查询": "先大仰角爬升，随后盘旋绕飞。"}
    events = [{"event_id": "a", "canonical_label": "爬升"}, {"event_id": "b", "canonical_label": "盘旋绕飞"}]
    first = {"events": events}
    calls = []

    def gateway(messages, **kwargs):
        calls.append(list(messages))
        return first if len(calls) == 1 else {**first, "transitions": [{"from_event": "a", "to_event": "b"}]}

    with patch.object(tp, "call_llm_json", side_effect=gateway):
        parsed = tp.parse_retrieval_query(question)
    assert len(calls) == 2 and calls[1][:-2] == calls[0]
    assert [m["role"] for m in calls[1]] == ["system", *(["user", "assistant"] * 4), "user"]
    assert calls[1][-2]["content"] == json.dumps(first, ensure_ascii=False)
    assert "缺少正确的转移 a(爬升) → b(盘旋绕飞) (direct=False)" in calls[1][-1]["content"]
    assert parsed.transitions[0].direct is False and parsed.events[0].modifiers == ["大仰角"]


def test_parser_cleans_dwell_aliases_and_null_overlap_before_validation():
    question = {"样本编号": "parse_dwell_alias", "区域": [{"区域编号": "区域 A"}],
                "文本查询": "经过区域 A，航路下降与盘旋绕飞有重叠。"}
    raw = {
        "events": [{"event_id": "a", "layer": "alt", "canonical_label": "航路下降"},
                   {"event_id": "b", "layer": "planar", "canonical_label": "盘旋绕飞"},
                   {"event_id": "dwell", "layer": "dwell"}],
        "overlaps": [{"event_a": "a", "event_b": "b", "min_overlap_s": None},
                     {"event_a": "b", "event_b": "dwell", "min_overlap_s": None}],
        "region_relations": [{"region_id": "A", "relation": "dwell_pass_through"}],
    }
    with patch.object(tp, "call_llm_json", return_value=raw) as gateway:
        parsed = tp.parse_retrieval_query(question)
    gateway.assert_called_once()
    assert [(e.event_id, e.layer, e.canonical_label) for e in parsed.events] == [
        ("a", "alt", "下降"), ("b", "planar", "盘旋绕飞")]
    assert len(parsed.overlaps) == 1 and parsed.overlaps[0].min_overlap_s == 60.
    assert tp.EventOverlapSpec(event_a="a", event_b="b").min_overlap_s == 60.
    assert tp.EventOverlapSpec(event_a="a", event_b="b", min_overlap_s=0.).min_overlap_s == 0.
    assert parsed.region_relations[0].region_id == "区域 A"
    assert parsed.region_relations[0].relation == "pass_through"
    assert tp.normalize_behavior_label("航路爬升") == ("alt", "爬升")
    assert tp.normalize_behavior_label("低空平飞") == ("alt", "巡航保持")
    assert len(raw["events"]) == 3 and raw["overlaps"][0]["min_overlap_s"] is None


@pytest.mark.parametrize(("alias", "canonical"), [
    ("enter", "pass_through"), ("visit", "pass_through"), ("in_region", "pass_through"),
    ("not_enter", "not_pass_through"), ("exclude", "not_pass_through"),
    ("dwell_enter_offset", "dwell_enter_offset_before_overlap_start"),
    ("dwell_exit_offset", "dwell_exit_offset_from_event_start"),
])
def test_parser_region_relation_aliases(alias, canonical):
    payload = tp._clean_model_payload({"region_relations": [{"region_id": "区域 A", "relation": alias}]})
    assert tp.ParsedRetrievalQuery.model_validate(payload).region_relations[0].relation == canonical


@pytest.mark.parametrize(("query", "thinking"), [
    ("2025年6月4日上午，先航路爬升，随后减速。", False),
    ("航路爬升与加速重叠。", True),
    ("航路爬升与盘旋重合。", True),
    ("在区域 A持续滞留。", True),
    ("在区域 A连续驻留。", True),
    ("在区域 A连续逗留。", True),
    ("进入区域 A的观测时间范围。", True),
    ("航路爬升直接转为下降。", True),
])
def test_parser_uses_native_thinking_for_complex_queries(query, thinking):
    with patch.object(tp, "call_llm_json", return_value={"simulated": True}) as gateway:
        tp.parse_retrieval_query({"样本编号": "parse_thinking", "文本查询": query})
    gateway.assert_called_once()
    assert gateway.call_args.kwargs["enable_thinking"] is thinking
    assert gateway.call_args.kwargs["max_tokens"] == (2048 if thinking else 1024)
    assert 'layer="dwell"' in gateway.call_args.args[0][0]["content"]


def test_parser_restores_grounded_dwell_and_transition_after_bad_event_reference():
    question = {"样本编号": "parse_grounded_dwell", "区域": [{"区域编号": "区域 A"}],
                "文本查询": ("航路巡航直接转为跑道形机动。在区域 A内有连续驻留，"
                             "该停留与跑道形机动重叠至少5分钟，"
                             "且离开区域 A的时间落在跑道形机动开始后的6至9分钟之间。")}
    raw = {"events": [{"event_id": "cruise", "canonical_label": "航路巡航"},
                      {"event_id": "maneuver", "canonical_label": "跑道形机动"}],
           "transitions": [{"from_event": "cruise", "to_event": "undefined", "direct": True}],
           "region_relations": [{"region_id": "A", "relation": "visit"}]}
    with patch.object(tp, "call_llm_json", return_value=raw) as gateway:
        parsed = tp.parse_retrieval_query(question)
    gateway.assert_called_once()
    assert [(r.from_event, r.to_event, r.direct) for r in parsed.transitions] == [("cruise", "maneuver", True)]
    by_relation = {r.relation: r for r in parsed.region_relations}
    assert by_relation["dwell_overlap"].min_overlap_s == 300.
    offset = by_relation["dwell_exit_offset_from_event_start"]
    assert (offset.offset_min_s, offset.offset_max_s, offset.target_event_ids) == (360., 540., ["maneuver"])


def test_morning_hard_filter_excludes_noon_afternoon_and_early_morning():
    starts = ("09:00:00", "11:00:00", "07:30:00", "12:00:00", "06:00:00", "15:00:00")
    tracks = [_make_track(start, f"2025-06-04T{start}Z") for start in starts]
    corpus = trv.TrackCorpusIndex(tracks, [_sem(t.track_id, []) for t in tracks], geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(date_iso="2025-06-04", time_of_day="上午")
    scores = [trv._score_time(corpus, i, parsed) for i in range(len(tracks))]
    assert scores == [1., 1., .8, .05, .05, .05]
    rows = [trv._evaluate_track_against_query(corpus, i, parsed, {}, score) for i, score in enumerate(scores)]
    assert [row["hard_ok"] for row in rows] == [True, True, True, False, False, False]
    question = {"样本编号": "morning", "文本查询": "查找2025年6月4日上午起始的航迹。", "top_k": 3}
    result = trv.retrieve_for_question(question, corpus, simulate=True)
    assert {item["航迹编号"] for item in result["结果"]} == set(starts[:3])


def test_lexical_parser_handles_anaphoric_cross_layer_overlaps_and_pre_overlap_duration():
    q1 = {
        "样本编号": "lex_cross_layer",
        "文本查询": "记录到一次连续达15分钟以上的8字形机动，该机动期间同时与一段连续达20分钟以上的高度持续下降过程以及一段连续达10分钟以上的高度保持稳定过程重合不少于5分钟，且该高度持续下降过程直接转为该高度保持稳定过程。",
    }
    p1 = tp.parse_retrieval_query(q1, simulate=True)
    assert {(r.event_a, r.event_b, r.min_overlap_s) for r in p1.overlaps} == {("e1", "e2", 300.0), ("e1", "e3", 300.0)}
    assert [(r.from_event, r.to_event, r.direct) for r in p1.transitions] == [("e2", "e3", True)]

    q2 = {
        "样本编号": "lex_pre_duration",
        "区域": [{"区域编号": "区域 A"}],
        "文本查询": "找出一次维持不少于20分钟的跑道形机动，且该机动与在区域 A内的一次连续驻留有至少5分钟的连续重合。",
    }
    p2 = tp.parse_retrieval_query(q2, simulate=True)
    assert any(r.relation == "dwell_overlap" and r.min_overlap_s == 300.0 and r.target_event_ids == ["e1"] for r in p2.region_relations)

    q3 = {
        "样本编号": "lex_and_with",
        "文本查询": "包含一次至少维持20分钟的8字形机动。存在一段至少维持20分钟的速度反复波动过程，并直接转为一段至少维持5分钟的速度保持稳定过程。要求8字形机动与速度反复波动过程同期重叠不少于5分钟，且与速度保持稳定过程也同期重叠不少于5分钟。",
    }
    p3 = tp.parse_retrieval_query(q3, simulate=True)
    assert {(r.event_a, r.event_b, r.min_overlap_s) for r in p3.overlaps} == {("e1", "e2", 300.0), ("e1", "e3", 300.0)}


def test_same_layer_overlap_rejected_and_half_open_tod_has_no_gap():
    q = {"样本编号": "same_layer_rej", "文本查询": "八字绕飞与高度持续下降以及高度保持稳定重叠至少5分钟，且高度持续下降直接转为高度保持稳定。"}
    bad = {
        "events": [{"event_id": "p", "layer": "planar", "canonical_label": "八字绕飞"},
                   {"event_id": "a", "layer": "alt", "canonical_label": "下降"},
                   {"event_id": "b", "layer": "alt", "canonical_label": "巡航保持"}],
        "transitions": [{"from_event": "a", "to_event": "b", "direct": True}],
        "overlaps": [{"event_a": "a", "event_b": "b", "min_overlap_s": 300.0}],
    }
    good = {**bad, "overlaps": [{"event_a": "p", "event_b": "a", "min_overlap_s": 300.0},
                                {"event_a": "p", "event_b": "b", "min_overlap_s": 300.0}]}
    with patch.object(tp, "call_llm_json", side_effect=[bad, good]) as gw:
        parsed = tp.parse_retrieval_query(q)
    assert gw.call_count == 2 and {(r.event_a, r.event_b) for r in parsed.overlaps} == {("p", "a"), ("p", "b")}

    # 11:59:45 UTC is still strictly inside 上午 [08:00, 12:00), while 12:00:00 UTC is not.
    tracks = [_make_track("pre_noon", "2025-06-04T11:59:45Z"), _make_track("noon", "2025-06-04T12:00:00Z")]
    corpus = trv.TrackCorpusIndex(tracks, [_sem(t.track_id, []) for t in tracks], geo_engine.TrackSpatialIndex(tracks))
    parsed_am = tp.ParsedRetrievalQuery(date_iso="2025-06-04", time_of_day="上午")
    assert trv._score_time(corpus, 0, parsed_am) == 1.0
    assert trv._score_time(corpus, 1, parsed_am) == 0.05


@pytest.mark.parametrize("relation", ["transition", "overlap"])
def test_event_relation_outweighs_confidence_union_duration_and_rerank(relation):
    tracks = [_make_track(tid, "2025-06-04T09:00:00Z") for tid in ("reversed_long", "ordered_short")]

    def segment(label, lo, hi, confidence):
        return {"label": label, "start_rel_t": lo, "end_rel_t": hi, "duration_s": hi - lo, "confidence": confidence}

    reverse = [segment("加速", 900., 2000., .99)]
    forward = [segment("加速", 100., 200., .45)]
    second_start = 180. if relation == "overlap" else 210.
    sems = [
        _sem(tracks[0].track_id, [], [segment("下降", 0., 850., .99)], reverse),
        _sem(tracks[1].track_id, [], [segment("下降", second_start, 280., .45)], forward),
    ]
    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(event_id="a", layer="spd", canonical_label="加速"),
                tp.BehaviorEventSpec(event_id="b", layer="alt", canonical_label="下降")],
        transitions=[tp.TransitionSpec(from_event="a", to_event="b", direct=True)] if relation == "transition" else [],
        overlaps=[tp.EventOverlapSpec(event_a="a", event_b="b", min_overlap_s=20.)] if relation == "overlap" else [],
        rank_by_union_duration=True,
    )
    actual = [trv._evaluate_track_against_query(corpus, i, parsed, {}, 1.) for i in range(2)]
    assert actual[0]["subscores"]["relation"] < .35
    assert actual[0]["subscores"]["behavior"] > actual[1]["subscores"]["behavior"]
    assert actual[0]["stage_b_score"] < actual[1]["stage_b_score"]
    question = {"样本编号": "order_gate", "文本查询": "核对加速与下降的时序。", "top_k": 2}
    with patch.object(trv, "parse_retrieval_query", return_value=parsed), patch.object(
        trv, "call_llm_json", return_value={"ranked_indices":[2,1]}
    ) as gateway:
        result = trv.retrieve_for_question(question, corpus)
    assert [row["航迹编号"] for row in result["结果"]] == ["ordered_short", "reversed_long"]
    assert gateway.call_args.kwargs["max_tokens"] == 192 and not gateway.call_args.kwargs["allow_repair"]
    system = gateway.call_args.args[0][0]["content"]
    assert "ranked_indices" in system and "analysis" not in system


def test_pass_after_event_scores_only_dwell_extending_past_event_start():
    tracks = [_make_track(tid, "2025-06-04T09:00:00Z") for tid in ("with_takeoff", "no_takeoff")]
    takeoff = {"label": "起飞", "start_rel_t": 100., "end_rel_t": 140., "duration_s": 40., "confidence": .9}
    corpus = trv.TrackCorpusIndex(tracks, [_sem(tracks[0].track_id, [takeoff]), _sem(tracks[1].track_id, [])],
                                  geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(event_id="takeoff", canonical_label="起飞")],
        region_relations=[tp.RegionRelationSpec(region_id="F", relation="pass_after_event",
                                                target_event_ids=["takeoff"])],
    )
    before = trv._evaluate_track_against_query(corpus, 0, parsed, {"F": [(40., 100., True)]}, 1.)
    crosses_start = trv._evaluate_track_against_query(corpus, 0, parsed, {"F": [(40., 130., True)]}, 1.)
    after = trv._evaluate_track_against_query(corpus, 0, parsed, {"F": [(160., 200., True)]}, 1.)
    missing = trv._evaluate_track_against_query(corpus, 1, parsed, {"F": [(160., 200., True)]}, 1.)
    assert before["subscores"]["dwell"] == 0.
    assert 0. < crosses_start["subscores"]["dwell"] < 1.
    assert after["subscores"]["dwell"] == 1. and missing["subscores"]["behavior"] == 0.
    assert after["stage_b_score"] > crosses_start["stage_b_score"] > before["stage_b_score"] > missing["stage_b_score"]


def test_full_candidate_scoring_keeps_cross_layer_match_beyond_legacy_cap():
    """Retain a good transition among thousands of higher-confidence reversed pairs."""
    tracks, sems = [], []
    for i in range(1502):
        tid = f"fixture_{i}"
        tracks.append(_make_track(tid, "2025-01-01T00:00:00Z", n=60, dt=20.))
        good = i == 1501
        planar_start = 590. if good else 0.
        speed_start = 0. if good else 600.
        sems.append(_sem(tid, [{"label": "跑道巡逻", "start_rel_t": planar_start, "end_rel_t": planar_start+550.,
                               "duration_s": 550., "confidence": 0.84 if good else 0.95}],
                         spd_segs=[{"label": "加速", "start_rel_t": speed_start, "end_rel_t": speed_start+600.,
                                    "duration_s": 600., "confidence": 0.84 if good else 0.95}]))
    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    question = {"样本编号": "candidate_pool_fixture", "文本查询": "先加速，随后跑道形机动。", "top_k": 1}
    result = trv.retrieve_for_question(question, corpus, simulate=True)
    assert result["结果"] == [{"序号": 1, "航迹编号": tracks[-1].track_id}]


def test_union_duration_retrieval_counts_cross_layer_overlap_once():
    """Rank by interval union and use the specified ascending identifier tie-break."""
    tracks, sems = [], []
    for tid, a0, a1, s0, s1 in [("tr_overlap", 0., 550., 100., 500.),
                               ("tr_b", 0., 260., 260., 560.),
                               ("tr_a", 0., 280., 280., 560.)]:
        tracks.append(_make_track(tid, "2025-01-01T00:00:00Z", n=60, dt=10.))
        sems.append(_sem(tid, [], alt_segs=[{"label": "爬升", "start_rel_t": a0, "end_rel_t": a1}],
                         spd_segs=[{"label": "加速", "start_rel_t": s0, "end_rel_t": s1}]))
    corpus = trv.TrackCorpusIndex(tracks, sems, geo_engine.TrackSpatialIndex(tracks))
    question = {"样本编号": "duration_union_fixture", "文本查询": "按爬升或加速的累计时长从长到短，重叠只计一次。", "top_k": 3}
    result = trv.retrieve_for_question(question, corpus, simulate=True)
    assert [item["航迹编号"] for item in result["结果"]] == ["tr_a", "tr_b", "tr_overlap"]
    raw = {"events": [{"event_id": "a", "canonical_label": "爬升"}, {"event_id": "b", "canonical_label": "加速"}],
           "overlaps": [{"event_a": "a", "event_b": "b", "min_overlap_s": None}]}
    with patch.object(tp, "call_llm_json", return_value=raw):
        parsed = tp.parse_retrieval_query(question)
    assert parsed.rank_by_union_duration and not parsed.overlaps


def test_observed_crossing_exactly_on_fix_retains_bracketing_observation():
    """An entry uses the preceding fix and an exit uses the next fix."""
    observations = np.array([0., 10., 20.])
    assert trv._crossing_bracket(observations, 10., entering=True) == (0., 10.)
    assert trv._crossing_bracket(observations, 10., entering=False) == (10., 20.)


def test_range_gate_keeps_missing_and_borderline_observations_eligible():
    """Preserve unknown evidence while demoting a documented range violation."""
    tracks = [
        _make_track("missing", "2025-01-01T00:00:00Z", alt_val=np.nan, spd_val=np.nan),
        _make_track("border", "2025-01-01T00:00:00Z", alt_val=1020., spd_val=101.),
        _make_track("violation", "2025-01-01T00:00:00Z", alt_val=4500., spd_val=180.),
    ]
    corpus = trv.TrackCorpusIndex(tracks, [_sem(t.track_id, []) for t in tracks], geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(global_alt_max=1000., global_spd_max=100.)
    rows = [trv._evaluate_track_against_query(corpus, i, parsed, {}, 1.) for i in range(len(tracks))]
    assert [row["hard_ok"] for row in rows] == [True, True, False]
    assert rows[1]["stage_b_score"] > rows[0]["stage_b_score"] > rows[2]["stage_b_score"]


def test_parser_reports_unexpected_and_missing_labels_with_modifier_guidance():
    question = {"样本编号": "staircase_repair", "文本查询": "顿挫的阶梯式爬升与跑道巡逻重合至少90秒。"}
    planar = {"event_id": "b", "layer": "planar", "canonical_label": "跑道巡逻"}
    wrong = {"events": [{"event_id": "a", "layer": "alt", "canonical_label": "下降"}, planar]}
    right = {"events": [{"event_id": "a", "layer": "alt", "canonical_label": "阶梯型爬升"}, planar]}
    with patch.object(tp, "call_llm_json", side_effect=[wrong, right]) as gateway:
        parsed = tp.parse_retrieval_query(question)
    assert gateway.call_count == 2
    prompt = gateway.call_args.args[0][-1]["content"]
    assert "含有原文未指明的行为 ['下降']" in prompt and "缺少明示行为 ['阶梯型上升']" in prompt
    assert "modifiers" in prompt
    assert [(e.canonical_label, e.modifiers) for e in parsed.events] == [("阶梯型上升", ["顿挫"]), ("跑道巡逻", [])]


@pytest.mark.parametrize("reversed_overlap", [False, True])
def test_parser_rejects_direct_transition_and_overlap_for_same_cross_layer_pair(reversed_overlap):
    question = {"样本编号": "contradictory_pair", "文本查询": "直线飞行直接转为下降。"}
    clean = {
        "events": [{"event_id": "a", "canonical_label": "直线飞行"}, {"event_id": "b", "canonical_label": "下降"}],
        "transitions": [{"from_event": "a", "to_event": "b", "direct": True}],
    }
    a, b = ("b", "a") if reversed_overlap else ("a", "b")
    conflict = {**clean, "overlaps": [{"event_a": a, "event_b": b, "relation": "overlap"}]}
    with patch.object(tp, "call_llm_json", side_effect=[conflict, clean]) as gateway:
        parsed = tp.parse_retrieval_query(question)
    assert gateway.call_count == 2 and "不能同时直接转移和重叠" in gateway.call_args.args[0][-1]["content"]
    assert parsed.transitions[0].direct and not parsed.overlaps


@pytest.mark.parametrize(("alias", "layer", "label"), [
    ("阶梯型爬升", "alt", "阶梯型上升"), ("阶梯式上升", "alt", "阶梯型上升"),
    ("阶梯式爬升", "alt", "阶梯型上升"), ("阶梯式下降", "alt", "阶梯型下降"),
    ("阶梯式加速", "spd", "阶梯型加速"), ("阶梯式减速", "spd", "阶梯型减速"),
])
def test_staircase_aliases_keep_canonical_label_and_attached_modifier(alias, layer, label):
    assert tp.normalize_behavior_label(alias) == (layer, label)
    parsed = tp._lexical_query(f"先小跨度的{alias}，随后往返巡航。", [])
    assert [(e.layer, e.canonical_label) for e in parsed.events] == [(layer, label), ("planar", "往返巡航")]
    assert parsed.events[0].modifiers == ["小跨度"]
    assert [(r.from_event, r.to_event, r.direct) for r in parsed.transitions] == [("e1", "e2", False)]


def test_parser_prefers_layer_hint_for_substring_matches():
    assert tp.normalize_behavior_label("往返巡航期间的匀速飞行过程", "spd") == ("spd", "速度保持")
    assert tp.normalize_behavior_label("往返巡航期间的匀速飞行过程", "planar") == ("planar", "往返巡航")


def test_nested_containment_binds_two_cross_layer_overlaps_and_one_inner_transition():
    text = "跑道巡逻期间，包含下降并直接转为高度稳定。"
    parsed = tp._lexical_query(text, [])
    assert [(e.layer, e.canonical_label) for e in parsed.events] == [
        ("planar", "跑道巡逻"), ("alt", "下降"), ("alt", "巡航保持")]
    assert {(r.event_a, r.event_b, r.relation) for r in parsed.overlaps} == {
        ("e1", "e2", "overlap"), ("e1", "e3", "overlap")}
    assert [(r.from_event, r.to_event, r.direct) for r in parsed.transitions] == [("e2", "e3", True)]

    staircase_example, containment_example = [json.loads(message["content"]) for message in tp._FEWSHOT_MESSAGES[-3::2]]
    assert staircase_example["events"][0]["modifiers"] and staircase_example["transitions"][0]["direct"] is False
    assert containment_example["transitions"][0]["direct"] and len(containment_example["overlaps"]) == 2


@pytest.mark.parametrize(("text", "field", "limit"), [
    ("飞行高度不少于1200米", "global_alt_min", 1200.),
    ("高度在2500 m以下", "global_alt_max", 2500.),
    ("速度大于等于144公里每小时", "global_spd_min", 40.),
    ("速度低于160米每秒", "global_spd_max", 160.),
])
def test_lexical_parser_accepts_single_sided_physical_bounds(text, field, limit):
    parsed = tp._lexical_query(text, [])
    assert getattr(parsed, field) == pytest.approx(limit)
    other = field.replace("_min", "_max") if field.endswith("_min") else field.replace("_max", "_min")
    assert getattr(parsed, other) is None


def test_lexical_parser_preserves_noon_local_limits_and_shared_region_negation():
    parsed = tp._lexical_query(
        "正午出发。短平台的阶梯式下降期间，高度不高于3100米、速度至少72千米/小时。"
        "不经过区域 E 和区域 D，但进入区域 A。", ["区域 A", "区域 D", "区域 E"])
    assert parsed.time_of_day == "中午"
    assert parsed.events[0].modifiers == ["短平台"]
    assert (parsed.events[0].during_alt_max, parsed.events[0].during_spd_min) == (3100., 20.)
    assert parsed.global_alt_max is None and parsed.global_spd_min is None
    assert {r.region_id: r.relation for r in parsed.region_relations} == {
        "区域 E": "not_pass_through", "区域 D": "not_pass_through", "区域 A": "pass_through"}


def test_lexical_parser_distinguishes_high_speed_from_maximum_speed():
    assert tp._lexical_query("只查找高速移动的航迹。", []).speed_modifier == "高速"
    highest = tp._lexical_query("最高速度不超过60m/s，观察最高速巡航。", [])
    assert highest.speed_modifier is None and highest.global_spd_max == 60.
    assert not highest.events[0].modifiers
    lexical = tp._lexical_query("大跨度的阶梯式加速，随后出现微波速度波动。", [])
    assert [event.modifiers for event in lexical.events] == [["大跨度"], ["微波"]]


def test_scalar_staircase_evidence_bridges_short_dropouts_without_filling_observations():
    track = _make_track("two_staircases", "2025-01-01T00:00:00Z", n=29, dt=10., alt_val=1000., spd_val=60.)
    track.alt[8:] += 180.
    track.alt[18:] += 300.
    track.spd[9:] += 8.
    track.spd[19:] += 12.
    track.alt[[8, 18]], track.alt_valid[[8, 18]] = [np.nan, 90000.], False
    track.spd[[9, 19]], track.spd_valid[[9, 19]] = [np.nan, 9000.], False
    kin = trv.compute_segment_kinematics(track, 0., 280.)
    assert (kin["step_count_alt"], kin["step_count_spd"]) == (2, 2)
    assert (kin["max_step_jump_alt"], kin["max_step_jump_spd"]) == (300., 12.)
    assert (kin["longest_plateau_s_alt"], kin["longest_plateau_s_spd"]) == (90., 80.)
    assert kin["plateau_frac_alt"] == pytest.approx(240. / 280.)
    assert kin["plateau_frac_spd"] == pytest.approx(240. / 280.)
    assert kin["climb_rate_active_p85"] == pytest.approx(14.1)
    assert kin["accel_active_p85"] == pytest.approx(.57)
    assert (kin["climb_rate_mean"], kin["accel_mean"]) == (0., 0.)
    assert kin["mean_alt"] == pytest.approx(track.alt[track.alt_valid].mean())
    assert kin["mean_spd"] == pytest.approx(track.spd[track.spd_valid].mean())


def test_scalar_staircase_evidence_excludes_long_gaps_and_preserves_slow_speed_ramp():
    track = _make_track("mixed_signals", "2025-01-01T00:00:00Z", n=29, dt=10., alt_val=1000., spd_val=60.)
    track.alt += 3. * (-1.)**np.arange(29)
    track.alt[13:] += 300.
    track.alt_valid[10:16] = False
    track.spd += .06 * track.rel_t
    kin = trv.compute_segment_kinematics(track, 0., 280.)
    assert kin["step_count_alt"] == 0 and kin["max_step_jump_alt"] == 0.
    assert kin["plateau_frac_alt"] == 1. and kin["climb_rate_active_p85"] is None
    assert kin["longest_plateau_s_alt"] == 120.
    assert kin["accel_active_p85"] == pytest.approx(.06)


def test_staircase_jump_accepts_a_continuously_observed_multi_fix_ramp_between_plateaus():
    track = _make_track("observed_step", "2025-01-01T00:00:00Z", n=29, dt=10., spd_val=60.)
    track.spd += np.clip((track.rel_t - 80.) / 5., 0., 16.)
    track.spd_valid[12] = False
    kin = trv.compute_segment_kinematics(track, 0., 280.)
    assert kin["step_count_spd"] == 1 and kin["max_step_jump_spd"] == pytest.approx(16.)
    assert kin["plateau_frac_spd"] == pytest.approx(200./280.)


def test_staircase_jump_preserves_short_plateau_across_a_single_missing_fix():
    track = _make_track("short_plateau", "2025-01-01T00:00:00Z", n=13, dt=10., spd_val=60.)
    track.spd[3:] += 8.
    track.pos_outlier[1] = True
    kin = trv.compute_segment_kinematics(track, 0., 120.)
    assert kin["step_count_spd"] == 1 and kin["max_step_jump_spd"] == pytest.approx(8.)


def test_candidate_merging_preserves_primary_boundaries_and_prioritizes_seven_primaries():
    event = tp.BehaviorEventSpec(layer="alt", canonical_label="下降")
    segments = [
        _segment("下降", 0., 80., .6), _segment("下降", 100., 200., .9),
        _segment("爬升", 200., 350., .60, second_label="下降", second_prob=.26),
        _segment("巡航保持", 365., 500., .60, second_label="下降", second_prob=.28),
        _segment("下降", 500., 600., .88),
    ]
    merged = trv._merged_matching_segments({"alt_segments": segments}, event)
    assert {(s["start_rel_t"], s["end_rel_t"], s["primary_match"]) for s in merged} == {
        (0., 200., True), (500., 600., True), (200., 500., False)}
    assert next(s for s in merged if s["start_rel_t"] == 0.)["match_weight"] == pytest.approx((.6*80 + .9*100) / 180)
    assert segments[0]["end_rel_t"] == 80.

    primaries = [_segment("下降", 300.*i, 300.*i+100., .1+i*.01) for i in range(8)]
    secondary = _segment("爬升", 2500., 3600., .51, second_label="下降", second_prob=.48)
    capped = trv._merged_matching_segments({"alt_segments": [*primaries, secondary]}, event)
    assert len(capped) == 7 and all(s["primary_match"] for s in capped)
    assert {s["start_rel_t"] for s in capped} == {s["start_rel_t"] for s in primaries[1:]}


def test_during_event_altitude_and_speed_gate_rejects_violations_and_accepts_missing():
    tracks = [_make_track(tid, "2025-01-01T00:00:00Z", alt_val=alt, spd_val=spd) for tid, alt, spd in (
        ("compliant", 1000., 55.), ("outside_alt", 5000., 55.), ("outside_spd", 1000., 180.),
        ("missing_both", np.nan, np.nan), ("unmatched", 1000., 55.),
    )]
    semantics = [_sem(t.track_id, [_segment("盘旋绕飞", 0., 600., .4 if i == 0 else .98)] if i < 4 else [])
                 for i, t in enumerate(tracks)]
    corpus = trv.TrackCorpusIndex(tracks, semantics, geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(events=[tp.BehaviorEventSpec(
        canonical_label="盘旋绕飞", during_alt_min=500., during_alt_max=1500., during_spd_max=60.)])
    rows = [trv._evaluate_track_against_query(corpus, i, parsed, {}, 1.) for i in range(len(tracks))]
    assert [row["relation_ok"] for row in rows] == [True, False, False, True, False]
    assert rows[3]["event_ranges"] == {"e1": .5}
    assert rows[0]["stage_b_score"] > max(row["stage_b_score"] for row in rows[1:3])


def test_dwell_prefers_one_visit_passing_each_relation_over_higher_failing_average():
    track = _make_track("two_visits", "2025-01-01T00:00:00Z")
    corpus = trv.TrackCorpusIndex([track], [_sem(track.track_id, [_segment("盘旋绕飞", 100., 600.)])],
                                  geo_engine.TrackSpatialIndex([track]))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(canonical_label="盘旋绕飞")],
        region_relations=[
            tp.RegionRelationSpec(region_id="R", relation="dwell_overlap", target_event_ids=["e1"], min_overlap_s=300.),
            tp.RegionRelationSpec(region_id="R", relation="dwell_exit_offset_from_event_start", target_event_ids=["e1"],
                                  offset_min_s=560., offset_max_s=600.),
        ],
    )
    # Failed visit has high average soft score but violates exit offset; passed visit satisfies BOTH constraints.
    failed, passed = (100., 450., True), (200., 660., True)
    failed_only = trv._evaluate_track_against_query(corpus, 0, parsed, {"R": [failed]}, 1.)
    both = trv._evaluate_track_against_query(corpus, 0, parsed, {"R": [failed, passed]}, 1.)
    assert not failed_only["relation_ok"] and both["relation_ok"]
    assert both["region_detail"][0]["dwell_min"] == [3.33, 11.0]


def test_dwell_overlap_credits_up_to_thirty_seconds_of_cadence_for_existing_overlap():
    track = _make_track("sparse_fixes", "2025-01-01T00:00:00Z", dt=60.)
    corpus = trv.TrackCorpusIndex([track], [_sem(track.track_id, [_segment("盘旋绕飞", 100., 600.)])],
                                  geo_engine.TrackSpatialIndex([track]))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(canonical_label="盘旋绕飞")],
        region_relations=[tp.RegionRelationSpec(region_id="R", relation="dwell_overlap", target_event_ids=["e1"],
                                                min_overlap_s=340.)],
    )
    crosses = trv._evaluate_track_against_query(corpus, 0, parsed, {"R": [(110., 400., True)]}, 1.)
    disjoint = trv._evaluate_track_against_query(corpus, 0, parsed, {"R": [(0., 95., True)]}, 1.)
    assert crosses["relation_ok"] and crosses["subscores"]["dwell"] == pytest.approx(320./340., abs=.001)
    assert not disjoint["relation_ok"] and disjoint["subscores"]["dwell"] == 0.


@pytest.mark.parametrize(("layer", "ramp"), [("alt", "下降"), ("alt", "爬升"), ("spd", "加速"), ("spd", "减速")])
def test_direct_handoff_can_begin_inside_sustained_straight_flight(layer, ramp):
    tracks, semantics = [], []
    cases = [(300., 820., None), (300., 820., 0.), (120., 820., None), (300., 1300., None), (300., 820., 235.)]
    for i, (start, end, cruise_begins) in enumerate(cases):
        track = _make_track(f"handoff_{i}", "2025-01-01T00:00:00Z")
        sem = _sem(track.track_id, [_segment("直线飞行", 0., 1200.)])
        sem[layer + "_segments"] = [_segment(ramp, start, end)]
        if cruise_begins is not None:
            sem["phase_segments"] = [_segment("航路巡航", cruise_begins, start)]
        tracks.append(track)
        semantics.append(sem)
    corpus = trv.TrackCorpusIndex(tracks, semantics, geo_engine.TrackSpatialIndex(tracks))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(event_id="straight", canonical_label="直线飞行", min_duration_s=320.),
                tp.BehaviorEventSpec(event_id="ramp", layer=layer, canonical_label=ramp)],
        transitions=[tp.TransitionSpec(from_event="straight", to_event="ramp", direct=True)],
    )
    rows = [trv._evaluate_track_against_query(corpus, i, parsed, {}, 1.) for i in range(len(cases))]
    assert [row["relation_ok"] for row in rows] == [True, True, False, False, True]
    assert rows[0]["subscores"]["relation"] == rows[1]["subscores"]["relation"] == 1.
    assert trv._MIN_RELATION_SCORE < rows[-1]["subscores"]["relation"] < 1.


def test_non_direct_cross_layer_transition_is_continuous_at_shared_start():
    source = _segment("下降", 100., 900.)
    scores = [trv._transition_score(source, _segment("减速", start, 920.), False, True, 20.)
              for start in (99.99, 100., 100.01, 130., 900.)]
    assert scores[0] == scores[1] == 0. and 0. < scores[2] < .001
    assert .35 < scores[3] < 1. and scores[4] == 1.


def test_qualitative_speed_orders_moving_tracks_and_demotes_stationary_low_speed():
    def score(word, speed):
        return trv._score_modifier_kinematics([word], {"mean_spd": speed}, "planar")

    assert score("龟速", 8.) > score("龟速", 20.) > score("龟速", 35.)
    assert score("低速", 8.) > score("低速", 20.) > score("低速", 35.) > score("低速", .2) > score("低速", 0.)
    assert score("高速", 240.) > score("高速", 195.4) > score("高速", 68.6)
    assert score("龟速", None) == .5


def test_track_speed_modifier_uses_median_and_contributes_with_complex_dwell():
    slow = _make_track("low_median", "2025-01-01T00:00:00Z", spd_val=20.)
    steady = _make_track("higher_median", "2025-01-01T00:00:00Z", spd_val=45.)
    slow.spd[-20:] = 150.
    tracks = [slow, steady]
    corpus = trv.TrackCorpusIndex(tracks, [_sem(t.track_id, [_segment("盘旋绕飞", 100., 700.)]) for t in tracks],
                                  geo_engine.TrackSpatialIndex(tracks))
    assert corpus.spd_p95[0] > corpus.spd_p95[1] and corpus.spd_median[0] < corpus.spd_median[1]
    parsed = tp.ParsedRetrievalQuery(
        speed_modifier="低速", events=[tp.BehaviorEventSpec(canonical_label="盘旋绕飞")],
        region_relations=[tp.RegionRelationSpec(region_id="R", relation="dwell_overlap", target_event_ids=["e1"],
                                                min_overlap_s=250.)],
    )
    rows = [trv._evaluate_track_against_query(corpus, i, parsed, {"R": [(100., 800., True)]}, 1.) for i in (0, 1)]
    assert rows[0]["stage_b_score"] > rows[1]["stage_b_score"]
    assert rows[0]["relation_ok"] and rows[1]["relation_ok"]


@pytest.mark.parametrize(("layer", "rate_key", "scale"), [("alt", "climb_rate", 100.), ("spd", "accel", 1.)])
def test_scalar_modifiers_use_motion_span_and_plateau_evidence(layer, rate_key, scale):
    flat = {rate_key + "_mean": 0., "delta_" + layer: 0., "plateau_frac_" + layer: 1.,
            "longest_plateau_s_" + layer: 600., "straightness": 1.}
    stair = {rate_key + "_mean": .04*scale, rate_key + "_active_p85": .09*scale,
             "delta_" + layer: 3.*scale, "step_count_" + layer: 2, "max_step_jump_" + layer: 2.*scale,
             "plateau_frac_" + layer: .65, "longest_plateau_s_" + layer: 150.}
    large = {**stair, "delta_" + layer: 25.*scale}
    shorter = {**stair, "longest_plateau_s_" + layer: 55.}
    wave = {**flat, "min_" + layer: 100., "max_" + layer: 100. + scale/2}

    def score(word, kin):
        return trv._score_modifier_kinematics([word], kin, layer)

    for word in ("长平台", "短平台", "顿挫", "平缓", "柔和", "缓慢"):
        assert score(word, stair) > score(word, flat) == 0.
    assert score("大跨度", large) > score("大跨度", stair)
    assert score("小跨度", stair) > score("小跨度", large)
    assert score("微波", wave) > score("微波", large) > score("微波", flat)
    assert score("短平台", shorter) > score("短平台", stair)
    assert score("长平台", stair) > score("长平台", shorter)

    consistent = {**stair, rate_key + "_active_p85": stair[rate_key + "_mean"], "straightness": .2}
    assert score("精准", consistent) > score("精准", {**stair, "straightness": 1.})
    assert score("精准", {**consistent, "straightness": 1.}) == score("精准", consistent)


def test_altitude_steepness_half_saturates_at_empirical_active_and_mean_rates():
    kin = {"climb_rate_mean": -12., "climb_rate_active_p85": 14.}
    for mod in ("陡峭", "急促", "骤降", "断崖式"):
        assert trv._score_modifier_kinematics([mod], kin, "alt") == pytest.approx(.5)


def test_rerank_encodes_relation_gate_and_requested_kinematics_within_expanded_budget():
    track = _make_track("evidence", "2025-01-01T00:00:00Z")
    corpus = trv.TrackCorpusIndex([track], [_sem(track.track_id, [])], geo_engine.TrackSpatialIndex([track]))
    parsed = tp.ParsedRetrievalQuery(speed_modifier="高速", events=[
        tp.BehaviorEventSpec(event_id="plain", canonical_label="起飞"),
        tp.BehaviorEventSpec(event_id="straight", canonical_label="直线飞行", modifiers=["精准"]),
        tp.BehaviorEventSpec(event_id="height", layer="alt", canonical_label="爬升", modifiers=["大仰角"],
                             during_alt_max=2000.),
        tp.BehaviorEventSpec(event_id="speed", layer="spd", canonical_label="阶梯型减速", modifiers=["顿挫"]),
    ])
    all_kin = {
        "straightness": .91, "climb_rate_mean": 1.2, "climb_rate_active_p85": 2.3, "delta_alt": 41.,
        "climb_angle_p85_deg": 6.7, "plateau_frac_alt": .3, "longest_plateau_s_alt": 78.,
        "max_step_jump_alt": 19., "step_count_alt": 1, "accel_mean": -.03, "accel_active_p85": .4,
        "delta_spd": -3.4, "max_step_jump_spd": 1.3, "step_count_spd": 2, "plateau_frac_spd": .7,
        "longest_plateau_s_spd": 90.,
    }
    item = trv._evaluate_track_against_query(corpus, 0, parsed, {}, 1.)
    item.update(assigned={e.event_id: {**_segment(e.canonical_label, 0., 60.), "match_weight": .9} for e in parsed.events},
                kinematics={e.event_id: all_kin for e in parsed.events if e.modifiers}, event_ranges={"height": .24})
    shortlist = [{**item, "track_id": f"candidate_{i}", "region_presence": {"区域 " + "航"*60: 1}} for i in range(35)]
    system, user = trv._rerank_messages(corpus, shortlist, "查询飞行阶段和修饰条件", parsed, 20)
    assert "恰好20个" in system["content"]
    assert "ranked_indices" in system["content"] and "analysis" not in system["content"]
    assert 5200 < len(system["content"].encode()) + len(user["content"].encode()) <= 16000
    header, *lines = user["content"].splitlines()[1:]
    assert len(lines) == len(shortlist)
    assert {"climb_rate_active_p85", "climb_angle_p85_deg", "longest_plateau_s_spd", "step_count_spd",
            "delta_alt", "straightness"} <= set(header.replace("(", ",").replace(")", ",").split(","))
    rich = json.loads(lines[0])
    assert rich[2:4] == [1, 0]
    plain, straight, height, speed = rich[7]
    assert plain == [0., 1., .9] and straight == [0., 1., .9, .91]
    assert height[3] == .24 and height[-1] == 6.7
    assert speed[3:] == [-.03, .4, -3.4, 1.3, .7, 90., 2]


@pytest.mark.parametrize("constraint", ["global_alt", "global_spd", "global_modifier", "event_modifier", "event_range"])
def test_union_duration_fast_path_respects_ranges_and_modifiers(constraint):
    tracks = [_make_track("fitting", "2025-01-01T00:00:00Z", alt_val=1200., spd_val=18.),
              _make_track("longer", "2025-01-01T00:00:00Z", alt_val=8500., spd_val=230.)]
    corpus = trv.TrackCorpusIndex(tracks, [_sem(t.track_id, [_segment("直线飞行", 0., 1000.+400.*i)])
                                           for i, t in enumerate(tracks)], geo_engine.TrackSpatialIndex(tracks))
    event_opts = {"event_modifier": {"modifiers": ["低速"]}, "event_range": {"during_alt_max": 1500.}}
    parsed_opts = {"global_alt": {"global_alt_max": 1500.}, "global_spd": {"global_spd_max": 30.},
                   "global_modifier": {"speed_modifier": "低速"}}
    parsed = tp.ParsedRetrievalQuery(
        rank_by_union_duration=True, events=[tp.BehaviorEventSpec(canonical_label="直线飞行", **event_opts.get(constraint, {}))],
        **parsed_opts.get(constraint, {}),
    )
    with patch.object(trv, "parse_retrieval_query", return_value=parsed):
        result = trv.retrieve_for_question({"样本编号": "constrained_duration", "文本查询": "按累计时长降序", "top_k": 1},
                                            corpus, simulate=True)
    assert result["结果"][0]["航迹编号"] == "fitting"


def test_round1_p1_11_explicit_local_speed_violation_fails_relation_ok():
    track = _make_track("fast_57", "2025-01-01T00:00:00Z", alt_val=3000., spd_val=57.0)
    corpus = trv.TrackCorpusIndex([track], [_sem(track.track_id, [_segment("盘旋绕飞", 0., 600.)])],
                                  geo_engine.TrackSpatialIndex([track]))
    parsed = tp.ParsedRetrievalQuery(
        events=[tp.BehaviorEventSpec(canonical_label="盘旋绕飞", during_spd_max=200.0 / 3.6)],
    )
    row = trv._evaluate_track_against_query(corpus, 0, parsed, {}, 1.)
    assert row["relation_ok"] is False


def test_round1_p1_13_alternating_nans_still_score_span_and_active_rate_modifiers():
    kin_alt = {
        "climb_rate_mean": None,
        "climb_rate_active_p85": 1.0,
        "min_alt": 1000.0,
        "max_alt": 1600.0,
        "delta_alt": 600.0,
        "max_step_jump_alt": 0.0,
        "plateau_frac_alt": 0.0,
        "longest_plateau_s_alt": 0.0,
        "step_count_alt": 0,
    }
    s_span = trv._score_modifier_kinematics(["大跨度"], kin_alt, "alt")
    s_slow = trv._score_modifier_kinematics(["缓慢"], kin_alt, "alt")
    assert s_span != 0.5 and 0.4 < s_span < 0.6
    assert s_slow > 0.75


def test_round1_p1_8_and_9_singleton_dwell_target_and_repeated_events():
    # P1 #8: singleton dwell target bound to wrong event must be repaired to lexical target e1
    q_single = "请找出在区域A停留期间完整包含跑道巡逻，并曾直线飞行的航迹"
    lex_single = tp.ParsedRetrievalQuery(
        events=[
            tp.BehaviorEventSpec(event_id="e1", layer="planar", canonical_label="跑道巡逻"),
            tp.BehaviorEventSpec(event_id="e2", layer="planar", canonical_label="直线飞行"),
        ],
        region_relations=[
            tp.RegionRelationSpec(region_id="A", relation="dwell_contains_event", target_event_ids=["e1"]),
        ],
    )
    bad_single = tp.ParsedRetrievalQuery(
        events=[
            tp.BehaviorEventSpec(event_id="e1", layer="planar", canonical_label="跑道巡逻"),
            tp.BehaviorEventSpec(event_id="e2", layer="planar", canonical_label="直线飞行"),
        ],
        region_relations=[
            tp.RegionRelationSpec(region_id="A", relation="dwell_contains_event", target_event_ids=["e2"]),
        ],
    )
    tp._validate_model_parse(bad_single, lex_single, q_single)
    assert bad_single.region_relations[0].target_event_ids == ["e1"]

    # P1 #9: repeated climb events (300s then orbit then 600s) retain distinct occurrence identities
    q_rep = "先爬升至少5分钟，随后盘旋绕飞，之后再次爬升至少10分钟"
    lex_rep = tp.ParsedRetrievalQuery(
        events=[
            tp.BehaviorEventSpec(event_id="e1", layer="alt", canonical_label="爬升", min_duration_s=300.0),
            tp.BehaviorEventSpec(event_id="e2", layer="planar", canonical_label="盘旋绕飞"),
            tp.BehaviorEventSpec(event_id="e3", layer="alt", canonical_label="爬升", min_duration_s=600.0),
        ],
        transitions=[
            tp.TransitionSpec(from_event="e1", to_event="e2", direct=False),
            tp.TransitionSpec(from_event="e2", to_event="e3", direct=False),
        ],
    )
    rep = lex_rep.model_copy(deep=True)
    tp._validate_model_parse(rep, lex_rep, q_rep)
    assert [(e.event_id, e.min_duration_s) for e in rep.events] == [("e1", 300.0), ("e2", None), ("e3", 600.0)]
