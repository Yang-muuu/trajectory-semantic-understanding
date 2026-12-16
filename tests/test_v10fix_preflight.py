"""Targeted regression tests for every P0/P1/P2 defect fixed in v10fix pre-flight."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import common
import llm_client
import main as cli_main
import task1_solver as t1
import task2_parser as t2p
import task2_retriever as t2r
from track_cleaner import clean_track_from_arrays


def _make_track(rel_t, alt, spd, lon=None, lat=None, track_id="trk"):
    n = len(rel_t)
    ts = 1742029200.0 + np.asarray(rel_t, dtype=float)
    lon_arr = np.linspace(116.0, 116.0 + 0.002 * max(1, n - 1), n) if lon is None else np.asarray(lon, dtype=float)
    lat_arr = np.full(n, 39.0) if lat is None else np.asarray(lat, dtype=float)
    return clean_track_from_arrays(track_id, ts, lon_arr, lat_arr, np.asarray(alt, dtype=float), np.asarray(spd, dtype=float))


def test_shared_print_lock_across_all_modules():
    assert common.PRINT_LOCK is llm_client._PRINT_LOCK
    assert common.PRINT_LOCK is t1._PRINT_LOCK
    assert common.PRINT_LOCK is t2r._PRINT_LOCK


def test_dp_scalar_costs_preserves_outer_endpoint_deceleration():
    """Outer track boundary must not be smoothed away by 3-point median (preserves genuine terminal speed transitions)."""
    rel_t = np.concatenate([np.linspace(0, 13310, 40), np.linspace(13320, 13785, 8), np.array([13832.0])])
    spd = np.concatenate([np.full(40, 202.0), np.linspace(204.0, 217.0, 8), np.array([175.6])])
    alt = np.full(len(rel_t), 8000.0)
    track = _make_track(rel_t, alt, spd)
    parsed = {
        "A": ["速度保持", "加速", "减速"],
        "D": ["减速", "速度保持", "加速"],
    }
    costs, _ = t1._dp_stage_alignment(track, parsed, "spd")
    assert costs["A"] < costs["D"]


def test_claim_spans_rejects_compound_descent_then_level():
    """Compound '开始下降后，...平飞至' must not span the descent as level flight."""
    rel_t = np.linspace(0, 2400, 121)
    alt = np.where(rel_t <= 1200, 11293.0 - (11293.0 - 4260.0) * (rel_t / 1200.0), 4260.0)
    spd = np.full(121, 200.0)
    track = _make_track(rel_t, alt, spd)
    # 1742029200 = 2025-03-15 09:00:00 UTC
    clause_compound = "09时00分00秒开始第一次下降后，飞机在约4260米高度平飞至09时40分00秒。"
    spans = list(t1._claim_spans(clause_compound, track))
    assert not any("平飞" in c and (b - a) > 2000 for a, b, c in spans)

    clause_simple = "09时20分00秒后保持4260米平飞直至09时40分00秒。"
    spans_ok = list(t1._claim_spans(clause_simple, track))
    assert any("平飞" in c and a == pytest.approx(1200.0) and b == pytest.approx(2400.0) for a, b, c in spans_ok)


def test_joint_contrast_matches_gradual_speed_main_cost():
    """_joint_contrast must receive precomputed cumulative speed deltas matching _observed_joint_cost."""
    blocks = [
        {"t0": i * 30.0, "t1": (i + 1) * 30.0, "n_pts": 5, "straightness": 0.99,
         "net_turn_deg": 0.0, "abs_turn_deg": 0.0, "alt_slope_ms": 0.0,
         "spd_start": 50.0 + i, "spd_end": 51.0 + i, "delta_spd": 1.0, "spd_slope_ms2": 1.0 / 30.0}
        for i in range(8)
    ]
    accel_seq = [("直线飞行", "巡航保持", "加速"), ("直线飞行", "巡航保持", "加速")]
    hold_seq = [("直线飞行", "巡航保持", "速度保持"), ("直线飞行", "巡航保持", "速度保持")]
    main_accel = t1._observed_joint_cost(accel_seq, blocks)
    main_hold = t1._observed_joint_cost(hold_seq, blocks)
    assert main_accel < main_hold
    ev = {
        "blocks_8": blocks,
        "option_alignment_cost": {"A": 0.10, "B": 0.12},
        "parsed_option_sequences": {"A": accel_seq, "B": hold_seq},
    }
    contrast = t1._joint_contrast(ev)
    assert contrast["A"]["physical_cost"] < contrast["B"]["physical_cost"]


def test_1c_negation_and_neural_boundary_margin():
    """Negated phase-violation / extremum clauses and <15s neural boundaries must not produce hard bans."""
    region = {
        "visits": [{
            "start_rel_t": 0.0, "end_rel_t": 300.0,
            "phases": [
                {"flight_phase": "航路巡航", "start_rel_t": 0.0, "end_rel_t": 150.0,
                 "orig_start_rel_t": 0.0, "orig_end_rel_t": 150.0, "speed_violation": {"overlap_s": 50.0}},
                {"flight_phase": "进近", "start_rel_t": 150.0, "end_rel_t": 300.0,
                 "orig_start_rel_t": 150.0, "orig_end_rel_t": 300.0, "speed_violation": {"overlap_s": 0.0}},
            ],
            "visit_profile": [],
        }],
        "speed_violation_intervals_rel": [(100.0, 145.0)],  # 5s from 进近 start
        "speed_min": {"time_rel": 150.0, "value": 60.0},
    }
    # Negated violation must not yield False
    neg_facts = list(t1._region_clause_checks("区域a未在进近阶段内存在超速记录", {"a": region}))
    assert not any(status is False for status, _ in neg_facts)
    # Near-boundary (<15s) positive violation yields soft None, not hard False
    near_facts = list(t1._region_clause_checks("区域a在进近阶段内存在超速记录", {"a": region}))
    assert near_facts and all(status is None for status, _ in near_facts)
    # Exact boundary extremum (t == edge) yields soft None, not False
    edge_facts = list(t1._region_clause_checks("区域a最低速度出现在进近阶段开始之前", {"a": region}))
    assert edge_facts and all(status is None for status, _ in edge_facts)
    # Negated extremum yields nothing
    neg_ext = list(t1._region_clause_checks("区域a最低速度未出现在进近阶段开始之前", {"a": region}))
    assert not neg_ext


def test_stationary_and_turn_magnitude_precision():
    """'滑行道'/'飞行前' must not trigger stationary contradiction; huge angle error must not mark 吻合."""
    rel_t = np.linspace(0, 300, 31)
    track = _make_track(rel_t, np.zeros(31), np.zeros(31), lon=np.full(31, 116.0), lat=np.full(31, 39.0))
    checks = t1._narrative_checks(track, {"A": "09时00分00秒至09时05分00秒期间，目标停放在滑行道旁等待，飞行前停止移动。"})
    assert not any(line.startswith("矛盾") for line in checks["A"])

    # Turn magnitude mismatch: claimed 41 deg vs measured -141 deg
    angles = np.linspace(0, -np.deg2rad(141.0), 25)
    t_turn = np.linspace(0, 120, 25)
    lon = 116.0 + 0.01 * np.cumsum(np.cos(angles)) / 25.0
    lat = 39.0 + 0.01 * np.cumsum(np.sin(angles)) / 25.0
    tr_turn = _make_track(t_turn, np.full(25, 3000.0), np.full(25, 100.0), lon=lon, lat=lat)
    ix = np.arange(25)
    motion = {"net_turn_deg": -141.0, "abs_turn_deg": 141.0}
    state, _ = t1._turn_claim(tr_turn, ix, motion, "左转", clause="左转约41度")
    assert state == "待核"


def test_task1_global_deadline_sheds_extra_votes_without_failing_primary(monkeypatch):
    """Expired global run deadline must shed vote2/3/4 while keeping primary valid under strict mode."""
    monkeypatch.setenv("B01_RUN_DEADLINE_EPOCH", str(time.time() + 1200.0))  # < 4500s vote reserve
    monkeypatch.setenv("B01_STRICT_NO_FALLBACK", "1")
    sample = {"样本编号": "s1", "文本指令": "判断航迹\nA. 甲\nB. 乙\nC. 丙\nD. 丁"}
    options = dict(zip("ABCD", "甲乙丙丁"))
    ev = {"option_claim_checks": {"A": ["待核"], "B": [], "C": [], "D": []}, "phase_contrasts": [[1]]}
    with patch.object(t1, "build_task1_evidence", return_value=("1A", ev, options)), \
         patch.object(t1, "call_llm_json", return_value={"answer": "A"}) as hub:
        out = t1.solve_task1_sample(sample, None, precomputed_track=object(), precomputed_sem={}, simulate=False)
    assert out["结果"] == "A"
    assert hub.call_count == 1


def test_task2_parser_strips_fabricated_bounds_and_enables_think_salvage(monkeypatch):
    """Stage A must clear unsupported LLM-invented alt/spd bounds and allow think salvage on complex queries."""
    q = {
        "样本编号": "r1",
        "文本查询": "检索盘旋绕飞与爬升存在重叠，随后直接衔接八字绕飞且持续不少于2分钟，并在区域a持续停留的航迹。",
        "区域": [{"区域编号": "a", "坐标": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
        "top_k": 10,
    }
    captured = []

    def fake_llm(messages, **kwargs):
        captured.append(kwargs["allow_repair"])
        return {
            "events": [
                {"event_id": "e1", "layer": "planar", "canonical_label": "盘旋绕飞", "during_spd_max": 0.0},
                {"event_id": "e2", "layer": "alt", "canonical_label": "爬升"},
                {"event_id": "e3", "layer": "planar", "canonical_label": "八字绕飞", "min_duration_s": 120.0},
            ],
            "overlaps": [{"event_a": "e1", "event_b": "e2"}],
            "transitions": [{"from_event": "e2", "to_event": "e3", "direct": True}],
            "region_relations": [{"region_id": "a", "relation": "pass_through"}],
            "global_alt_min": 45000.0,
        }

    with patch.object(t2p, "call_llm_json", side_effect=fake_llm):
        parsed = t2p.parse_retrieval_query(q, simulate=False)
    assert captured == [True]
    assert parsed.global_alt_min is None
    assert parsed.events[0].during_spd_max is None

    # Expired run deadline bypasses LLM cleanly to lexical parse
    monkeypatch.setenv("B01_RUN_DEADLINE_EPOCH", str(time.time() - 5.0))
    with patch.object(t2p, "call_llm_json", side_effect=AssertionError("should not call LLM")):
        lex = t2p.parse_retrieval_query(q, simulate=False)
    assert len(lex.events) == 3


def test_task2_ask_ranking_strict_transport_and_deadline_fallback(monkeypatch):
    """Strict mode must raise on repeated transport errors; thinking timeout must allow fast fallback."""
    shortlist = [{"track_id": f"t{i}"} for i in range(12)]
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    # 1. Repeated transport under strict mode raises instead of silently returning []
    monkeypatch.setenv("B01_STRICT_NO_FALLBACK", "1")
    with patch.object(t2r, "call_llm_json", side_effect=RuntimeError("无法连接模型服务")):
        with pytest.raises(RuntimeError, match="transport"):
            t2r._ask_ranking(msgs, "q1", shortlist, 12, 10, False, think=False)

    # 2. Thinking attempt 0 expires at primary_deadline, attempt 1 still runs fast non-thinking via fallback_deadline
    calls = []
    def fake_rank(req, **kw):
        calls.append((kw["enable_thinking"], kw["max_tokens"]))
        if len(calls) == 1:
            raise RuntimeError("模型调用已超出问题时限")
        return {"ranked_indices": list(range(1, 11))}

    now = time.monotonic()
    with patch.object(t2r, "call_llm_json", side_effect=fake_rank):
        order, errs = t2r._ask_ranking(msgs, "q2", shortlist, 12, 10, False, think=True,
                                       deadline=now + 0.05, fallback_budget_s=45.0, run_deadline=now + 60.0)
    assert calls == [(True, 2560), (False, 192)]
    assert len(order) == 10 and errs == ["timeout"]


def test_llm_client_letter_allowed_choices_and_cancel_on_error(monkeypatch):
    """choice_mode='letter' must enforce allowed_choices; batch_execute cancels queued items on error."""
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    with patch.object(llm_client, "_request_content", return_value="B"):
        with pytest.raises(llm_client.OutputError):
            llm_client.call_llm_json([{"role": "user", "content": "q"}], sample_id="s",
                                     simulate=False, choice_mode="letter", allowed_choices=["A", "C"])
    with patch.object(llm_client, "_request_content", return_value="C"):
        res = llm_client.call_llm_json([{"role": "user", "content": "q"}], sample_id="s",
                                       simulate=False, choice_mode="letter", allowed_choices=["A", "C"])
        assert res == {"answer": "C"}

    started = []
    def worker(x):
        started.append(x)
        if x == 0:
            raise ValueError("boom")
        time.sleep(0.2)
        return x

    with pytest.raises(ValueError, match="boom"):
        llm_client.batch_execute(range(20), worker, max_workers=2)
    assert len(started) < 10


def test_task_progress_flush_saves_partial_batch(tmp_path, monkeypatch):
    """TaskProgress.flush must persist <10 buffered completions so errors lose zero completed items."""
    monkeypatch.setenv("B01_CHECKPOINT_KEY", "b" * 64)
    monkeypatch.setenv("LLM_SIMULATE", "0")
    qs = [{"样本编号": f"q{i}"} for i in range(15)]
    p = cli_main.TaskProgress(tmp_path, "task1", qs)
    for q in qs[:7]:
        p.accept({**q, "结果": "A"})
    p.flush()
    reloaded = cli_main.TaskProgress(tmp_path, "task1", qs)
    assert len(reloaded.done) == 7
