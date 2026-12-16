"""Synthetic physical trajectories and retrieval invariants for v7."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from track_cleaner import clean_track_from_arrays
import physics_segmenter as physics


def flight(t, alt=900., spd=60., x=None, y=0., name="flight"):
    t = np.asarray(t, float)
    x = t * 60 if x is None else x
    lon, lat = np.degrees(np.broadcast_arrays(x, y) / np.float64(6371008.8))
    return clean_track_from_arrays(name, t, lon, lat, np.broadcast_to(alt, t.shape), np.broadcast_to(spd, t.shape))


def test_empty_heads():
    assert physics.analyze_track_physics(flight([])) == {
        h + "_segments": [] for h in ("alt", "spd", "planar", "phase")
    }


def test_shifted_blocks_reanchor_and_preserve_declared_time():
    from track_cleaner import _clean_observations
    t = np.arange(0., 310., 5.)
    for shift in (-600., 900.):
        times = t.copy()
        times[16:27] += shift
        tr = flight(times, 5 + 10*t, 60., x=60*t)
        assert tr.pos_outlier.sum() == 11
        good = ~tr.pos_outlier
        assert tr.start_epoch == 0 and tr.rel_t[good][0] == 0
        assert np.isnan(tr.climb_rate_ms[good][0])
        np.testing.assert_allclose(tr.ground_speed_ms[good][1:], 60.)
        np.testing.assert_allclose(tr.climb_rate_ms[good][1:], 10.)
        assert not tr.alt_valid[~good].any()
        declared = _clean_observations("json", np.column_stack(
            (tr.rel_t, tr.lon, tr.lat, tr.alt, tr.spd, tr.hdg)), 100.)
        assert declared.start_epoch == 100. and not declared.pos_outlier.any()


def test_radar_gap_is_forward_motion():
    t = np.arange(70.) * 8.
    for edge in (12, 60):
        times = t.copy()
        times[edge:] += 700.
        tr = flight(times, 5 + 4*times)
        assert not tr.pos_outlier.any()
        assert tr.dt[edge] == 708.


def heads(tr):
    return {key.split("_")[0]: {s["label"]: s for s in segs}
            for key, segs in physics.analyze_track_physics(tr).items()}


def test_short_edges_and_single_ramp_hold():
    t = np.arange(0., 602., 2.)
    h = heads(flight(t, 500+np.maximum(0., t-580)*7, 20+np.minimum(t, 32)*.8))
    assert h["alt"]["爬升"]["start_rel_t"] == 580.
    assert h["spd"]["加速"]["end_rel_t"] == 32.
    assert "巡航保持" in h["alt"] and "速度保持" in h["spd"]
    assert not any("阶梯" in label for layer in h.values() for label in layer)


def test_both_step_directions_and_missing_observations():
    t = np.arange(0., 212., 2.)
    steps = np.clip((t-30)/12, 0, 1) + np.clip((t-100)/10, 0, 1)
    for sign, altitude, speed in ((1, "阶梯型上升", "阶梯型加速"), (-1, "阶梯型下降", "阶梯型减速")):
        h = heads(flight(t, 1500+sign*steps*200, 80+sign*steps*6))
        assert altitude in h["alt"] and speed in h["spd"]
    y = np.where((t > 20) & (t < 190), np.nan, 60+20*steps)
    assert "加速" not in heads(flight(t, spd=y))["spd"]


def test_one_reversal_is_not_periodic():
    t = np.arange(0., 202., 2.)
    h = heads(flight(t, spd=60+.2*abs(t-100)))
    assert set(h["spd"]) == {"加速", "减速"}
    wave = np.sin(t*np.pi/40)
    h = heads(flight(t, 1500+100*wave, 60+8*wave))
    assert "速度周期波动" in h["spd"] and "高度周期波动" in h["alt"]


def test_ground_and_terminal_phases():
    t = np.arange(0., 252., 2.)
    dep = heads(flight(t, 5+13*t, 5+.25*t))
    assert dep["phase"]["起飞"]["confidence"] >= .90
    assert dep["planar"]["起飞"]["end_rel_t"] == t[-1]
    arrival = heads(flight(t, np.maximum(300, 1500-8*t), 110-.2*t))
    assert arrival["phase"]["进近"]["end_rel_t"] == t[-1]
    ground = heads(flight(t, 10., np.where(t < 60., 0., 10.), x=10*np.maximum(t-60., 0.)))
    assert {"地面停放", "滑行"} <= ground["phase"].keys()


def test_orbit_figure_eight_and_straight():
    t = np.arange(0., 602., 2.)
    angle = t*np.pi/150
    orbit = flight(t, x=2000*np.sin(angle), y=2000*np.cos(angle))
    eight = flight(t, x=3000*np.sin(angle), y=1500*np.sin(2*angle))
    assert "盘旋绕飞" in heads(orbit)["planar"]
    assert "八字绕飞" in heads(eight)["planar"]
    assert physics.classify_straight_vs_cruise(flight(t), 0, 600) == "巡航"
    assert physics.classify_straight_vs_cruise(flight(t, 500+t), 0, 600) == "直线飞行"


def test_taxi_loops_keep_ground_phase_without_airborne_maneuvers():
    t = np.arange(0., 602., 2.)
    angle = t*np.pi/150.
    for y in (380*np.cos(angle), 190*np.sin(2*angle)):
        h = heads(flight(t, 10., 8., x=380*np.sin(angle), y=y))
        assert "滑行" in h["phase"] and "滑行" in h["planar"]
        assert {"八字绕飞", "盘旋绕飞", "跑道巡逻", "往返巡航"}.isdisjoint(h["planar"])
    for alt, spd, allowed in ((np.nan, 8., False), (10., np.nan, False), (900., 8., True)):
        h = heads(flight(t, alt, spd, x=380*np.sin(angle), y=380*np.cos(angle)))
        assert ("盘旋绕飞" in h["planar"]) == allowed


def test_waves_retain_ramps_and_shelves_and_merge_small_level_steps():
    t = np.arange(0., 205., 5.)
    wave = np.interp(t, np.arange(0., 201., 25.), [0, 1, 1, 0, 0, 1, 1, 0, 0])
    h = heads(flight(t, 1000+200*wave, 60+10*wave))
    assert {"高度周期波动", "巡航保持", "爬升", "下降"} <= h["alt"].keys()
    assert {"速度周期波动", "速度保持", "加速", "减速"} <= h["spd"].keys()
    t = t[:16]
    strips = physics.analyze_track_physics(flight(t, spd=60+np.minimum(t//25, 2)))["spd_segments"]
    assert [(s["label"], s["start_rel_t"], s["end_rel_t"]) for s in strips] == [("速度保持", 0., 75.)]
    excursion = flight(t, spd=np.where((t >= 30.) & (t <= 40.), 68., 60.))
    assert sum(s["label"] == "速度保持" for s in physics.analyze_track_physics(excursion)["spd_segments"]) == 2


def test_staircases_across_cleaned_gap_trim_reversals_and_respect_cruise_cap():
    t = np.r_[np.arange(0., 105., 5.), np.arange(240., 325., 5.)]
    for values in ([70., 74., 70., 67.7, 56.4, 42.5, 47.],
                   [70., 80.6, 64.7, 64.6, 49.6, 48.7, 52.]):
        spd = np.interp(t, [0., 20., 60., 100., 240., 300., 320.], values)
        h = heads(flight(t, alt=3000.-20*spd, spd=spd))
        for layer, label in (("spd", "阶梯型减速"), ("alt", "阶梯型上升")):
            s = h[layer][label]
            assert (s["start_rel_t"], s["end_rel_t"], s["confidence"]) == (20., 300., .90)
        assert "阶梯型减速" not in heads(flight(t+105.*(t >= 240.), spd=spd))["spd"]
    t = np.arange(0., 505., 5.)
    for clock in (t, t[(t <= 180.) | (t >= 320.)]):
        spd = np.interp(clock, [0., 50., 450., 500.], [80., 70., 70., 55.])
        assert "阶梯型减速" not in heads(flight(clock, spd=spd))["spd"]


def test_long_grid_activates_before_old_threshold():
    import neural_segmenter as ns
    tr = flight(np.arange(0., 4201., 10.))
    assert len(ns.extract_track_grid_features(tr)[0]) <= 512
    grid = ns.extract_track_grid_features(tr, max_frames=3072, spacing_s=5.)[0]
    assert 512 < len(grid) <= 3072 and grid[-1] == tr.rel_t[-1]


def test_hub_guard_and_fast_path():
    import task2_parser as parser
    import pytest
    from unittest.mock import patch
    text = "处于龟速范围、经过区域A"
    with patch.object(parser, "call_llm_json") as hub:
        query = parser.parse_retrieval_query({"样本编号": "filter", "文本查询": text, "区域": [{"区域编号": "区域A"}]})
        seq = parser.parse_retrieval_query({"样本编号": "sequence", "文本查询": "先爬升，随后下降"})
        hub.assert_not_called()
    assert query.speed_modifier == "龟速" and not query.events
    assert len(seq.transitions) == 1
    bad = query.model_copy(deep=True)
    bad.events.append(parser.BehaviorEventSpec(canonical_label="直线飞行"))
    with pytest.raises(ValueError, match="原文未包含行为词"):
        parser._validate_model_parse(bad, query, text)
    bad.events.clear()
    bad.speed_modifier = "高速"
    with pytest.raises(ValueError, match="速度"):
        parser._validate_model_parse(bad, query, text)


def test_three_source_matches_and_deduplication():
    import task2_retriever as r
    ev = r.BehaviorEventSpec(canonical_label="起飞")
    make = lambda a: physics._segment("起飞", a, a+100, .94)
    neural = {**make(0), "confidence": .75, "source": "neural"}
    sem = {"phase_segments": [neural], "window_segments": {"planar": [{**neural, "start_rel_t": 200, "end_rel_t": 300}]},
           "physics_segments": {"planar_segments": [make(5)], "phase_segments": [make(5)]}}
    matches = r._merged_matching_segments(sem, ev)
    assert len(matches) == 2 and all(x["primary_match"] for x in matches)
    assert matches[0]["source"] == "physics" and matches[0]["start_rel_t"] == 5
    assert matches[0]["match_weight"] > .9 and "primary_match" not in neural


def test_window_confidence_band_requires_primary_and_duration_support():
    import task2_retriever as r
    ev = r.BehaviorEventSpec(layer="spd", canonical_label="减速", min_duration_s=120.)
    for conf, duration, primary, accepted in (
            (.48, 120., True, True), (.36, 120., True, False), (.45, 90., True, True),
            (.48, 89., True, False), (.48, 120., False, False), (.50, 89., False, True)):
        seg = physics._segment("减速" if primary else "速度保持", 0., duration, conf)
        seg.update(source="window", second_label="减速", second_prob=.2)
        assert bool(r._merged_matching_segments({"window_segments": {"spd": [seg]}}, ev)) == accepted


def test_plain_deceleration_delta_is_only_computed_in_shortlist(monkeypatch):
    import json
    from unittest.mock import patch
    import task2_retriever as r
    monkeypatch.setenv("B01_CONTEXT_TOKENS", "16384")
    t = np.arange(0., 205., 5.)
    tr = flight(t, spd=80.-.1*t)
    sem = {"spd_segments": [physics._segment("减速", 20., 180., .95)]}
    corpus = r.TrackCorpusIndex([tr], [sem], r.TrackSpatialIndex([tr]))
    query = r.ParsedRetrievalQuery(events=[r.BehaviorEventSpec(layer="spd", canonical_label="减速")])
    with patch.object(r, "compute_segment_kinematics", wraps=r.compute_segment_kinematics) as compute:
        item = r._evaluate_track_against_query(corpus, 0, query, {}, 1.)
        compute.assert_not_called()
        messages = r._rerank_messages(corpus, [item]*32, "减速", query, 10)
        assert compute.called
    assert sum(len(m["content"].encode()) for m in messages) <= 14848
    header, *lines = messages[1]["content"].splitlines()[1:]
    rows = [json.loads(line) for line in lines]
    assert "减速(delta_spd)" in header and len(rows) == 32
    assert rows[0][7][0][3] == -16.


def test_graded_partial_ranking_and_stage_c_guard():
    import task2_retriever as r
    from unittest.mock import patch
    import task2_parser as parser
    hours = [9.5, 6., 9.5, 21.75, 2., 24+9.]
    tracks = [flight(h*3600+np.arange(50)*5., name=str(i)) for i,h in enumerate(hours)]
    sem = [{"alt_segments": [physics._segment("巡航保持" if i == 2 else "下降", 0., 245., .9)]}
           for i in range(len(tracks))]
    corpus = r.TrackCorpusIndex(tracks, sem, r.TrackSpatialIndex(tracks))
    parsed = parser.ParsedRetrievalQuery(date_iso=corpus.start_date[0], time_of_day="上午",
                                         events=[parser.BehaviorEventSpec(layer="alt", canonical_label="下降")])
    scores = [r._score_time(corpus, i, parsed) for i in range(len(hours))]
    assert scores[0] == 1 and scores[1] == .65 and scores[1] > scores[4] > scores[3]
    q = {"样本编号": "ordering", "文本查询": "上午下降", "top_k": len(tracks)}
    with patch.object(r, "parse_retrieval_query", return_value=parsed), patch.object(
            r, "_ask_ranking", return_value=(["1", "5", "2", "3", "4", "0"], [])):
        order = [x["航迹编号"] for x in r.retrieve_for_question(q, corpus)["结果"]]
    assert order[0] == "0" and order[-1] == "5" and order.index("1") < order.index("2")


def test_explicit_time_negative_region_and_speed():
    import task2_retriever as r
    import task2_parser as parser
    tracks = [flight(18*3600 + 60*i + np.arange(20)*2., spd=v, name=str(i))
              for i,v in enumerate((2.8, 30, 200))]
    c = r.TrackCorpusIndex(tracks, [{}]*3, r.TrackSpatialIndex(tracks))
    p = parser.ParsedRetrievalQuery(start_time_hms="10:00:00", end_time_hms="18:00:00")
    assert r._time_hard_ok(p, r._score_time(c, 0, p))
    assert not r._time_hard_ok(p, r._score_time(c, 1, p))
    p = parser.ParsedRetrievalQuery(speed_modifier="龟速")
    values = [r._evaluate_track_against_query(c, i, p, {}, 1.)["stage_b_score"] for i in range(3)]
    assert values[0] > values[1]+.1 and values[1] > values[2]+.1
    p.region_relations = [parser.RegionRelationSpec(region_id="A", relation="not_pass_through")]
    blocked = r._evaluate_track_against_query(c, 0, p, {"A": [(0., 25., True)]}, 1.)
    late = r._evaluate_track_against_query(c, 1, p, {}, 0.)
    assert r._quality_groups(late) < r._quality_groups(blocked)


def test_parallel_legs_and_opposite_turns():
    t = np.arange(0., 1601., 2.)
    phase = t % 400.
    angle = np.pi*(np.clip((phase-180.)/20., 0, 1) + np.clip((phase-380.)/20., 0, 1))
    for label, bearing in (("跑道巡逻", angle), ("往返巡航", np.minimum(angle, 2*np.pi-angle))):
        tr = flight(t, x=np.cumsum(np.cos(bearing)*120), y=np.cumsum(np.sin(bearing)*120))
        planar = heads(tr)["planar"]
        assert label in planar and "八字绕飞" not in planar


def test_long_wandering_motion_is_not_one_figure_eight():
    t = np.arange(0., 54000., 10.)
    angle = np.random.default_rng(0).normal(0, .6, len(t)).cumsum()
    tr = flight(t, x=np.cumsum(np.cos(angle)*100), y=np.cumsum(np.sin(angle)*100))
    planar = physics.analyze_track_physics(tr)["planar_segments"]
    assert any(s["label"] == "其他复杂机动" and s["duration_s"] > .9*t[-1] for s in planar)
    assert not any(s["label"] == "八字绕飞" and s["duration_s"] > .1*t[-1] for s in planar)


def test_sparse_steps_and_airborne_gap():
    t = np.arange(7.)*10.
    h = heads(flight(t, spd=np.array([50, 50, 56, 56, 56, 64, 64])))
    assert "阶梯型加速" in h["spd"]
    t = np.arange(100.)*5.
    t[20:] += 800.
    tr = flight(t, 1000+t, spd=100., x=100*t)
    assert not tr.pos_outlier.any()
    assert all(s["end_rel_t"] <= t[19] or s["start_rel_t"] >= t[20]
               for pieces in physics.analyze_track_physics(tr).values() for s in pieces)


def test_full_flight_has_bounded_terminal_segments():
    t = np.arange(0., 7201., 5.)
    h = np.minimum(9500., 5+np.minimum(t, 7200-t)*8)
    v = np.minimum(210., 5+np.minimum(t, 7200-t)*.45)
    phases = heads(flight(t, h, v))["phase"]
    assert phases["起飞"]["end_rel_t"] < 600.
    assert phases["进近"]["start_rel_t"] > 6600.


def test_noisy_steps_do_not_become_oscillations():
    t = np.arange(0., 450., 5.)
    steps = sum(np.clip((t-start)/20, 0, 1) for start in (30., 100., 200.))
    spd = 80-steps*8+np.random.default_rng(1).normal(0, 1, len(t))
    assert "阶梯型减速" in heads(flight(t, spd=spd))["spd"]


def test_internal_shift_does_not_cross_polygon_or_poison_neural_features():
    import neural_segmenter as ns
    import geo_engine as geo
    t = np.arange(0., 300., 5.)
    shifted = (t >= 70) & (t < 105)
    tr = flight(t-600*shifted, alt=np.where(shifted, 3000., 500.), x=60*t, y=500.*shifted)
    assert tr.pos_outlier.sum() == shifted.sum()
    grid, features = ns.extract_track_grid_features(tr)
    assert grid[0] == 0 and grid[-1] == t[-1]
    np.testing.assert_allclose(features[:, 0], .05)
    region = [[.03, .003], [.06, .003], [.06, .006], [.03, .006]]
    assert not geo.compute_polygon_intervals(tr.rel_t, tr.lon, tr.lat, region, tr.pos_outlier)


def test_p0_forbidden_region_polarity_and_parser_conservatism():
    import task2_parser as parser
    from unittest.mock import patch
    regs = [{"区域编号": "区域A"}, {"区域编号": "区域B"}]
    for text, exp_neg in (
        ("经过区域A，但不得经过区域B", {"区域B"}),
        ("禁止经过区域A", {"区域A"}),
        ("不允许进入区域A", {"区域A"}),
    ):
        with patch.object(parser, "call_llm_json") as hub:
            q = parser.parse_retrieval_query({"样本编号": "neg", "文本查询": text, "区域": regs})
        rels = {r.region_id: r.relation for r in q.region_relations}
        for rid in exp_neg:
            assert rels.get(rid) == "not_pass_through"
        if "经过区域A" in text and "区域A" not in exp_neg:
            assert rels.get("区域A") == "pass_through"
    # P1 #1: behavior negation, relative offsets, referential modifiers, cross-layer chains must NOT bypass Hub
    for tricky in (
        "直线飞行且未出现盘旋绕飞",
        "起飞后5分钟内爬升",
        "先爬升，随后下降，前者持续3分钟以上",
        "先盘旋绕飞，随后爬升",
    ):
        lex = parser._lexical_query(tricky, [])
        assert not parser._unambiguous_query(tricky, lex)
    lex_neg = parser._lexical_query("直线飞行且未出现盘旋绕飞", [])
    assert [e.canonical_label for e in lex_neg.events] == ["直线飞行"]


def test_p0_missing_measurements_never_beat_verified_exact():
    import task2_retriever as r
    import task2_parser as parser
    from unittest.mock import patch
    t = np.arange(0., 301., 5.)
    tr_ok = flight(t, alt=1500., spd=90., name="verified")
    tr_nan = flight(t, alt=1500., spd=np.full_like(t, np.nan), name="missing")
    sem = [{"alt_segments": [physics._segment("巡航保持", 0., 300., .95)]} for _ in range(2)]
    corpus = r.TrackCorpusIndex([tr_ok, tr_nan], sem, r.TrackSpatialIndex([tr_ok, tr_nan]))
    parsed = parser.ParsedRetrievalQuery(
        global_spd_max=120.0,
        events=[parser.BehaviorEventSpec(layer="alt", canonical_label="巡航保持")],
    )
    it_ok = r._evaluate_track_against_query(corpus, 0, parsed, {}, 1.0)
    it_nan = r._evaluate_track_against_query(corpus, 1, parsed, {}, 1.0)
    assert r._quality_groups(it_ok) < r._quality_groups(it_nan)
    q = {"样本编号": "nan_guard", "文本查询": "速度不超过120米每秒，巡航保持", "top_k": 2}
    with patch.object(r, "parse_retrieval_query", return_value=parsed), patch.object(
            r, "_ask_ranking", return_value=(["missing", "verified"], [])):
        order = [x["航迹编号"] for x in r.retrieve_for_question(q, corpus)["结果"]]
    assert order[0] == "verified"


def test_p1_duration_aware_nms_preserves_compliant_segment():
    import task2_retriever as r
    ev = r.BehaviorEventSpec(layer="alt", canonical_label="爬升", min_duration_s=300.0)
    sem = {
        "alt_segments": [physics._segment("爬升", 0., 220., .96)],
        "physics_segments": {"alt_segments": [physics._segment("爬升", 0., 310., .90)]},
    }
    matches = r._merged_matching_segments(sem, ev)
    assert matches and matches[0]["duration_s"] >= 300.0


def test_p1_monotonic_ascent_with_small_dip_is_not_periodic():
    t = np.arange(0., 301., 5.)
    alt = np.interp(t, [0., 100., 130., 300.], [500., 1400., 1290., 2200.])
    h = heads(flight(t, alt=alt, spd=80.))
    assert "高度周期波动" not in h["alt"]


def test_p1_valid_uturn_across_gap_and_invalid_first_fix_reanchor():
    # Constant-speed wide U-turn across a 300s radar gap must not be rejected
    t1 = np.arange(0., 400., 5.)
    x1, y1 = 100. * t1, np.zeros_like(t1)
    # 300s gap turning north 15km then flying west at 100 m/s
    t2 = np.arange(700., 760., 5.)
    x2 = x1[-1] - 100. * (t2 - 700.)
    y2 = np.full_like(t2, 15000.)
    tr = flight(np.r_[t1, t2], alt=3000., spd=100., x=np.r_[x1, x2], y=np.r_[y1, y2])
    assert not tr.pos_outlier.any()
    # Invalid finite coordinate before midnight must re-anchor start_epoch to next valid day
    ts = np.r_[86390., 86405. + np.arange(20.) * 5.]
    lon = np.r_[999.0, 120.0 + np.arange(20.) * 0.001]
    lat = np.r_[999.0, 30.0 + np.zeros(20)]
    tr2 = clean_track_from_arrays("midnight", ts, lon, lat, np.full_like(ts, 1000.), np.full_like(ts, 80.))
    assert tr2.pos_outlier[0] and not tr2.pos_outlier[1:].any()
    assert tr2.start_epoch == 86405.0 and tr2.rel_t[1] == 0.0


def test_p1_four_event_pruning_finds_exact_feasible_combo():
    import task2_retriever as r
    import task2_parser as parser
    t = np.arange(0., 1201., 5.)
    tr = flight(t, alt=1500., spd=80., name="quad")
    # 5 chronologically separated segments per event (5^4 = 625 combos), only one chain matches!
    sem = {
        "alt_segments": [
            physics._segment("爬升", 10., 80., .80),
            *[physics._segment("爬升", 900. + 100*i, 920. + 100*i, .95) for i in range(4)],
            *[physics._segment("下降", 10. + 100*i, 30. + 100*i, .95) for i in range(4)],
            physics._segment("下降", 600., 680., .80),
        ],
        "spd_segments": [
            physics._segment("加速", 200., 280., .80),
            *[physics._segment("加速", 950. + 100*i, 970. + 100*i, .95) for i in range(4)],
            *[physics._segment("减速", 20. + 100*i, 40. + 100*i, .95) for i in range(4)],
            physics._segment("减速", 800., 880., .80),
        ],
    }
    corpus = r.TrackCorpusIndex([tr], [sem], r.TrackSpatialIndex([tr]))
    parsed = parser.ParsedRetrievalQuery(
        events=[
            parser.BehaviorEventSpec(event_id="e1", layer="alt", canonical_label="爬升"),
            parser.BehaviorEventSpec(event_id="e2", layer="spd", canonical_label="加速"),
            parser.BehaviorEventSpec(event_id="e3", layer="alt", canonical_label="下降"),
            parser.BehaviorEventSpec(event_id="e4", layer="spd", canonical_label="减速"),
        ],
        transitions=[
            parser.TransitionSpec(from_event="e1", to_event="e2", direct=False),
            parser.TransitionSpec(from_event="e2", to_event="e3", direct=False),
            parser.TransitionSpec(from_event="e3", to_event="e4", direct=False),
        ],
    )
    res = r._evaluate_track_against_query(corpus, 0, parsed, {}, 1.0)
    assert res["relation_ok"] and res["complete"]
    assert res["assigned"]["e1"]["start_rel_t"] == 10.
    assert res["assigned"]["e4"]["start_rel_t"] == 800.


def test_v8_ground_taxi_turns_before_dense_takeoff_not_airborne_figure8():
    # Sparse ground-taxi S-turns (0..320s) followed by dense straight takeoff climb (320..520s)
    t_taxi = np.arange(0., 320., 8.)
    theta = np.concatenate([
        np.linspace(0., np.pi, len(t_taxi)//2),
        np.linspace(np.pi, 0., len(t_taxi) - len(t_taxi)//2),
    ])
    x_taxi = np.cumsum(np.cos(theta) * 50.)
    y_taxi = np.cumsum(np.sin(theta) * 50.)
    t_air = np.arange(321., 520., 1.)  # dense airborne fixes (>75% of fix count!)
    x_air = x_taxi[-1] + (t_air - 320.) * 90.
    y_air = np.full_like(t_air, y_taxi[-1])
    t = np.r_[t_taxi, t_air]
    alt = np.r_[np.full_like(t_taxi, 10.), 20. + (t_air - 320.) * 12.]
    spd = np.r_[np.full_like(t_taxi, 10.), np.full_like(t_air, 90.)]
    tr = flight(t, alt=alt, spd=spd, x=np.r_[x_taxi, x_air], y=np.r_[y_taxi, y_air])
    labels = {s["label"] for s in physics.analyze_track_physics(tr)["planar_segments"]}
    assert not (labels & {"八字绕飞", "盘旋绕飞", "跑道巡逻", "往返巡航"})


def test_v8_audit_p1_uniform_ramp_across_gap_not_staircase():
    t = np.r_[np.arange(0., 61., 5.), np.arange(182., 243., 5.)]  # 121s gap on uniform 2 m/s climb
    tr = flight(t, alt=1000. + 2. * t, spd=120.)
    labels = {s["label"] for s in physics.analyze_track_physics(tr)["alt_segments"]}
    assert "阶梯型上升" not in labels


def test_v8_audit_p1_window_filter_before_truncation_and_default_stage_c_budget(monkeypatch):
    import task2_retriever as r
    ev = r.BehaviorEventSpec(layer="spd", canonical_label="减速", min_duration_s=100.)
    bad_wins = [physics._segment("减速", i * 500., i * 500. + 400., .44) for i in range(8)]
    good_win = physics._segment("减速", 5000., 5120., .55)
    for w in (*bad_wins, good_win):
        w["source"] = "window"
    matches = r._merged_matching_segments({"window_segments": {"spd": [*bad_wins, good_win]}}, ev)
    assert len(matches) == 1 and matches[0]["start_rel_t"] == 5000.
    monkeypatch.delenv("B01_CONTEXT_TOKENS", raising=False)
    t = np.arange(0., 401., 5.)
    tr = flight(t, alt=2000. + 2. * t, spd=120. - 0.1 * t)
    sem = {
        "alt_segments": [physics._segment("爬升", 0., 400., .95)],
        "spd_segments": [physics._segment("减速", 0., 400., .95)],
        "planar_segments": [physics._segment("直线飞行", 0., 400., .95)],
    }
    corpus = r.TrackCorpusIndex([tr], [sem], r.TrackSpatialIndex([tr]))
    q = r.ParsedRetrievalQuery(events=[
        r.BehaviorEventSpec(event_id="e1", layer="alt", canonical_label="爬升"),
        r.BehaviorEventSpec(event_id="e2", layer="spd", canonical_label="减速"),
        r.BehaviorEventSpec(event_id="e3", layer="planar", canonical_label="直线飞行"),
        r.BehaviorEventSpec(event_id="e4", layer="alt", canonical_label="爬升"),
    ])
    item = r._evaluate_track_against_query(corpus, 0, q, {}, 1.0)
    msgs = r._rerank_messages(corpus, [item] * 32, "四事件测试查询", q, 10)
    assert msgs and sum(len(m["content"].encode()) for m in msgs) <= 14848
