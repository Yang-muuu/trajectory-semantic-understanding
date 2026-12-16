"""Synthetic, clock-relative regressions for the v9 breakthrough batches."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import neural_segmenter as neural
import physics_segmenter as physics
import task1_solver as solver
import task2_parser as parser
import task2_retriever as retrieval
import llm_client as llm
from scripts import consistency_audit as audit
from track_cleaner import clean_track_from_arrays, _clean_observations
from training import synth_generator as synth


def flight(t, alt=1500., spd=54., x=None, y=0., name="synthetic"):
    t = np.asarray(t, float)
    x = 54.*(t-t[0]) if x is None else x
    lon, lat = np.degrees(np.broadcast_arrays(x, y) / np.float64(6371008.8))
    return clean_track_from_arrays(name, t, lon, lat, np.broadcast_to(alt, t.shape), np.broadcast_to(spd, t.shape))


def corpus_for(tracks, semantics):
    return retrieval.TrackCorpusIndex(tracks, semantics, retrieval.TrackSpatialIndex(tracks))


def evaluate(corpus, parsed):
    return [retrieval._evaluate_track_against_query(corpus, i, parsed, {}, 1.)
            for i in range(len(corpus.tracks))]


@pytest.mark.parametrize("width", range(1, 6))
@pytest.mark.parametrize("speed", [54., np.nan])
def test_adaptive_burst_with_and_without_measured_speed(width, speed):
    t = np.arange(25.)*150.
    jump = (np.arange(len(t)) >= 8) & (np.arange(len(t)) < 8+width)
    tr = flight(t, spd=speed, y=66000.*jump)
    np.testing.assert_array_equal(tr.pos_outlier, jump)
    assert np.isnan(tr.y_m[jump]).all()
    raw = np.column_stack((t, tr.lon, tr.lat, tr.alt, tr.spd, tr.hdg))
    declared = _clean_observations("declared", raw, 0.)
    np.testing.assert_array_equal(declared.pos_outlier, jump)


def test_asymmetric_return_and_sustained_fast_motion():
    t = np.arange(30.)*150.
    offset = 60000.*((t >= 1200.) & (t < 1500.))
    tr = flight(t, x=54.*t+offset)
    np.testing.assert_array_equal(tr.pos_outlier, offset != 0.)
    for v in (450., 850., 1199.):
        assert not flight(t, x=t*v, spd=v).pos_outlier.any()
    assert not flight(t, x=t*54.+60000.*(t >= 1200.)).pos_outlier.any()


@pytest.mark.parametrize("same_turn,turn_time,expected", [
    (True, 60., "跑道巡逻"), (False, 60., "跑道巡逻"), (False, 20., "往返巡航"),
])
def test_jittered_macro_legs(same_turn, turn_time, expected):
    leg = 180.
    cycle = 2*(leg+turn_time)
    t = np.arange(0., 3*cycle, 2.)
    phase = t % cycle
    angle = np.pi*(np.clip((phase-leg)/turn_time, 0, 1)+np.clip((phase-cycle+turn_time)/turn_time, 0, 1))
    if not same_turn:
        angle = np.minimum(angle, 2*np.pi-angle)
    x, y = np.cumsum(120.*np.cos(angle)), np.cumsum(120.*np.sin(angle))
    y += np.random.default_rng(0).uniform(-260., 260., len(t))
    tr = flight(t, x=x, y=y, spd=60.)
    pieces = physics.analyze_track_physics(tr)["planar_segments"]
    assert any(s["label"] == expected and s["duration_s"] >= .7*t[-1] for s in pieces)
    assert not ({s["label"] for s in pieces} & ({"八字绕飞", "往返巡航", "跑道巡逻"} - {expected}))
    tr.alt[:] = 10.
    tr.spd[:] = 12.
    assert not any(s["label"] == expected for s in physics.analyze_track_physics(tr)["planar_segments"])


@pytest.mark.parametrize("speed", [54., 180., 220.])
@pytest.mark.parametrize("length", [8000., 15000., 30000.])
def test_speed_scaled_reversal_windows(speed, length):
    leg, turn = length/speed, np.pi*1400./speed
    t = np.arange(0., 6*(leg+turn))
    phase = t % (2*(leg+turn))
    angle = np.pi*(np.clip((phase-leg)/turn, 0., 1.) + np.clip((phase-2*leg-turn)/turn, 0., 1.))
    angle = np.minimum(angle, 2*np.pi-angle)
    x, y = np.cumsum(speed*np.cos(angle)), np.cumsum(speed*np.sin(angle))
    tr = flight(t, x=x, y=y+np.random.default_rng(2).normal(0., 180., len(t)), spd=speed)
    assert any(s["label"] == "跑道巡逻" for s in physics.analyze_track_physics(tr)["planar_segments"])


def test_scalar_cadence_regime_and_outages():
    t = np.cumsum(np.r_[0., np.full(80, 3.), 60., 90., 110., 180., 200., 368., 155., 60.])
    assert list(physics._blocks(t, 3., scalar=True)) == [slice(0, len(t))]
    for step, hole in ((3., 121.), (3., 245.), (160., 450.), (160., 800.)):
        t = np.arange(20.)*step
        t[10:] += hole-step
        assert list(physics._blocks(t, step, scalar=True)) == [slice(0, 10), slice(10, 20)]


@pytest.mark.parametrize("direction", [1., -1.])
def test_both_outer_ramps_and_interior_jumps(direction):
    for count in (2, 3):
        t = np.arange(0., 100.*(count-1)+42., 2.)
        steps = sum(np.clip((t-100.*i)/40., 0., 1.) for i in range(count))
        kin = neural.compute_segment_kinematics(flight(t, 5000.+direction*750.*steps,
                                                       100.+direction*16.*steps), 0., t[-1])
        for axis, jump in (("alt", 750.), ("spd", 16.)):
            assert kin["step_count_"+axis] == count
            assert kin["max_step_jump_"+axis] == kin["mean_step_jump_"+axis] == jump
            assert kin["longest_plateau_s_"+axis] == 60.
            assert kin["plateau_frac_"+axis] == pytest.approx(60.*(count-1)/t[-1])
            assert kin["staircase_purity_"+axis] == pytest.approx(1.)


def test_residual_spike_rate_angle_and_reversal_purity():
    t = np.arange(16.)*2.
    tr = flight(t, 1500.+2.*t, 60.+.08*t)
    tr.alt[7] += 180.
    tr.spd[7] += 12.
    kin = neural.compute_segment_kinematics(tr, 0., t[-1])
    assert kin["climb_rate_active_p85"] == pytest.approx(2.)
    assert kin["accel_active_p85"] == pytest.approx(.08)
    assert kin["climb_angle_p85_deg"] == pytest.approx(np.degrees(np.arctan2(2., 54.)))
    assert kin["staircase_purity_alt"] == kin["staircase_purity_spd"] == 0.
    t = np.arange(0., 302., 2.)
    altitude = 1800.+200.*(t > 60.)-190.*(t > 150.)+100.*(t > 220.)
    kin = neural.compute_segment_kinematics(flight(t, altitude), 0., t[-1])
    assert kin["step_count_alt"] == 2 and kin["staircase_purity_alt"] < .2


def test_scalar_profile_reuse_preserves_mutable_input_semantics():
    tr = flight(np.arange(61.)*5.)
    _, a = neural.extract_track_grid_features(tr)
    original = a.copy()
    a.fill(0.)
    _, b = neural.extract_track_grid_features(tr)
    np.testing.assert_array_equal(b, original)
    tr.spd[20:] += 15.
    _, c = neural.extract_track_grid_features(tr)
    assert c.shape[1] == neural.FEATURE_DIM == 86
    assert not np.array_equal(c[:, -30:], b[:, -30:])


@pytest.mark.parametrize("layer,rate,big,small,fast,slow", [
    ("spd", "accel", 16., 5.5, .8, .09), ("alt", "climb_rate", 750., 130., 22., 3.),
])
def test_crisp_and_gentle_modifiers(layer, rate, big, small, fast, slow):
    def evidence(jump, active, plateau, length, purity):
        return {"delta_"+layer: -2*jump, "max_step_jump_"+layer: jump, "step_count_"+layer: 2,
                rate+"_active_p85": active, "plateau_frac_"+layer: plateau,
                "longest_plateau_s_"+layer: length, "staircase_purity_"+layer: purity}
    def score(word, kin):
        return retrieval._score_modifier_kinematics([word], kin, layer, staircase=True)
    crisp = evidence(big, fast, .35, 45., 1.)
    gentle = evidence(small, slow, .78, 350., 1.)
    noisy = evidence(big, fast*8., .15, 15., 0.)
    assert score("顿挫", crisp) > score("顿挫", gentle) + .20
    for mod in ("陡峭", "断崖式", "断崖", "急促", "急速", "骤降"):
        assert score(mod, crisp) > max(score(mod, gentle), score(mod, noisy))
    for mod in ("缓阶", "微小落差", "平缓", "柔和", "缓慢", "长平台"):
        assert score(mod, crisp) < score(mod, gentle)


def test_climb_angle_uses_both_components():
    def score(rate, angle):
        return retrieval._score_modifier_kinematics(["大仰角"], {
            "climb_rate_active_p85": rate, "climb_angle_p85_deg": angle}, "alt")
    assert score(25., 6.) > score(10., 8.) + .08
    assert score(8., None) == .5


@pytest.mark.parametrize("word", ["夜间", "晚上", "深夜"])
def test_evening_vs_after_midnight(word):
    tracks = [flight(i*3600.+np.arange(5.), name=str(i)) for i in (21.75, 2.)]
    corpus = corpus_for(tracks, [{}, {}])
    parsed = parser.ParsedRetrievalQuery(time_of_day=word)
    scores = [retrieval._score_time(corpus, i, parsed, graded=True) for i in range(2)]
    assert scores == ([.8, 1.] if word == "深夜" else [1., .8])
    assert all(retrieval._time_hard_ok(parsed, s) for s in scores)

def test_purity_dominates_drift_and_unbounded_length_bias_is_removed():
    t = np.arange(0., 902., 2.)
    steps = np.clip(t/80., 0., 1.) + np.clip((t-160.)/80., 0., 1.)
    tracks = [flight(t, alt=1500.+300.*steps, name="clean"), flight(t, alt=1500.+.7*t, name="drift")]
    def query(label):
        parsed = parser.ParsedRetrievalQuery(events=[parser.BehaviorEventSpec(layer="alt", canonical_label=label)])
        corpus = corpus_for(tracks, [{"alt_segments": [physics._segment(label, 0., end, .9)]}
                                     for end in (240., 900.)])
        return evaluate(corpus, parsed), corpus, parsed
    rows, _, _ = query("爬升")
    assert rows[0]["stage_b_score"] == rows[1]["stage_b_score"]
    assert not any(r["kinematics"] for r in rows)
    rows, corpus, parsed = query("阶梯型上升")
    assert rows[0]["subscores"]["behavior"] > rows[1]["subscores"]["behavior"] + .3
    messages = retrieval._rerank_messages(corpus, rows*16, "阶梯型上升", parsed, 10)
    assert "staircase_purity_alt" in messages[-1]["content"].splitlines()[1]
    assert sum(len(m["content"].encode()) for m in messages) <= 14848
    assert json.loads(messages[-1]["content"].splitlines()[2])[7][0][-1] == 1.


def test_observed_event_range_guard_and_contiguous_bleed():
    t = np.arange(0., 402., 2.)
    heights = [18000., np.where((t >= 80.) & (t <= 320.), 18000., 15000.),
               np.where((t < 120.) | (t > 280.), 18000., 15000.), 15000., np.nan]
    tracks = [flight(t, alt=h, name=str(i)) for i, h in enumerate(heights)]
    sem = {"planar_segments": [physics._segment("跑道巡逻", 0., 400., .92)]}
    parsed = parser.ParsedRetrievalQuery(events=[parser.BehaviorEventSpec(
        canonical_label="跑道巡逻", min_duration_s=200., during_alt_min=17000., during_alt_max=21000.)])
    full, partial, broken, miss, absent = evaluate(corpus_for(tracks, [sem]*5), parsed)
    assert full["complete"] and partial["complete"] and not broken["complete"]
    assert full["stage_b_score"] > partial["stage_b_score"] > broken["stage_b_score"]
    assert .90 <= partial["event_ranges"]["e1"] < 1.
    assert miss["event_range_miss"] == miss["violations"][-1] == 1
    assert absent["event_range_miss"] == 0 and absent["unknown_ranges"] == 1
    assert retrieval._quality_groups(partial) < retrieval._quality_groups(absent) < retrieval._quality_groups(miss)
    # No simultaneous compliance if different axes qualify in disjoint halves.
    tracks[0].alt[t < 200.] = 15000.
    tracks[0].spd[t >= 200.] = 130.
    parsed.events[0].during_spd_max = 80.
    assert not evaluate(corpus_for(tracks[:1], [sem]), parsed)[0]["complete"]


@pytest.mark.parametrize("layer,label,stair", [
    ("alt", "爬升", "阶梯型上升"), ("alt", "下降", "阶梯型下降"),
    ("spd", "加速", "阶梯型加速"), ("spd", "减速", "阶梯型减速"),
])
def test_coarse_ramp_fallback_only_for_unmodified_uncovered_intervals(layer, label, stair):
    key = layer+"_segments"
    event = parser.BehaviorEventSpec(layer=layer, canonical_label=label)
    seg = physics._segment(stair, 0., 200., .9)
    sem = {key: [seg]}
    fallback, = retrieval._merged_matching_segments(sem, event)
    expected_w = (.78 if layer == "alt" else .72) * .9
    assert not fallback["primary_match"] and fallback["match_weight"] == pytest.approx(expected_w)
    event.modifiers = ["急促"]
    assert not retrieval._merged_matching_segments(sem, event)
    event.modifiers = []
    sem["physics_segments"] = {key: [physics._segment(label, 0., 200., .9)]}
    sem[key].append(physics._segment(label, 0., 200., .85))
    assert all(s["primary_match"] for s in retrieval._merged_matching_segments(sem, event))


def test_race_physics_fallback_and_corroboration():
    ev = parser.BehaviorEventSpec(canonical_label="跑道巡逻")
    seg = physics._segment("跑道巡逻", 0., 400., .82)
    sem = {"physics_segments": {"planar_segments": [seg]}}
    fallback, = retrieval._merged_matching_segments(sem, ev)
    assert fallback["match_weight"] == pytest.approx(.8*.82) and not fallback["primary_match"]
    sem["planar_segments"] = [{**seg, "source": "neural"}]
    both, = retrieval._merged_matching_segments(sem, ev)
    assert both["match_weight"] >= .92 and both["primary_match"]


def test_partial_hard_guards_precede_even_maximum_thinking_bonus():
    parsed = parser.ParsedRetrievalQuery(start_time_hms="00:00:00", end_time_hms="01:00:00",
        global_alt_max=2000., global_spd_max=70., events=[parser.BehaviorEventSpec(canonical_label="下降", layer="alt")])
    tracks = [flight(np.arange(60.), name=str(i), alt=h, spd=v)
              for i, (h, v) in enumerate([(1500., 54.), (2500., 54.), (1500., 90.)])]
    corpus = corpus_for(tracks, [{}]*3)
    good, high, fast = evaluate(corpus, parsed)
    late = retrieval._evaluate_track_against_query(corpus, 0, parsed, {}, .3)
    assert late["explicit_hms"] and not good["complete"]
    for bad in (late, high, fast):
        assert (*retrieval._quality_groups(good), -.8) < (*retrieval._quality_groups(bad), -.98)
    assert retrieval._quality_groups(dict(late, explicit_hms=False)) == retrieval._quality_groups(good)


def test_empty_track_has_no_midnight_or_tod():
    empty = clean_track_from_arrays("empty", *[np.array([])]*5)
    corpus = corpus_for([empty], [{}])
    assert np.isnan(corpus.start_hour[0])
    for fields in (dict(time_of_day="凌晨"), dict(start_time_hms="23:00:00", end_time_hms="01:00:00")):
        assert retrieval._score_time(corpus, 0, parser.ParsedRetrievalQuery(**fields), graded=True) == 0.
    assert retrieval._score_time(corpus, 0, parser.ParsedRetrievalQuery()) == 1.


def test_local_range_requires_continuous_simultaneous_observations():
    t = np.arange(0., 405., 5.)
    tracks = [flight(t, name=str(i)) for i in range(3)]
    tracks[0].alt_valid[:] = t == 100.
    tracks[1].spd_valid[:] = (t <= 40.) | (t >= 360.)
    tracks[2].alt_valid[:] = t <= 200.
    tracks[2].spd_valid[:] = t >= 200.
    sem = {"planar_segments": [physics._segment("直线飞行", 0., 400., .9)]}
    parsed = parser.ParsedRetrievalQuery(events=[parser.BehaviorEventSpec(
        canonical_label="直线飞行", during_alt_min=1000., during_spd_max=65., min_duration_s=140.)])
    for row in evaluate(corpus_for(tracks, [sem]*3), parsed):
        assert not row["complete"] and row["unknown_ranges"] == 1 and not row["event_range_miss"]


@pytest.mark.parametrize("relation", ["overlap", "transition", "dwell"])
def test_range_rescue_and_relations_share_boundaries(relation):
    t = np.arange(0., 505., 5.)
    track = flight(t)
    track.alt[t > 160.] = 500.
    a = parser.BehaviorEventSpec(canonical_label="直线飞行", min_duration_s=140., during_alt_min=1000.)
    b = parser.BehaviorEventSpec(event_id="e2", canonical_label="加速", layer="spd")
    query = parser.ParsedRetrievalQuery(events=[a, b])
    if relation == "overlap":
        query.overlaps = [parser.EventOverlapSpec(event_a="e1", event_b="e2")]
    elif relation == "transition":
        query.transitions = [parser.TransitionSpec(from_event="e1", to_event="e2", direct=True)]
    else:
        query.region_relations = [parser.RegionRelationSpec(region_id="R", relation="dwell_overlap",
                                                            target_event_ids=["e1"], min_overlap_s=60.)]
    for valid in (False, True):
        start = (160. if valid else 400.) if relation == "transition" else (40. if valid else 300.)
        sem = {"planar_segments": [physics._segment("直线飞行", 0., 400., .9)],
               "spd_segments": [physics._segment("加速", start, start+100., .9)]}
        row = retrieval._evaluate_track_against_query(corpus_for([track], [sem]), 0, query,
                                                       {"R": [(start, start+100., True)]}, 1.)
        assert row["assigned"]["e1"]["end_rel_t"] == 160.
        assert bool(row["complete"]) == valid


def test_four_event_assignment_beyond_first_256_feasible_tuples():
    events = [parser.BehaviorEventSpec(event_id=str(i), layer=layer, canonical_label=label, min_duration_s=100.)
              for i, (layer, label) in enumerate([("alt", "爬升"), ("spd", "加速"), ("planar", "直线飞行"), ("alt", "下降")])]
    query = parser.ParsedRetrievalQuery(events=events, transitions=[parser.TransitionSpec(from_event="0", to_event="3")])
    def matches(_, event):
        base = 500. * int(event.event_id)
        return [dict(physics._segment(event.canonical_label, base+i*80., base+i*80.+(120. if i==4 else 40.), .9),
                     primary_match=True, match_weight=.9) for i in range(5)]
    corpus = corpus_for([flight(np.arange(0., 2005., 5.))], [{}])
    with patch.object(retrieval, "_merged_matching_segments", side_effect=matches):
        for order in (events, events[::-1]):
            query.events = order
            assert evaluate(corpus, query)[0]["complete"]


def test_neural_ramp_contradiction_requires_weak_physical_stairs():
    t = np.arange(0., 242., 2.)
    steps = np.clip(t/80., 0., 1.) + np.clip((t-160.)/80., 0., 1.)
    tracks = [flight(t, alt=1500.+300.*steps, name="stairs"), flight(t, alt=1500.+2.*t, name="smooth")]
    sem = {"alt_segments": [physics._segment("爬升", 0., 240., .85)],
           "physics_segments": {"alt_segments": [physics._segment("阶梯型上升", 0., 240., .9)]}}
    query = parser.ParsedRetrievalQuery(events=[parser.BehaviorEventSpec(layer="alt", canonical_label="阶梯型上升")])
    pure, weak = evaluate(corpus_for(tracks, [sem]*2), query)
    # v10 BUG T2-3: uncorroborated physics staircases are demoted to secondary (never primary_match=True)
    # even when physical steps exist; smooth ramps with contradicted_ramp are discounted even further.
    assert not pure["complete"] and pure["assigned"]["e1"]["contradicted_ramp"]
    assert not weak["complete"] and weak["assigned"]["e1"]["match_weight"] < pure["assigned"]["e1"]["match_weight"]


def test_single_reversal_and_tiny_neural_fragment_are_secondary():
    t = np.arange(0., 422., 2.)
    angle = np.pi*np.clip((t-180.)/60., 0., 1.)
    track = flight(t, spd=60., x=np.cumsum(120.*np.cos(angle)), y=np.cumsum(120.*np.sin(angle)))
    races = [s for s in physics.analyze_track_physics(track)["planar_segments"] if s["label"] == "跑道巡逻"]
    assert races and max(s["confidence"] for s in races) <= .72
    event = parser.BehaviorEventSpec(canonical_label="跑道巡逻", min_duration_s=400.)
    sem = {"physics_segments": {"planar_segments": [physics._segment("跑道巡逻", 0., 480., .91)]},
           "planar_segments": [dict(physics._segment("跑道巡逻", 30., 60., .98), source="neural")]}
    long, = [s for s in retrieval._merged_matching_segments(sem, event) if s["source"] == "physics"]
    assert not long["primary_match"] and long["match_weight"] < .92


def test_single_macro_reversal_preserves_overlapping_orbit_windows():
    t = np.arange(0., 802., 2.)
    angle = 2.*np.pi*t/300.
    track = flight(t, spd=60., x=2850.*np.cos(angle), y=2850.*np.sin(angle))
    with patch.object(physics, "_macro_reversals", return_value=[(0, len(t)-1, "跑道巡逻")]):
        segments = physics.analyze_track_physics(track)["planar_segments"]
    assert any(s["label"] == "盘旋绕飞" and s["duration_s"] >= 300. for s in segments)


@pytest.mark.parametrize("layer,label,word,wrong", [
    ("alt", "", "大仰角", -90.), ("alt", "", "骤降", 90.), ("alt", "下降", "断崖式", 90.),
    ("alt", "爬升", "陡峭", -90.), ("alt", "阶梯型上升", "大落差", -90.),
    ("spd", "加速", "急速", -20.), ("spd", "阶梯型减速", "顿挫", 20.),
    ("spd", "减速", "急促", 20.), ("alt", "阶梯型下降", "断崖", 90.)])
def test_directional_modifier_rejects_opposite_motion(layer, label, word, wrong):
    kin = {"delta_"+layer: wrong, "climb_rate_mean": 18., "accel_mean": 2., "max_step_jump_"+layer: 90.}
    assert retrieval._score_modifier_kinematics([word], kin, layer, label) == .05
    kin["delta_"+layer] *= -1
    assert retrieval._score_modifier_kinematics([word], kin, layer, label) > .05


def test_returning_orbit_across_long_radar_gap():
    t = np.r_[np.arange(0., 400., 5.), np.arange(1010., 1060., 5.)]
    radius = 600.*60./(2.*np.pi)
    angle = t*60./radius
    track = flight(t, spd=np.where(t < 400., 60., np.nan), x=radius*np.cos(angle), y=radius*np.sin(angle))
    assert not track.pos_outlier.any() and track.dt[-10] == 615.
    # With no observed curvature, corroborate the return from the local speed.
    x = 60.*np.where(t < 400., t, 410. - (t - 1010.))
    assert not flight(t, spd=60., x=x).pos_outlier.any()


def test_thinking_conditions_and_bounded_fusion():
    plain = parser.ParsedRetrievalQuery()
    tr = flight(np.arange(20.))
    item, = evaluate(corpus_for([tr], [{}]), plain)
    clear = [item]*10 + [dict(item, stage_b_score=.70)]
    should = retrieval._should_think_rerank
    assert not should(plain, clear, 10)
    assert should(plain, [item]*11, 10)
    assert should(plain, [dict(item, complete=False)]*10, 10)
    event = parser.BehaviorEventSpec
    pair = parser.ParsedRetrievalQuery(events=[event(canonical_label="起飞"), event(event_id="e2", canonical_label="进近")],
        transitions=[parser.TransitionSpec(from_event="e1", to_event="e2")])
    assert not should(pair, clear, 10)
    assert not should(parser.ParsedRetrievalQuery(events=pair.events), clear, 10)
    assert should(pair, [item]*11, 10)
    for margin in (.05, .07):
        boundary = [item]*10 + [dict(item, stage_b_score=item["stage_b_score"]-margin)]
        assert should(pair, boundary, 10) == (margin < .06)
    for kwargs in (dict(speed_modifier="高速"), dict(events=[event(canonical_label="直线飞行", modifiers=["精准"])]),
                   dict(events=[event(canonical_label="跑道巡逻")]),
                   dict(events=[*pair.events, event(event_id="e3", canonical_label="滑行")]),
                   dict(overlaps=[parser.EventOverlapSpec(event_a="a", event_b="b")]),
                   dict(region_relations=[parser.RegionRelationSpec(region_id="A", relation="pass_after_event")])):
        assert should(parser.ParsedRetrievalQuery(**kwargs), clear, 10)
    for sb in (.01, .1, .98):
        # v10: spread-aware _fusion_bonus prevents collapse at low sb while remaining bounded <= 0.18.
        bonus_think = retrieval._fusion_bonus(sb, 0, 10, 0., think=True)
        assert .04 <= bonus_think <= .18
        assert retrieval._fusion_bonus(sb, 0, 10, 0.) == min(.07, .15*sb)


@pytest.mark.parametrize("think,tokens,timeout", [(True, 2560, 240), (False, 192, 145)])
def test_thinking_gateway(think, tokens, timeout):
    with patch.object(retrieval, "call_llm_json", return_value={"ranked_indices": [1]}) as gateway:
        assert retrieval._ask_ranking([], "rank", [{"track_id": "a"}], 1, 1, False, think=think) == (["a"], [])
    request = gateway.call_args.kwargs
    assert (request["enable_thinking"], request["max_tokens"], request["timeout"]) == (think, tokens, timeout)


OPTIONS = dict(zip("ABCD", "甲乙丙丁"))
QUESTION = {"样本编号": "synthetic", "文本查询": "选择\nA.甲\nB.乙\nC.丙\nD.丁"}


@pytest.mark.parametrize("mode", [{"choice_mode": "primary"}, {"ranking": (2, 1)}, {}])
def test_thinking_salvage_uses_plain_history(mode):
    answer = {"ranked_indices": [2]} if "ranking" in mode else {"answer": "C"}
    with patch.object(llm, "_read_config", return_value=("http://localhost", "test", "model")), \
         patch.object(llm, "_request_content", side_effect=["<THINK>核对选项C完全吻合</think>", json.dumps(answer)]) as post:
        assert llm.call_llm_json([], sample_id="check", enable_thinking=True, simulate=False, **mode) == answer
    closing = post.call_args
    assert closing.kwargs["enable_thinking"] is False
    assert closing.args[2]["messages"][-2] == {"role": "assistant", "content": "前期核验摘录：\n核对选项C完全吻合"}


@pytest.mark.parametrize("choice,rank,expected", [("0", "1", True), ("1", "0", False), ("0", None, False)])
def test_thinking_rank_schema_override(monkeypatch, choice, rank, expected):
    monkeypatch.setenv("B01_RANK_SCHEMA", "1")
    monkeypatch.setenv("B01_CHOICE_SCHEMA_THINKING", choice)
    monkeypatch.delenv("B01_RANK_SCHEMA_THINKING", raising=False)
    if rank is not None:
        monkeypatch.setenv("B01_RANK_SCHEMA_THINKING", rank)
    with patch.object(llm, "_read_config", return_value=("http://localhost", "test", "model")), \
         patch.object(llm, "_request_content", return_value='{"ranked_indices":[1]}') as post:
        llm.call_llm_json([], sample_id="check", enable_thinking=True, simulate=False, ranking=(2, 1))
        assert ("response_format" in post.call_args.args[2]) == expected


def test_ranking_retry_and_shared_budget_are_fast(monkeypatch):
    with patch.object(retrieval, "call_llm_json", side_effect=[{}, {"ranked_indices": [1]}]) as post:
        assert retrieval._ask_ranking([{"content": "rank"}], "check", [{"track_id": "x"}],
                                      1, 1, False, think=True)[0] == ["x"]
    assert [(c.kwargs["enable_thinking"], c.kwargs["max_tokens"], c.kwargs["timeout"])
            for c in post.call_args_list] == [(True, 2560, 240), (False, 192, 145)]
    corpus = corpus_for([flight(np.arange(60.))], [{}])
    monkeypatch.setenv("B01_RANK_THINK_BUDGET_S", "0")
    with patch.object(retrieval, "parse_retrieval_query", return_value=parser.ParsedRetrievalQuery(speed_modifier="高速")), \
         patch.object(retrieval, "_ask_ranking", return_value=([], [])) as ask:
        result = retrieval.solve_task2_dataset([{**QUESTION, "top_k": 1}], "", None, corpus=corpus, simulate=False)
    assert len(result) == 1 and ask.call_args.kwargs["think"] is False


def _probe_reply(answer, reasoning="", finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": json.dumps(answer) if answer else "",
                                                              "reasoning_content": reasoning}}],
            "usage": {"completion_tokens": 100}}








def test_complex_ablation_uses_full_event_scoring_and_rejects_no_drop():
    class EmptyModel:
        def segment_tracks_batch(self, tracks, batch_size):
            return [{} for _ in tracks]
    with patch.object(audit, "_paired_segmenters", return_value=(EmptyModel(), EmptyModel())), \
         patch.object(retrieval, "_merged_matching_segments", wraps=retrieval._merged_matching_segments) as merged, \
         patch.object(retrieval, "_matched_union_seconds", side_effect=AssertionError):
        result = audit.run_complex_retrieval_ablation(None)
    assert merged.called and result["drop_pp"] == 0.
    assert set(result["trained_model"]["per_query"]) == {"race", "orbit", "stairs", "steep", "handoff", "overlap"}
    with patch.object(audit, "run_benchmark", return_value={}), \
         patch.object(audit, "run_complex_retrieval_ablation", return_value=result), \
         patch.object(audit, "run_adsb_phase_ablation", return_value=None), pytest.raises(AssertionError):
        audit.main()


@pytest.mark.parametrize("head,raw", [("planar", [.1, .1]), ("alt", [.23, .5]), ("spd", [.1, .21])])
def test_dp_trigger_and_rotation(head, raw):
    tr = flight(np.arange(61.)*5.)
    costs = dict(zip("ABCD", [*raw, .65, .8]))
    with patch.object(solver, "_detect_subtype", return_value="1B"), \
         patch.object(solver, "_sequence_head", return_value=head), \
         patch.object(solver, "_sequence_option_costs", return_value=costs), \
         patch.object(solver, "_dp_stage_alignment", wraps=solver._dp_stage_alignment) as dp:
        _, ev, _ = solver.build_task1_evidence(QUESTION, tr, {})
    assert dp.call_count == 1 and dp.call_args.args[-1] == head
    ev["dp_alignment_cost"] = costs
    remapped = solver._remap_evidence(ev, dict(zip("ABCD", "BCDA")))
    assert remapped["dp_alignment_cost"]["D"] == costs["A"]
    assert remapped["dp_alignment_cost"]["B"] == costs["C"]


def vote(kind, evidence, answers):
    with patch.object(solver, "call_llm_json", side_effect=[{"answer": v} for v in answers]) as hub, \
         patch.dict(solver._BUILDERS, {"1C": solver.prompts.build_task1_narrative_messages}):
        result = solver._self_consistent_choice(QUESTION, kind, evidence, OPTIONS, "A", float("inf"))
    return result, hub.call_count


@pytest.mark.parametrize("kind,ev", [
    ("1A", {"phase_contrasts": [[1]], "option_claim_checks": {"A": [], "B": ["吻合1", "吻合2"]}}),
    ("1C", {"phase_contrasts": [[1]], "option_claim_checks": {"A": [], "B": ["吻合1", "吻合2"]}}),
    ("1A", {"phase_contrasts": [[1]], "option_claim_checks": {"A": ["矛盾"]}}),
    ("1B", {"option_alignment_cost": {"A": .1, "B": .3}, "min_cost_options": ["A"],
            "dp_alignment_cost": {"A": .14, "B": .1}}),
    ("1B", {"option_alignment_cost": {"A": .2, "B": .1}, "min_cost_options": ["B"]}),
])
def test_disagreement_forces_third_vote_despite_agreement(kind, ev):
    result, calls = vote(kind, ev, "DA")
    assert calls == 2 and result == ("A", 3, "majority")


def test_dp_and_axis_break_three_way_vote_tie():
    ev = {"option_alignment_cost": {"A": .1, "B": .12, "C": .12}, "min_cost_options": ["A"],
          "dp_alignment_cost": {"A": .5, "B": .1, "C": .1},
          "axis_alignment": {"A": [["alt", .3]], "B": [["alt", .3]], "C": [["alt", .05]]}}
    assert vote("1B", ev, "AA")[0] == ("C", 3, "cost_tiebreak")


def test_metrics_print_under_locks_and_thinking_is_wired():
    stages = []
    def log(line, **kwargs):
        if line.startswith("[METRIC] "):
            stage = json.loads(line.split(" ", 1)[1])["stage"]
            module = solver if stage == "choice" else retrieval
            assert module._PRINT_LOCK.locked()
            stages.append(stage)
    with patch("builtins.print", side_effect=log), \
         patch.object(solver, "build_task1_evidence", return_value=("1B", {
             "option_alignment_cost": {"A": .01, "B": .4}, "min_cost_options": ["A"]}, OPTIONS)), \
         patch.object(solver, "call_llm_json", return_value={"answer": "A"}):
        solver.solve_task1_sample(QUESTION, None, precomputed_track=object(), precomputed_sem={}, simulate=False)
        tracks = [flight(np.arange(60.), name=str(i)) for i in range(2)]
        parsed = parser.ParsedRetrievalQuery(speed_modifier="高速")
        with patch.object(retrieval, "parse_retrieval_query", return_value=parsed), \
             patch.object(retrieval, "_ask_ranking", return_value=([], [])) as ask:
            retrieval.retrieve_for_question({**QUESTION, "top_k": 1}, corpus_for(tracks, [{}, {}]))
        assert ask.call_args.kwargs["think"]
    assert stages == ["choice", "rank"]


@pytest.fixture
def model_runtime():
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(threads)


def test_model1_frozen_v8_and_promoted_v9_strict_load(model_runtime):
    default = neural.TrajectorySemanticNet()
    assert default.count_parameters() == 4_663_711
    assert default.arch_config() == dict(channels=256, dilations=[1, 2, 4, 8, 16, 32],
                                         gru_hidden=128, gru_layers=2, dropout=.1)
    v8_path = ROOT / "training/backups/traj_sem_net_v8.pt"
    if v8_path.is_file():
        v8_seg = neural.TrajectorySegmenter(v8_path, device="cpu")
        assert v8_seg.model.arch_config() == default.arch_config()
        default.load_state_dict(v8_seg.model.state_dict(), strict=True)

    v9_seg = neural.TrajectorySegmenter(neural.DEFAULT_WEIGHTS, device="cpu")
    assert v9_seg.model.count_parameters() == 11_912_991
    assert v9_seg.model.arch_config() == dict(channels=384, dilations=[1, 2, 4, 8, 16, 32, 64],
                                              gru_hidden=192, gru_layers=2, dropout=.1)


def test_missing_range_event_cannot_outrank_found_in_range_event_and_brief_nans_bridge():
    t = np.arange(0., 605., 5.)
    alt = np.full_like(t, 5000.)
    alt[::6] = np.nan  # ~17% random single-point dropouts
    tr = flight(t, alt=alt, spd=90., name="noisy_ok")
    ev = parser.BehaviorEventSpec(event_id="e1", layer="planar", canonical_label="跑道巡逻",
                                  min_duration_s=300., during_alt_min=3000., during_alt_max=7000.)
    parsed = parser.ParsedRetrievalQuery(events=[ev])
    sem_found = {"planar_segments": [physics._segment("跑道巡逻", 0., 600., .95)]}
    sem_none = {"planar_segments": [physics._segment("直线飞行", 0., 600., .95)]}
    corp = corpus_for([tr, flight(t, alt=5000., spd=90., name="no_event")], [sem_found, sem_none])
    it_found = retrieval._evaluate_track_against_query(corp, 0, parsed, {}, 1.0)
    it_none = retrieval._evaluate_track_against_query(corp, 1, parsed, {}, 1.0)
    assert it_found["complete"] and it_found["unknown_ranges"] == 0
    assert it_none["unknown_ranges"] >= 1
    assert retrieval._quality_groups(it_found) < retrieval._quality_groups(it_none)


def test_model1_v9_arch_roundtrip(model_runtime, tmp_path):
    torch = model_runtime
    model = neural.TrajectorySemanticNet(channels=384, dilations=(1, 2, 4, 8, 16, 32, 64),
                                         gru_hidden=192).eval()
    # Seven pairs of width-5 convolutions give 11.91M parameters (about 12M).
    assert model.count_parameters() == 11_912_991
    arch = json.loads(json.dumps(model.arch_config()))
    path = tmp_path / "model1.pt"
    torch.save(dict(arch=arch, feature_dim=86, feat_mean=torch.zeros(86), feat_std=torch.ones(86),
                    config={}, model_state_dict=model.state_dict()), path)
    restored = neural.TrajectorySegmenter(path, device="cpu")
    assert restored.arch == restored.model.arch_config() == arch
    x = torch.randn(2, 21, 86)
    with torch.inference_mode():
        expected = model(x, [21, 13])
        actual = restored.model(x, [21, 13])
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value)
        for head, classes in neural.HEADS.items():
            assert actual[head].shape == (2, 21, len(classes))
        # The preset happens to have equal TCN and bidirectional widths.
        narrow = neural.TrajectorySemanticNet(channels=32, dilations=[1, 2], gru_hidden=9,
                                              gru_layers=1, dropout=.2).eval()
        assert narrow.gru.dropout == 0. and narrow.arch_config()["dropout"] == .2
        assert narrow(x)["track_embedding"].shape == (2, 128)


def test_model1_uneven_cadence_and_benchmark_signature():
    rng = np.random.default_rng(209)
    for stress in (False, True):
        t = synth._sample_times(rng, 710., stress)
        assert t[0] == 0. and t[-1] == 710. and np.all(np.diff(t) > 0.)
    eligible = uneven = 0
    for _ in range(200):
        track = synth.generate_track(rng, domain="2025_sim")
        t = np.unique(track.observations[:, 0])
        if len(track.labels) < 2 or t[-1] < 300.:
            continue
        eligible += 1
        dt = np.diff(t)
        if dt.max() < 40.:
            continue
        uneven += 1
        first = np.flatnonzero(dt >= 40.)[0]
        assert .35 <= t[first] / t[-1] <= .65
        assert np.all((dt[:first] >= 2.) & (dt[:first] <= 5.))
        assert np.all((dt[first:] >= 40.) & (dt[first:] <= 350.))
        grid, features = neural.extract_track_grid_features(track.cleaned())
        assert len(grid) and np.isfinite(features).all()
        np.testing.assert_array_equal(track.grid_labels(track.edges[:-1]), track.labels)
    assert .04 < uneven / eligible < .30


def test_model1_parallel_reversals_and_retraced_shuttle():
    rng = np.random.default_rng(123)
    t = np.arange(1801.)
    speed = np.full_like(t, 60.)
    def course(pattern):
        return synth._course(rng, pattern, t/t[-1], speed, t[-1], 0.)
    mixed = long = 0
    for _ in range(100):
        angle = course(synth.RACETRACK)
        turn = np.diff(angle)
        if turn.min() < -.001 and turn.max() > .001:
            mixed += 1
            assert np.abs(turn).sum() >= 3.99 * np.pi
            assert np.ptp(np.cumsum(speed * np.sin(angle))) > 1000.
            long += int((turn == 0.).mean() > .75)
    assert 20 <= mixed <= 55 and long > 0
    shuttle = course(synth.SHUTTLE)
    assert np.cos(shuttle).min() < -.99
    np.testing.assert_allclose(np.cumsum(speed * np.sin(shuttle)), 0., atol=1e-6)


def test_model1_position_bursts_return_to_corridor():
    rng = np.random.default_rng(901)
    t = np.arange(50.) * 5.
    widths = set()
    for _ in range(160):
        fixes = synth._observe(rng, t, np.full_like(t, 1500.), np.full_like(t, 60.),
                               np.zeros_like(t), False)
        # Ordinary spikes affect at most two fixes on this short flight.
        dx = np.radians(np.diff(fixes[:, 1])) * np.cos(np.radians(fixes[0, 2]))
        dy = np.radians(np.diff(fixes[:, 2]))
        distance = np.hypot(dx, dy) * 6371008.8
        jumps = np.flatnonzero(distance > 12000.)
        if len(jumps) == 2 and jumps[1] - jumps[0] in (3, 4):
            widths.add(jumps[1] - jumps[0])
            assert np.all(distance[jumps] < 72000.)
            assert np.hypot(dx[jumps].sum(), dy[jumps].sum()) * 6371008.8 < 3000.
    assert widths == {3, 4}


@pytest.mark.parametrize("is_speed,label", [(True, 3), (False, 4)])
def test_model1_boundary_stairs(is_speed, label):
    rng = np.random.default_rng(914)
    counts = set()
    for duration in (210., 360., 600.):
        t = np.linspace(0., duration, int(duration*4) + 1)
        magnitude = (36. if is_speed else 1400.) if duration == 210. else (12. if is_speed else 360.)
        for _ in range(45):
            shape = synth._shape(rng, t/duration, label, duration, magnitude, is_speed)
            active = np.flatnonzero(np.diff(shape) > 1e-9)
            if t[active[0]] > 12. or duration - t[active[-1]+1] > 12.:
                continue
            runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
            assert len(runs) in (2, 3)
            assert np.all(np.diff(shape) >= 0.) and shape[-1] == pytest.approx(1.)
            for left, right in zip(runs, runs[1:]):
                assert 44.5 <= t[right[0]] - t[left[-1]+1] <= 300.
            counts.add(len(runs))
    assert counts == {2, 3}


@pytest.mark.parametrize("is_speed,start,ceiling,small,large", [
    (True, 120., 270., (4., 8.), (14., 22.)),
    (False, 5000., 11500., (120., 250.), (500., 900.)),
])
def test_model1_boundary_jump_magnitudes(is_speed, start, ceiling, small, large):
    rng = np.random.default_rng(306)
    u = np.linspace(0., 1., 801)
    for duration, bounds in ((210., large), (380., small)):
        for _ in range(600):
            values, label = synth._air_profile(rng, u, start, 0., ceiling, duration, is_speed, False)
            if label not in (3, 4):
                continue
            active = np.flatnonzero(np.abs(np.diff(values)) > 1e-8)
            if u[active[0]] * duration > 12. or (1. - u[active[-1]+1]) * duration > 12.:
                continue
            if np.count_nonzero(np.diff(active) > 1) == 1:
                jump = abs(values[-1] - start) / 2.
                assert small[0] <= jump <= small[1] or large[0] <= jump <= large[1]
                if bounds[0] <= jump <= bounds[1]:
                    break
        else:
            pytest.fail(f"No two-step profile with per-step magnitude in {bounds}")


def test_model1_multiple_cruise_maneuvers_and_scalar_overlap():
    rng = np.random.default_rng(431)
    multi = overlap = 0
    for _ in range(80):
        legs, _, _ = synth._schedule(rng, True)
        maneuvers = [leg for leg in legs if leg.phase == synth.CRUISE and leg.planar != synth.LINE]
        assert len(maneuvers) <= 2 and all(600. <= leg.seconds <= 2400. for leg in maneuvers)
        track = synth.generate_track(rng, domain="2026_adsb")
        assert np.all(np.diff(track.edges) > 0.)
        assert np.isfinite(track.labels).all()
        assert np.all(track.labels < [len(names) for names in neural.HEADS.values()])
        cruise = track.labels[track.labels[:, 3] == synth.CRUISE]
        patterns = cruise[cruise[:, 2] != synth.LINE]
        if len(patterns) == 2:
            assert patterns[0, 2] != patterns[1, 2]
            multi += 1
            overlap += int(np.any(patterns[:, :2] != 0))
    assert multi > 0 and overlap > 0
