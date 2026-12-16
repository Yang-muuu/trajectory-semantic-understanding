"""Offline regressions for Task 2 scoring, query anchors and bounded verification."""
import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import llm_client as client
import task2_parser as parser
import task2_retriever as rank
from track_cleaner import clean_track_from_arrays


def flight(name="flight", alt=900., speed=80.):
    t = np.arange(0., 1201., 10.)
    return clean_track_from_arrays(name, t, t / 1500., np.zeros_like(t),
                                   np.broadcast_to(alt, t.shape), np.broadcast_to(speed, t.shape))


def segment(label, a=0., b=600., conf=.9, **extra):
    return dict(label=label, start_rel_t=a, end_rel_t=b, duration_s=b-a, confidence=conf, **extra)


def event(label, layer="planar", eid="e1", **extra):
    return parser.BehaviorEventSpec(canonical_label=label, layer=layer, event_id=eid, **extra)


def evaluate(query, sem, track=None, time_score=1., dwells=None):
    tracks = [track or flight()]
    corpus = rank.TrackCorpusIndex(tracks, [sem], rank.TrackSpatialIndex(tracks))
    return rank._evaluate_track_against_query(corpus, 0, query, dwells or {}, time_score)


@pytest.mark.parametrize("tod", ["黄昏", "深夜"])
def test_partial_time_guard_preserves_adjacent_windows(tod):
    query = parser.ParsedRetrievalQuery(time_of_day=tod, events=[event("跑道巡逻")])
    core, adjacent, miss = [evaluate(query, {}, time_score=s) for s in (1., .50, .4999)]
    assert not core["complete"]
    assert rank._quality_groups(core) == rank._quality_groups(adjacent) < rank._quality_groups(miss)
    assert miss["severe_tod_miss"] == 1
    query.start_time_hms, query.end_time_hms = "10:00:00", "11:00:00"
    explicit = evaluate(query, {}, time_score=.1)
    assert explicit["severe_tod_miss"] == 0 and rank._quality_groups(explicit)[5] == 1


@pytest.mark.parametrize("layer,label", [("spd", "阶梯型减速"), ("alt", "阶梯型下降")])
def test_isolated_cliff_cannot_saturate_modifier(layer, label):
    def score(steps, purity, jump):
        k = {"delta_"+layer: -steps*jump, "step_count_"+layer: steps,
             "max_step_jump_"+layer: jump, "staircase_purity_"+layer: purity,
             "plateau_frac_"+layer: .6, "longest_plateau_s_"+layer: 25.}
        return rank._score_modifier_kinematics(["顿挫"], k, layer, label)
    assert score(1, 0., 1e7) < .07 < score(3, .95, 8.)
    assert score(3, 0., 8.) == pytest.approx(.2 * score(3, 1., 8.))
    assert score(1, 1., 1e7) < .35


@pytest.mark.parametrize("layer,label,ramp", [("spd", "阶梯型加速", "加速"), ("alt", "阶梯型下降", "下降")])
@pytest.mark.parametrize("conf", [.6, .99])
def test_staircase_needs_primary_neural_coverage(layer, label, ramp, conf):
    key, ev = layer+"_segments", event(label, layer)
    sem = {"physics_segments": {key: [segment(label, conf=conf)]}}
    def physics():
        return next(s for s in rank._merged_matching_segments(sem, ev) if s["source"] == "physics")
    assert not physics()["primary_match"]
    assert physics()["match_weight"] <= min(.62, .72*conf)
    sem[key] = [segment(ramp, conf=.86)]
    assert physics()["contradicted_ramp"] and physics()["match_weight"] <= .45*conf
    # Non-maximum suppression may retain the stronger secondary neural label.
    sem[key][0].update(second_label=label, second_prob=.13)
    assert not any(m["primary_match"] for m in rank._merged_matching_segments(sem, ev))
    sem[key] = [segment(label, b=100.)]
    assert not physics()["primary_match"]
    sem[key] = [segment(label, b=350.)]
    assert physics()["primary_match"]


@pytest.mark.parametrize("change,ratio", [(1500., 1.), (1800., .6), (-1800., .6)])
def test_speed_discount_uses_absolute_concurrent_altitude_change(change, ratio):
    ev = event("阶梯型加速", "spd")
    query = parser.ParsedRetrievalQuery(events=[ev])
    sem = {"physics_segments": {"spd_segments": [segment(ev.canonical_label)]}}
    tr = flight(alt=3000. + change * np.minimum(np.arange(121) / 60., 1.))
    row = evaluate(query, sem, tr)
    assert row["assigned"]["e1"]["match_weight"] == pytest.approx(.62 * ratio)
    assert not row["complete"]
    primary = evaluate(query, sem["physics_segments"], tr)
    assert primary["complete"] and primary["assigned"]["e1"]["match_weight"] == .9


@pytest.mark.parametrize("ground", sorted(rank._GROUND_ONLY))
@pytest.mark.parametrize("maneuver", sorted(rank._AIRBORNE_MANEUVERS))
def test_ground_and_airborne_do_not_exchange_alternatives(ground, maneuver):
    for actual, requested in [(ground, maneuver), (maneuver, ground)]:
        s = segment(actual, second_label=requested, second_prob=.4, alternatives={requested: .45})
        assert not rank._neural_matches([s], event(requested))
        assert not rank._merged_matching_segments({"planar_segments": [s]}, event(requested))


def test_taxi_cannot_supply_overlap_or_dwell():
    query = parser.ParsedRetrievalQuery(
        events=[event("八字绕飞"), event("下降", "alt", "e2")],
        overlaps=[parser.EventOverlapSpec(event_a="e1", event_b="e2")],
        region_relations=[parser.RegionRelationSpec(region_id="A", relation="dwell_contains_event",
                                                    target_event_ids=["e1"])])
    sem = {"planar_segments": [segment("滑行", second_label="八字绕飞", second_prob=.32)],
           "alt_segments": [segment("下降")]}
    row = evaluate(query, sem, dwells={"A": [(0., 600., True)]})
    assert row["assigned"]["e1"] is None and not row["relation_ok"]


def test_short_taxi_gap_never_bridges_two_airborne_windows():
    timeline = [segment("八字绕飞", 0., 200.), segment("滑行", 200., 220., .6),
                segment("八字绕飞", 220., 500.)]
    assert len(rank._neural_matches(timeline, event("八字绕飞"))) == 2


@pytest.mark.parametrize("label,stairs,sign", [("爬升", "阶梯型上升", 1), ("下降", "阶梯型下降", -1)])
def test_coarse_altitude_handoff_requires_observed_direction(label, stairs, sign):
    ramp = event(label, "alt")
    sem = {"alt_segments": [segment(stairs, conf=.62), segment("巡航保持", 600., 1200.)]}
    q = parser.ParsedRetrievalQuery(events=[ramp, event("巡航保持", "alt", "e2")],
        transitions=[parser.TransitionSpec(from_event="e1", to_event="e2", direct=True)])
    for direction in (0, sign, -sign):
        tr = flight(alt=2000. + direction * np.minimum(np.arange(121), 60)*5.)
        row = evaluate(q, sem, tr)
        assert bool(row["relation_ok"]) == (direction == sign)
        match = row["assigned"]["e1"]
        assert not match["primary_match"] and match["match_weight"] == pytest.approx(.78*.62)
    ramp.modifiers = ["平缓"]
    assert not rank._merged_matching_segments(sem, ramp)
    ramp.modifiers = []
    sem["alt_segments"][0]["confidence"] = .619
    assert not rank._merged_matching_segments(sem, ramp)


def test_final_shelf_can_mark_direct_handoff_within_stepped_descent():
    q = parser.ParsedRetrievalQuery(
        events=[event("八字绕飞", min_duration_s=600.), event("下降", "alt", "e2"),
                event("巡航保持", "alt", "e3")],
        transitions=[parser.TransitionSpec(from_event="e2", to_event="e3", direct=True)],
        overlaps=[parser.EventOverlapSpec(event_a="e1", event_b="e3", min_overlap_s=180.)])
    sem = {"planar_segments": [segment("跑道巡逻", b=800., second_label="八字绕飞")],
           "alt_segments": [segment("阶梯型下降", b=800.), segment("巡航保持", 800., 1200.)],
           "physics_segments": {"alt_segments": [segment("巡航保持", 500., 1200.)]}}
    tr = flight(alt=2000. - np.minimum(np.arange(121), 50)*5.)
    row = evaluate(q, sem, tr)
    assert row["relation_ok"] and row["assigned"]["e2"]["end_rel_t"] == 500.
    assert not row["complete"]


@pytest.mark.parametrize("target,sibling", list(rank._LOOP_SIBLING.items()))
@pytest.mark.parametrize("support", ["second_label", "alternatives", "physics", "weak"])
def test_long_loop_secondary_evidence(target, sibling, support):
    ev = event(target, min_duration_s=800.)
    s = segment(sibling, b=680. if support == "weak" else 600., conf=.75)
    sem = {"planar_segments": [s]}
    if support == "physics":
        sem["physics_segments"] = {"planar_segments": [segment(target)]}
    if support == "alternatives":
        s["alternatives"] = {target: .18}
    if support == "second_label":
        s.update(second_label=target, second_prob=.10)
    match = next(x for x in rank._merged_matching_segments(sem, ev) if x["label"] == sibling)
    assert not match["primary_match"]
    assert match["match_weight"] == pytest.approx(.75 * (.58 if support == "weak" else .72))


@pytest.mark.parametrize("duration,conf,minimum,mods", [
    (679., .9, 800., []), (800., .749, 800., []), (800., .9, 599., []), (800., .9, 800., ["精准"])])
def test_weak_loop_thresholds_and_scope(duration, conf, minimum, mods):
    ev = event("跑道巡逻", min_duration_s=minimum, modifiers=mods)
    assert not rank._merged_matching_segments({"planar_segments": [segment("八字绕飞", b=duration, conf=conf)]}, ev)


def test_primary_loop_excludes_weak_fallback():
    sem = {"planar_segments": [segment("跑道巡逻", conf=.64), segment("八字绕飞", 600., 1200.)]}
    ev = event("跑道巡逻", min_duration_s=600.)
    primary, = rank._merged_matching_segments(sem, ev)
    assert primary["primary_match"] and primary["label"] == ev.canonical_label


def test_recovering_a_loop_does_not_override_disjoint_region_visits():
    q = parser.ParsedRetrievalQuery(
        events=[event("跑道巡逻", min_duration_s=600.), event("加速", "spd", "e2")],
        overlaps=[parser.EventOverlapSpec(event_a="e1", event_b="e2", min_overlap_s=120.)],
        region_relations=[parser.RegionRelationSpec(region_id="A", relation="dwell_overlap",
                                                    min_overlap_s=120., target_event_ids=["e1", "e2"])])
    sem = {"planar_segments": [segment("八字绕飞", 300., 900.)],
           "spd_segments": [segment("加速", 350., 800.)]}
    row = evaluate(q, sem, dwells={"A": [(0., 250., False), (950., 1200., True)]})
    assert row["assigned"]["e1"] and not row["relation_ok"]
    assert evaluate(q, sem, dwells={"A": [(300., 800., True)]})["relation_ok"]


def test_complex_query_cross_check_restores_anchors_by_event_not_model_order():
    today = date.today().isoformat()
    question = {"样本编号": "anchors", "区域": [{"区域编号": "区域 A"}],
                "文本查询": f"{today}深夜23:00至23:55，不经过区域 A，急促顿挫阶梯型加速至少90秒与盘旋绕飞至少3分钟重叠不少于40秒。"}
    raw = {"events": [{"event_id": "turn", "canonical_label": "盘旋绕飞", "modifiers": ["顿挫"]},
                      {"event_id": "rise", "canonical_label": "阶梯型加速", "min_duration_s": 4}],
           "region_relations": [{"region_id": "A", "relation": "pass_through"}],
           "overlaps": [{"event_a": "turn", "event_b": "rise", "min_overlap_s": 2}]}
    with patch.object(parser, "call_llm_json", return_value=raw) as gateway:
        parsed = parser.parse_retrieval_query(question, simulate=False)
    gateway.assert_called_once()
    assert (parsed.date_iso, parsed.time_of_day, parsed.start_time_hms, parsed.end_time_hms) == (
        today, "深夜", "23:00:00", "23:55:00")
    assert [(x.event_id, x.min_duration_s, x.modifiers) for x in parsed.events] == [
        ("turn", 180., []), ("rise", 90., ["急促", "顿挫"])]
    assert parsed.overlaps[0].min_overlap_s == 40.
    assert [(r.region_id, r.relation) for r in parsed.region_relations] == [("区域 A", "not_pass_through")]


def test_cross_check_material_divergence_one_fast_retry_then_local_fallback():
    question = {"样本编号": "parse", "文本查询": "持续3分钟的爬升直接转为持续2分钟的盘旋绕飞。"}
    with patch.object(parser, "call_llm_json", return_value={"events": []}) as gateway:
        query = parser.parse_retrieval_query(question, simulate=False)
    assert [c.kwargs["enable_thinking"] for c in gateway.call_args_list] == [True, False]
    assert gateway.call_args.kwargs["timeout"] <= 90
    assert query.transitions[0].direct and [e.min_duration_s for e in query.events] == [180., 120.]
    with patch.object(parser, "call_llm_json") as gateway:
        assert parser.parse_retrieval_query(question, simulate=True) == query
        gateway.assert_not_called()


def test_offset_cross_check_preserves_observation_window():
    question = {"样本编号": "offset", "区域": [{"区域编号": "区域 A"}],
                "文本查询": "盘旋绕飞，离开区域 A的观测时间范围在盘旋绕飞开始后第2分钟至第4分钟。"}
    with patch.object(parser, "call_llm_json", return_value={"events": [
            {"event_id": "loop", "canonical_label": "盘旋绕飞"}]}):
        rel, = parser.parse_retrieval_query(question, simulate=False).region_relations
    assert rel.observed_window and rel.target_event_ids == ["loop"]
    assert (rel.offset_min_s, rel.offset_max_s) == (120., 240.)


def test_vote_scale_independent_of_tiny_stage_b_values():
    assert rank._fusion_bonus(.01, 0, 3, 0., think=True, spread=.06) == pytest.approx(.04)
    assert rank._fusion_bonus(.01, 0, 3, 0., think=True, spread=.20) == pytest.approx(.07)
    assert rank._fusion_bonus(.01, 0, 3, 0.) == pytest.approx(.0015)
    assert rank._fusion_bonus(.01, 2, 3, 0., think=True) == 0.


def test_pass_one_thinking_and_fast_repair_budgets():
    with patch.object(rank, "call_llm_json", side_effect=[{}, {"ranked_indices": [1]}]) as gateway:
        result = rank._ask_ranking([{"content": "rank"}], "rank", [{"track_id": "x"}], 1, 1, False, think=True)
    assert result == (["x"], ["missing_key"])
    assert [(c.kwargs["enable_thinking"], c.kwargs["max_tokens"], c.kwargs["timeout"])
            for c in gateway.call_args_list] == [(True, 2560, 240), (False, 192, 145)]


def rerank(monkeypatch, scores, *, unlocked, think=True, simulate=False, remaining=60., modifier=False,
           invalid=False, cutoff=None):
    monkeypatch.delenv("B01_TASK2_PASS2_DEADLINE", raising=False)
    if cutoff is not None:
        monkeypatch.setenv("B01_TASK2_PASS2_DEADLINE", str(cutoff))
    monkeypatch.setenv("B01_CONTEXT_TOKENS", "24576")
    q = parser.ParsedRetrievalQuery(events=[event("爬升", "alt", modifiers=["平缓"] if modifier else [])])
    tracks = [flight(f"track-{i}") for i in range(len(scores))]
    sems = [{"alt_segments": [segment("爬升")]} if i < unlocked else {} for i in range(len(scores))]
    corpus = rank.TrackCorpusIndex(tracks, sems, rank.TrackSpatialIndex(tracks))
    question = {"样本编号": "rank", "文本查询": "爬升", "top_k": len(scores)}
    calls = []

    def ask(messages, sid, items, offered, k, simulate, **kwargs):
        names = [x["track_id"] for x in items]
        calls.append((names, messages, offered, k, kwargs))
        if len(calls) == 1:
            # Try to jump a hard guard in the first pass.
            return names[unlocked:] + names[:unlocked], []
        return ([], ["length"]) if invalid else (names[::-1], [])

    with patch.object(rank, "parse_retrieval_query", return_value=q), \
         patch.object(rank, "_should_think_rerank", return_value=think), \
         patch.object(rank, "_refine_score", side_effect=lambda row, _: scores[row["track_idx"]]), \
         patch.object(rank.time, "monotonic", return_value=100.), patch.object(rank, "_ask_ranking", side_effect=ask):
        result = rank.retrieve_for_question(question, corpus, simulate=simulate, think_deadline=100.+remaining)
    return [x["航迹编号"] for x in result["结果"]], calls


def test_verification_is_local_and_can_change_first_place(monkeypatch, capsys):
    with patch.object(rank, "_fusion_bonus", wraps=rank._fusion_bonus) as bonus:
        order, calls = rerank(monkeypatch, [.01]*7 + [.95, .1], unlocked=7, remaining=45.)
    assert len(calls) == 2
    names, messages, offered, k, kw = calls[1]
    assert names == [f"track-{i}" for i in range(6)] and offered == k == 6
    assert (kw["max_tokens"], kw["timeout"], kw["think"], kw["deadline"]) == (1536, 180, True, 145.)
    assert {c.kwargs["spread"] for c in bonus.call_args_list} == {.06, .25}
    table = messages[-1]["content"]
    assert all(key in table for key in ("delta_alt", "delta_spd", "step_count", "purity", "max_jump",
                                         "straightness", "net_turn", "abs_turn", "planar_support", "time_score"))
    row = json.loads(table.splitlines()[-1])
    assert row[-1][0][:6] == [0., 600., .9, 1, 0., 0.]
    assert order[0] == names[-1] and set(order[-2:]) == {"track-7", "track-8"}
    metric = json.loads(capsys.readouterr().out.removeprefix("[METRIC] "))
    assert metric["pass2_used"] and metric["pass2_top1_changed"]


@pytest.mark.parametrize("options,count", [
    ({"simulate": True}, 0), ({"think": False}, 1), ({"remaining": 44.99}, 1),
    ({"cutoff": 144.}, 1), ({"remaining": -1.}, 1), ({"unlocked": 1}, 1),
    ({"unlocked": 2}, 2), ({"modifier": True}, 2), ({}, 1)])
def test_pass_two_trigger_matrix(monkeypatch, options, count):
    _, calls = rerank(monkeypatch, [.9, .7, .6], **{"unlocked": 3, **options})
    assert len(calls) == count


def test_failed_verifier_preserves_first_pass(monkeypatch, capsys):
    order, calls = rerank(monkeypatch, [.01, .01, .99], unlocked=2, invalid=True)
    assert order == ["track-0", "track-1", "track-2"] and len(calls) == 2
    metric = json.loads(capsys.readouterr().out.removeprefix("[METRIC] "))
    assert not metric["pass2_used"] and not metric["pass2_top1_changed"] and metric["pass2_errors"] == ["length"]


@pytest.mark.parametrize("mode,answer,kind", [
    ({"ranking": (2, 1)}, {"ranked_indices": [2]}, "ranking"),
    ({"choice_mode": "primary"}, {"answer": "A"}, "choice"),
    ({}, {"events": []}, "json")])
def test_salvage_logs_only_metadata(mode, answer, kind, capsys):
    with patch.object(client, "_read_config", return_value=("endpoint", "key", "model")), \
         patch.object(client, "_endpoint_url", return_value="endpoint"), \
         patch.object(client, "_request_content", side_effect=["<think>private", json.dumps(answer)]) as post:
        assert client.call_llm_json([], sample_id="check", simulate=False, enable_thinking=True, **mode) == answer
    assert post.call_count == 2 and not post.call_args.kwargs["enable_thinking"]
    line = capsys.readouterr().out
    assert line.startswith("[METRIC] ") and "private" not in line
    assert json.loads(line.removeprefix("[METRIC] ")) == {"stage": "salvage", "sample": "check", "kind": kind}


def test_normal_answer_never_logs_salvage(capsys):
    with patch.object(client, "_read_config", return_value=("endpoint", "key", "model")), \
         patch.object(client, "_endpoint_url", return_value="endpoint"), \
         patch.object(client, "_request_content", return_value='<think>private</think>{"ranked_indices":[1]}'):
        client.call_llm_json([], sample_id="check", simulate=False, enable_thinking=True, ranking=(1, 1))
    assert not capsys.readouterr().out
