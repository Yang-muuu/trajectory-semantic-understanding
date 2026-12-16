"""Synthetic physical and logical regression cases for Task 1."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import task1_solver as solver
from track_cleaner import clean_track_from_arrays


def track(t, h=2000., v=100.):
    t = np.asarray(t, float)
    return clean_track_from_arrays("synthetic", t, t/20000, np.zeros_like(t),
                                   np.broadcast_to(h, t.shape), np.broadcast_to(v, t.shape))


def seg(label, a, b):
    return dict(label=label, start_rel_t=a, end_rel_t=b, duration_s=b-a, confidence=.9)


def labels(rows):
    return [r["label"] for r in rows]


@pytest.mark.parametrize("head,up,hold,down", [("alt", "爬升", "巡航保持", "下降"),
                                               ("spd", "加速", "速度保持", "减速")])
def test_boundary_ramps_and_fused_distance(head, up, hold, down):
    t = np.arange(0., 12001., 5.)
    change = np.minimum(np.minimum(t, t[-1]-t), 60.)
    tr = track(t, 2000+4*change, 100+.2*change)
    key = head+"_segments"
    sem = {key: [seg(hold, 0, t[-1])], "physics_segments": {key: [seg(hold, 0, t[-1])]}}
    evidence = solver._sequence(tr, sem, head)
    measured = evidence["physics_sequence"]
    assert labels(measured) == [up, hold, down]
    assert measured[0]["end_rel_t"] == 60 and measured[-1]["start_rel_t"] == t[-1]-60
    opts = {"A": "→".join([up, hold, down]), "B": hold}
    scores = solver._sequence_option_costs(opts, evidence, head=head)
    assert evidence["physics_alignment_cost"]["A"] == 0
    assert scores["A"] == pytest.approx(.28*2/3)
    assert scores["A"] < scores["B"]


def test_lazy_single_ramp_and_speed_reversal():
    t = np.arange(0., 4001., 5.)
    tr = track(t, 1000+np.minimum(t, 150)*3, 80+.02*abs(t-2000))
    assert labels(solver._physics_chronological_sequence(tr, {}, "alt")) == ["爬升", "巡航保持"]
    assert labels(solver._physics_chronological_sequence(tr, {}, "spd")) == ["减速", "加速"]


@pytest.mark.parametrize("label", ["阶梯型上升", "高度周期波动"])
def test_subsume_shelves_and_respect_gaps(label):
    t = np.arange(401.)
    tr = track(t)
    rows = [seg("巡航保持", 50, 110), seg(label, 0, 200), seg("巡航保持", 100, 220),
            seg("巡航保持", 300, 350), seg("巡航保持", 350, 400)]
    result = solver._physics_chronological_sequence(tr, {"physics_segments": {"alt_segments": rows}}, "alt")
    assert labels(result) == [label, "巡航保持"]
    assert result[1]["start_rel_t"] == 300 and result[1]["duration_s"] == 100
    assert rows[-2]["end_rel_t"] == 350


@pytest.mark.parametrize("reverse,speed", [(True, True), (False, True), (True, False), (False, False)])
def test_straight_split_both_axes_and_orders(reverse, speed):
    t = np.arange(201.)
    x = np.minimum(t[::-1] if reverse else t, 40)
    tr = track(t, 2000 if speed else 2000+3*x, 100+.2*x if speed else 100)
    sem = {"planar_segments": [seg("直线飞行", 0, 200)]}
    ev = solver._sequence(tr, sem, "planar", distinguish_cruise=True)
    expected = ["直线飞行", "巡航"][::-1 if reverse else 1]
    assert labels(ev["physics_sequence"]) == ev["predicted_sequence"] == expected
    scores = solver._sequence_option_costs({"A": "→".join(expected), "B": "→".join(expected[::-1])},
                                           ev, head="planar", distinguish_cruise=True)
    assert scores["A"] == 0 < scores["B"]


def test_window_geometry_and_bracketed_straight():
    t = np.arange(301.)
    tr = track(t, 2000+2*np.clip(t-100, 0, 100))
    sem = {"window_segments": {"planar": [seg("巡航", 0, 300)]},
           "physics_segments": {"planar_segments": [seg("往返巡航", 0, 300)]}}
    result = solver._physics_chronological_sequence(tr, sem, "planar", distinguish_cruise=True)
    assert labels(result) == ["巡航", "直线飞行", "巡航"]
    assert sum(row["duration_s"] for row in result) == 300


def test_joint_alignment_corrects_inverted_heads_and_blends_both_grids():
    t = np.unique(np.r_[np.arange(0., 301., 3.), np.arange(300., 901., 30.)])
    tr = track(t, 3500-2*t, 100+.1*t)
    sem = {h+"_segments": [seg(label, 0, 900)] for h, label in
           zip(solver._HEADS, ("往返巡航", "爬升", "减速"))}
    ev = solver._sequence(tr, sem, None)
    assert all(tuple(row[h] for h in solver._HEADS) == ("直线飞行", "下降", "加速")
               for row in ev["joint_timeline"])
    opts = {"A": "加速直线下降", "B": "减速直线爬升"}
    with patch.object(solver, "_observed_joint_cost", wraps=solver._observed_joint_cost) as observe:
        scores = solver._sequence_option_costs(opts, ev)
    assert [len(c.args[1]) for c in observe.call_args_list] == [12, 8, 12, 8]
    assert scores["A"] < .05 < scores["B"]


@pytest.mark.parametrize("text,conflict", [
    ("区域a未出现滑行阶段；区域a高度违规起始于滑行阶段", True),
    ("区域b仅包含航路爬升阶段；速度极值出现在区域b的航路下降阶段", True),
    ("区域a第1次访问没有着陆阶段；区域a第2次访问速度最高时处于着陆阶段", False),
    ("区域a不含进近阶段；区域b速度极值处于进近阶段", False),
    ("区域a先起飞后航路爬升；区域a的高度违规仅包含起飞阶段后半段", False),
    ("区域a仅包含起飞和航路爬升阶段；最高速度出现在航路爬升阶段", False),
])
def test_internal_exclusions(text, conflict):
    assert bool(solver._internal_region_contradictions(text)) is conflict


def region(h, speed=None):
    if speed is None:
        speed = [100]*len(h)
    profile = [[i*30, altitude, v, None] for i, (altitude, v) in enumerate(zip(h, speed))]
    visit = dict(visit_profile=profile, visit_index=0, start_rel_t=0, end_rel_t=profile[-1][0], phases=[])
    return dict(visits=[visit], speed_violation_intervals_rel=[(0, 40)],
                altitude_violation_intervals_rel=[(0, profile[-1][0])],
                rules={"altitude_range": (4000, 5000)}, speed_max={"value": max(speed), "time_rel": 7})


@pytest.mark.parametrize("heights,claim,ok", [
    ([2500, 2200, 1800], "仅包含航路巡航阶段", False),
    ([2500, 2000, 2500], "未经历航路下降阶段", False),
    ([1200, 1500, 1700], "未经历航路爬升阶段", False),
    ([2000, 2005, 2000], "存在航路下降阶段", False),
    ([0, 300, 700], "先航路爬升后起飞", False),
    ([500, 800, 900, 900, 900], "从航路巡航进入、以航路爬升离开", False),
    ([500, 800, 900, 900, 900], "从航路爬升进入、以航路巡航离开", True),
    ([900, 900, 900, 700, 400], "先航路巡航后航路下降", True),
    ([900, 900, 900, 700, 400], "不存在阶段转换", False),
])
def test_visit_trend(heights, claim, ok):
    checks = list(solver._region_clause_checks("区域a"+claim, {"a": region(heights)}))
    assert any(bool(status) == ok for status, _ in checks if status is not None)


@pytest.mark.parametrize("claim,ok", [
    ("先滑行后着陆", False), ("先着陆后滑行", True),
    ("速度最大值出现在滑行阶段", False), ("速度最大值出现在着陆阶段", True),
    ("高度违规的起始时刻与滑行阶段起始时刻重合", False),
    ("高度违规覆盖了着陆阶段全部时间", True),
    ("高度违规仅包含滑行阶段的后半段", False),
    ("速度最大值出现时刻处于速度超限时间窗之内", True),
    ("速度最大值出现时刻早于首次高度违规的结束时刻", True),
    ("观测到的最高速度出现在后期", False),
])
def test_landing_and_windows(claim, ok):
    data = region([30, 10, 0, 0], [68, 42, 12, .5])
    result = list(solver._region_clause_checks("区域a"+claim, {"a": data}))
    assert any(status == ok for status, _ in result)


def test_cross_region_and_multiple_visits():
    a, b = region([200, 300]), region([800, 900])
    a["visits"].append(dict(a["visits"][0], visit_index=1, start_rel_t=60, end_rel_t=90))
    b["speed_max"]["value"] = 140
    b["speed_violation_intervals_rel"] = [(150, 180)]
    b["altitude_violation_intervals_rel"] = [(160, 190)]
    ev = {"regions": {"a": a, "b": b}, "track_speed_max": {"regions": ["b"]}}
    results = solver._region_checks({"A": "区域a第1/2次访问均记录到速度超限",
                                     "B": "区域a仅第1次访问记录到速度超限",
                                     "C": "区域a速度最大值高于区域b；全轨迹速度最大值出现在区域a",
                                     "D": "区域a超速和高度违规时间均早于区域b"}, ev)
    assert "矛盾" in results["A"][0] and all("吻合" in line for line in results["B"])
    assert sum("矛盾" in line for line in results["C"]) == 2
    assert sum("吻合" in line for line in results["D"]) == 2


def solve_votes(subtype, evidence, answers):
    options = dict(zip("ABCD", "甲乙丙丁"))
    sample = {"样本编号": "synthetic", "文本查询": "选择\nA.甲\nB.乙\nC.丙\nD.丁"}
    replies = [{"answer": x} if isinstance(x, str) else x for x in answers]
    with patch.object(solver, "build_task1_evidence", return_value=(subtype, evidence, options)), \
         patch.dict(solver._BUILDERS, {"1C": solver.prompts.build_task1_narrative_messages}), \
         patch.object(solver, "call_llm_json", side_effect=replies) as hub, patch("builtins.print") as log:
        result = solver.solve_task1_sample(sample, None, precomputed_track=object(), precomputed_sem={}, simulate=False)
    metric = json.loads(log.call_args.args[0].removeprefix("[METRIC] "))
    assert hub.call_args_list[0].kwargs["choice_mode"] == "primary" and not result["_meta"]["used_fallback"]
    return result, hub.call_args_list, metric


@pytest.mark.parametrize("subtype,bad,line,expected,calls", [
    ("1C", "ABC", "分句1矛盾", "D", 1), ("1C", "AB", "矛盾", "D", 3),
    ("1C", "ABCD", "矛盾", "A", 3), ("1A", "ABC", "矛盾 左转净转+145°", "D", 1),
    ("1A", "ABC", "矛盾", "A", 2), ("1A", "AB", "矛盾 右转净转-120°", "D", 3),
])
def test_guard_only_when_three_conflicts(subtype, bad, line, expected, calls):
    evidence = {"option_claim_checks": {k: [line] if k in bad else [] for k in "ABCD"}}
    assert solver._review_trigger(subtype, evidence, "A")
    result, requests, metric = solve_votes(subtype, evidence, "ADB")
    assert len(requests) == calls and result["结果"] == expected
    if calls == 1:
        assert result["_meta"]["reason"] == f"unique conflict-free {subtype} guard"
        assert (metric["votes"], metric["tiebreak"]) == (1, "unique_guard")


@pytest.mark.parametrize("subtype", ["1A", "1C"])
def test_retry_skips_voting_and_still_guards(subtype):
    checks = {k: ["矛盾 净转-160°"] if k != "D" else [] for k in "ABCD"}
    result, calls, metric = solve_votes(subtype, {"option_claim_checks": checks}, [ValueError(), "B"])
    assert [c.kwargs["choice_mode"] for c in calls] == ["primary", "json"]
    assert result["结果"] == "D" and metric["tiebreak"] == "unique_guard"


@pytest.mark.parametrize("answers,winner,mode", [
    ("AD", "A", "agree2"), ("AAD", "B", "majority"), ("AAAA", "A", "focused_tiebreak"),
    (["A", "A", "A", TimeoutError()], "B", "clean_tiebreak"),
    (["A", TimeoutError(), ValueError()], "A", "clean_tiebreak"),
])
def test_permuted_votes(answers, winner, mode):
    result, calls, metric = solve_votes("1A", {"option_claim_checks": {"B": ["吻合"]}}, answers)
    assert len(calls) == len(answers) and result["结果"] == winner and metric["tiebreak"] == mode
    assert metric["votes"] == sum(isinstance(a, str) for a in answers)
    second = calls[1].args[0][-1]["content"]
    assert "A. 乙\nB. 丙\nC. 丁\nD. 甲" in second and '"A":["吻合"]' in second
    if len(calls) >= 3:
        assert "A. 丙\nB. 丁\nC. 甲\nD. 乙" in calls[2].args[0][-1]["content"]
        # v10: vote instructions are appended to user message so system prompt stays byte-identical for prefix caching.
        assert calls[2].args[0][0]["content"] == calls[0].args[0][0]["content"]
        assert "独立逐项" in calls[2].args[0][-1]["content"]
    for i, call in enumerate(calls[1:], 2):
        assert call.kwargs["sample_id"].endswith(f":vote{i}")
        assert call.kwargs["deadline"] == calls[0].kwargs["deadline"]
        assert call.kwargs["enable_thinking"] and call.kwargs["choice_mode"] == "primary"


@pytest.mark.parametrize("bad,reply,winner", [("A", "B", "B"), ("AB", "C", "C"), ("AB", "B", "A"),
                                             ("AB", TimeoutError(), "A")])
def test_strict_subset_only_after_all_votes_conflict(bad, reply, winner):
    checks = {k: ["矛盾 高度端点"] if k in bad else [] for k in "ABCD"}
    result, calls, metric = solve_votes("1A", {"option_claim_checks": checks}, ["A", "D", "C", reply])
    assert result["结果"] == winner and len(calls) == 4
    assert calls[-1].kwargs["sample_id"].endswith(":subset")
    system, user = calls[-1].args[0]
    assert system["content"] == calls[0].args[0][0]["content"]
    assert str(sorted(set("ABCD") - set(bad))) in user["content"]
    assert "A. 甲" not in user["content"] and "C. 丙" in user["content"]
    assert (metric["tiebreak"] == "subset_guard") == (winner != "A")


def test_sequence_vote_cost_tie_and_clear_winner():
    ev = {"option_alignment_cost": {"A": .12, "B": .10, "C": .16}, "min_cost_options": ["B"]}
    result, calls, metric = solve_votes("1B", ev, "AAA")
    assert result["结果"] == "B" and len(calls) == 3 and metric["tiebreak"] == "cost_tiebreak"
    ev["option_alignment_cost"]["A"] = .01
    ev["min_cost_options"] = ["A"]
    assert len(solve_votes("1B", ev, "A")[1]) == 1


def test_incomplete_guard_and_expired_deadline():
    sample = {"样本编号": "synthetic", "文本查询": "选择\nA.甲\nB.乙\nC.丙\nD.丁"}
    options = dict(zip("ABCD", "甲乙丙丁"))
    ev = {"option_claim_checks": {k: ["矛盾 净转+160°"] for k in "ABC"}}
    with patch.object(solver, "call_llm_json") as hub:
        assert solver._self_consistent_choice(sample, "1A", ev, options, "A", 0) == ("A", 1, "primary")
        assert solver._self_consistent_choice(sample, "1D", ev, options, "A", float("inf")) == ("A", 1, "primary")
        hub.assert_not_called()
        hub.return_value = {"answer": "A", "simulated": True}
        with patch.object(solver, "build_task1_evidence", return_value=("1A", ev, options)):
            solver.solve_task1_sample(sample, None, precomputed_track=object(), precomputed_sem={}, simulate=True)
        assert hub.call_count == 1 and hub.call_args.kwargs["choice_mode"] == "primary"


@pytest.mark.parametrize("angle,correct,wrong", [(167, "右转", "左转"), (-167, "左向", "右向"),
                                                 (360, "顺时针", "逆时针"), (-360, "逆时针", "顺时针")])
def test_turn_sign_and_unbound_loop(angle, correct, wrong):
    t = np.arange(0., 301., 3.)
    tr = track(t)
    theta = np.deg2rad(angle*t/300.)
    tr.x_m[:] = -3000*np.cos(theta)
    tr.y_m[:] = 3000*np.sin(theta)
    if abs(angle) < 200:
        tr.hdg_valid[:] = True
        tr.hdg[:] = (np.rad2deg(theta)+(180 if angle < 0 else 0)) % 360
        template = "于00时00分00.00秒至00时05分00.00秒完成一次约167°的大角度{}折返"
    else:
        template = "00时00分00秒下降至约2000米并短暂平飞，再完成{}闭合环形盘旋"
    result = solver._narrative_checks(tr, {"A": template.format(correct), "B": template.format(wrong)})
    assert "吻合" in result["A"][0] and "矛盾" in result["B"][0]


@pytest.mark.parametrize("rate,flat", [(0., True), (-2., False)])
def test_vertical_rate(rate, flat):
    t = np.arange(181.)
    prefix = "00时00分00秒至00时03分00秒"
    result = solver._narrative_checks(track(t, 2000+rate*t), {"A": prefix+"平飞", "B": prefix+"缓慢下降"})
    assert ("吻合" in result["A"][0]) == flat
    assert ("矛盾" in result["B"][0]) == flat


def test_unique_geometry_is_still_exact():
    evidence = {"mode": "snapshot", "target_regions": ["a", "b"],
                "snapshot": {"inside_regions": ["a"]}}
    opts = {"A": "目标位于区域a内", "B": "目标位于区域b内", "C": "目标不在任何待判断区域内",
            "D": "目标位于区域a、区域b内"}
    assert solver._unique_region_choice(opts, evidence) == "A"


def test_sparse_four_stage_joint_recovers_signs_across_uneven_sampling():
    # Short dense runs followed by sparse fixes in each of four stages.
    t = np.unique([i*600+x for i in range(4) for x in [*range(0, 61, 3), *range(120, 601, 60)]])
    edges = np.arange(5)*600
    tr = track(t, np.interp(t, edges, [2000, 3200, 3200, 2000, 2000]),
               np.interp(t, edges, [100, 100, 160, 160, 100]))
    sem = {"planar_segments": [seg("往返巡航", 0, 2400)]}
    for axis, wrong in [("alt", ["下降", "巡航保持", "爬升", "巡航保持"]),
                        ("spd", ["速度保持", "减速", "速度保持", "加速"])]:
        sem[axis+"_segments"] = [seg(label, edges[i], edges[i+1]) for i, label in enumerate(wrong)]
    ev = solver._sequence(tr, sem, None)
    assert [(r["alt"], r["spd"]) for r in ev["joint_timeline"]] == [
        ("爬升", "速度保持"), ("巡航保持", "加速"), ("下降", "速度保持"), ("巡航保持", "减速")]
    scores = solver._sequence_option_costs({"A": "定速爬升→加速平飞→定速下降→减速平飞",
                                             "B": "定速下降→减速平飞→定速爬升→加速平飞"}, ev)
    assert scores["A"] < scores["B"]


def test_coverage_excludes_unknown_time_and_keeps_neural_cost():
    tr = track(np.arange(201.))
    sem = {"spd_segments": [seg("速度保持", 0, 200)],
           "physics_segments": {"spd_segments": [seg("加速", 0, 55), seg("加速", 65, 120)]}}
    ev = solver._sequence(tr, sem, "spd")
    assert ev["physics_coverage"] == pytest.approx(.55)
    assert labels(ev["physics_sequence"]) == ["加速"]
    assert solver._sequence_option_costs({"A": "速度保持", "B": "加速"}, ev, head="spd") == {"A": 0., "B": 1.}


def test_noisy_straight_and_coherent_loop_precedence():
    t = np.arange(0., 301., 3.)
    jitter = np.random.default_rng(123).uniform(-14, 14, len(t))
    tr = track(t, 2000+np.minimum(t, 90)*6+jitter)
    assert labels(solver._split_straight_for_cruise(tr, seg("直线飞行", 0, 300), [])) == ["直线飞行", "巡航"]
    angle = 2*np.pi*t/t[-1]
    tr.x_m[:] = 3000*np.sin(angle)
    tr.y_m[:] = 3000*np.cos(angle)
    sem = {"planar_segments": [seg("往返巡航", 0, 300)],
           "physics_segments": {"planar_segments": [seg("盘旋绕飞", 0, 300), seg("往返巡航", 0, 300)]}}
    assert labels(solver._physics_chronological_sequence(tr, sem, "planar")) == ["盘旋绕飞"]


def test_mixed_extrema_and_disjoint_visits():
    a, b = region([800, 900]), region([200, 300])
    a["altitude_min"] = {"value": 800}
    b["altitude_max"] = {"value": 300}
    b["visits"][0].update(start_rel_t=50, end_rel_t=80)
    ev = {"regions": {"a": a, "b": b}}
    facts = solver._region_checks({"A": "区域a观测高度最小值高于区域b观测高度最大值；区域b访问完全早于区域a"}, ev)
    assert "分句1吻合" in " ".join(facts["A"]) and "分句2矛盾" in " ".join(facts["A"])


def test_interval_trend_does_not_extend_past_its_end():
    t = np.arange(0., 481., 3.)
    tr = track(t, 3000.-2*np.minimum(t, 180.)+3*np.maximum(t-180., 0.))
    checks = solver._narrative_checks(tr, {"A": "00时00分00秒至00时03分00秒持续下降"})
    assert any("吻合" in line for line in checks["A"])
    assert not any("矛盾" in line for line in checks["A"])


def test_empty_time_bins_do_not_turn_into_equal_point_blocks():
    t = np.r_[np.arange(20.), 80., 90., 100., 110., 120.]
    blocks = solver._early_time_blocks(track(t), frac=1., n_blocks=12)
    assert [row["t1"] for row in blocks] == [10, 80, 90, 100, 110, 120]


def test_p0_negated_vertical_claim_not_contradicted():
    t = np.arange(181.)
    tr = track(t, np.full_like(t, 2000.))
    checks = solver._narrative_checks(tr, {"A": "00时00分00秒至00时03分00秒保持平飞，并未持续爬升"})
    assert not any("矛盾" in line for line in checks["A"])


def test_p0_takeoff_climb_and_global_scope_not_false_contradiction():
    a = region([10., 150., 320., 500.])
    b = region([1500., 1505., 1502., 1500.])
    ev = {"regions": {"a": a, "b": b}}
    checks = solver._region_checks({
        "A": "区域a仅包含起飞阶段，未经历航路爬升阶段",
        "B": "区域a未出现滑行阶段；区域b未出现起飞阶段；全轨迹最高速度出现在起飞阶段",
    }, ev)
    assert not any("矛盾" in line for line in checks["A"])
    assert not any("矛盾" in line for line in checks["B"])


def test_p1_short_strong_edge_ramp_and_boundary_downweight():
    t = np.arange(0., 201., 2.)
    alt = np.where(t <= 10., 500. + 18. * t, 680.)
    tr = track(t, alt)
    ramps = list(solver._edge_ramps(tr, "alt"))
    assert len(ramps) == 1 and ramps[0]["label"] == "爬升" and ramps[0]["duration_s"] == 10.
    seq = solver._physics_chronological_sequence(tr, {}, "alt")
    assert labels(seq)[:2] == ["爬升", "巡航保持"]
    ev_uncovered = {
        "alt_segments": [dict(seg("爬升", 0, 12), confidence=.92), dict(seg("巡航保持", 12, 200), confidence=.95)],
        "physics_sequence": [dict(seg("巡航保持", 12, 200), confidence=.90)],
        "physics_coverage": 0.94,
    }
    costs = solver._sequence_option_costs({"A": "爬升→巡航保持", "B": "巡航保持"}, ev_uncovered, head="alt")
    # Downweighted physics (0.45 vs 0.55 neural) keeps neural boundary climb ahead of pure cruise.
    assert costs["A"] < costs["B"]


@pytest.mark.parametrize("detail,hard", [
    ("矛盾 净转-120°", True), ("矛盾 净转+119.9°", False), ("待核 净转-170°", False),
    ("矛盾 净位移方向165°", True), ("矛盾 速度端点", True), ("矛盾 速度实测", True),
    ("矛盾 航向30°偏差中位65°", True), ("矛盾 航向30°偏差中位60°", False),
    ("矛盾 均速", True), ("矛盾 后180秒高度变化", True), ("矛盾 存在明显高度变化", True),
])
def test_objective_contradiction_thresholds(detail, hard):
    assert solver._hard_1a_contradiction(detail) is hard


def test_bounded_cruise_denial_and_gaps():
    t = np.arange(181.)
    prefix = "00时00分00秒至00时03分00秒巡航，"
    options = {"A": prefix+"未出现明显高度提升", "B": prefix+"并未发生显著高度变化"}
    for h in (2000+2*t, 2000+4*np.minimum(t, 180-t)):
        tr = track(t, h)
        checks = solver._narrative_checks(tr, options)
        assert solver._hard_conflict_options("1A", options, {"option_claim_checks": checks}) == set(options)
        tr.alt_valid[60:120] = False
        uncertain = solver._narrative_checks(tr, options)
        assert all(line.startswith("待核") for rows in uncertain.values() for line in rows)
    checks = solver._narrative_checks(track(t), options)
    assert all(rows[0].startswith("吻合") for rows in checks.values())
    descent = solver._narrative_checks(track(t, 2400-2*t), options)
    assert all(line.startswith("待核") for line in descent["A"])


@pytest.mark.parametrize("text,conflict", [
    ("区域a仅包含一个阶段，即初始爬升；区域a存在航路爬升", True),
    ("区域a仅包含单一阶段，即航路爬升；区域a存在初始爬升", True),
    ("区域a只包含一个阶段：初始爬升，最高速度处于航路下降阶段", True),
    ("区域a处于巡航阶段，而非航路爬升阶段；区域a存在航路爬升", True),
    ("区域a处于巡航阶段，而不是处于航路爬升阶段", False),
    ("区域a第1次访问仅包含一个阶段，即初始爬升；第2次访问存在航路爬升", False),
])
def test_scoped_phase_exclusions(text, conflict):
    assert bool(solver._internal_region_contradictions(text)) is conflict


def test_no_visit_positive_and_negative():
    ev = {"regions": {"a": {"visits": [], "visited": False}}}
    rows = solver._region_checks({"A": "区域a也被进入", "B": "区域a未被进入", "C": "区域a包含进近阶段",
                                  "D": "区域a没有出现超速", "E": "区域a触发了高度违规"}, ev)
    assert all("矛盾 a共0次访问" in rows[k][0] for k in "ACE")
    assert "吻合" in rows["B"][0] and not rows["D"]


def test_touchdown_rollout_not_airborne_descent():
    a = region([1631, 900, 300, 0], [53, 44, 32, 17])
    options = {"A": "区域a进近→着陆，未经历航路下降", "B": "区域a进近→航路下降", "C": "区域a未出现着陆"}
    checks = solver._region_checks(options, {"regions": {"a": a}})
    assert checks["A"] and all("吻合" in line for line in checks["A"])
    assert all("矛盾" in checks[k][0] and "接地" in checks[k][0] for k in "BC")
    for h, speed in [(80, 17), (0, 35)]:
        a["visits"][0]["visit_profile"][-1][1:3] = [h, speed]
        assert not solver._visit_trend(a["visits"][0])["landing"]


def test_entry_exit_reversal_and_visit_scope():
    a = region([1000, 1200, 1400, 1420, 1400, 1200, 1000])
    b = region([1500]*7)
    b["visits"].append(a["visits"][0])
    checks = solver._region_checks({
        "A": "区域a进入时平飞，离开时航路爬升",
        "B": "区域a未经历航路下降；区域a不含航路爬升；区域a仅包含一个阶段，即进近",
        "C": "区域b第1次访问前半段航路爬升，后半段航路下降",
        "D": "区域b第2次访问入区时航路爬升，出区时航路下降",
    }, {"regions": {"a": a, "b": b}})
    assert [sum("矛盾" in s for s in checks[k]) for k in "ABCD"] == [2, 3, 2, 0]


def test_visit_maneuvers_clipped_before_violation_intersections():
    tr = track(np.arange(101.))
    st = dict(visited=True, intervals_rel=[(10, 40, 30), (60, 80, 20)], dwell_seconds=50,
              speed_violation_seconds=25, altitude_violation_seconds=20,
              speed_violation_intervals_rel=[(10, 15), (30, 40), (60, 70)],
              altitude_violation_intervals_rel=[(25, 40), (75, 80)],
              speed_min=None, speed_max=None, altitude_min=None, altitude_max=None)
    sem = {"physics_segments": {"planar_segments": [seg("盘旋绕飞", 0, 35), seg("直线飞行", 35, 100)]},
           "planar_segments": [seg("八字绕飞", 0, 100)]}
    with patch.object(solver.geo_engine, "evaluate_region_rules", return_value={"regions": {"a": st}}), \
         patch.object(solver, "_task1_flight_phases", return_value=[]):
        ev = solver._region_rules(tr, sem, [], "")
    first, last = [v["maneuver_summary"] for v in ev["regions"]["a"]["visits"]]
    assert first["physics_planar"] == [["盘旋绕飞", 10, 35, 10, 10], ["直线飞行", 35, 40, 5, 5]]
    assert last["physics_planar"][0] == ["八字绕飞", 60, 80, 10, 5]
    assert last["straightness"] == 1 and first["abs_turn"] == 0
    assert "maneuver_summary" in solver.prompts.build_task1_region_rules_messages("", ev)[1]["content"]


def test_sparse_dp_joint_geometry_and_vertical_sign():
    # Each stage has a dense opening and a long interval between later fixes.
    offsets = np.r_[np.arange(16)*3, np.arange(1, 17)*60]
    t = np.r_[np.concatenate([i*1020+offsets for i in range(4)]), 4080]
    edges = np.arange(5)*1020
    tr = track(t, np.interp(t, edges, [2000, 2800, 2800, 2800, 1800]),
               np.interp(t, edges, [160, 100, 100, 140, 140]))
    # Two parallel straight legs with semicircular ends between straight stages.
    theta = np.linspace(0, np.pi, 9)
    x = np.r_[np.linspace(0, 4000, 9), 4000+600*np.sin(theta[1:]),
              np.linspace(4000, 0, 9)[1:], -600*np.sin(theta[1:])]
    y = np.r_[np.zeros(9), 600*(1-np.cos(theta[1:])), np.full(8, 1200), 600*(1+np.cos(theta[1:]))]
    tr.x_m[:] = np.r_[np.arange(-32, 0)*400, x, np.arange(1, 65)*400]
    tr.y_m[:] = np.r_[np.zeros(32), y, np.zeros(64)]
    options = {"A": "减速爬升→定速定高跑道巡逻→加速平飞→定速下降",
               "B": "减速爬升→定速定高八字绕飞→加速平飞→定速下降",
               "C": "减速平飞→定速定高跑道巡逻→加速平飞→定速下降"}
    parsed = solver._parse_option_sequences(options)
    scores, profiles = solver._dp_stage_alignment(tr, parsed, None)
    assert scores["A"] < min(scores["B"], scores["C"])
    assert [row[2] for row in profiles["A"]] == list(edges[1:])
    assert profiles["A"][0][3] > 600 and profiles["A"][0][4] < -40
    assert profiles["A"][1][6] > 300 and profiles["A"][1][7] > .9
    options["D"] = options["A"]
    sample = {"文本查询": "三层联合\n" + "\n".join(f"{k}. {v}" for k, v in options.items())}
    sem = {h+"_segments": [seg(label, 0, t[-1])] for h, label in
           zip(solver._HEADS, ("直线飞行", "巡航保持", "速度保持"))}
    _, ev, _ = solver.build_task1_evidence(sample, tr, sem)
    assert ev["dp_alignment_cost"]["A"] == scores["A"]
    assert ev["stage_physical_profile"]["A"] == profiles["A"]
    changed = solver._remap_evidence(ev, dict(zip("ABCD", "BCDA")))
    assert changed["dp_alignment_cost"]["D"] == scores["A"]
    assert changed["stage_physical_profile"]["D"] == profiles["A"]
    solver.prompts.build_task1_seq_messages("", changed)


def test_planar_tie_adds_dp_evidence_without_changing_scores():
    tr = track(np.arange(121.))
    sample = {"文本查询": "平面机动过程\nA. 直线飞行\nB. 直线\nC. 盘旋绕飞\nD. 八字绕飞"}
    sem = {"planar_segments": [seg("直线飞行", 0, 120)]}
    _, ev, _ = solver.build_task1_evidence(sample, tr, sem)
    assert ev["option_alignment_cost"]["A"] == ev["option_alignment_cost"]["B"] == 0
    assert ev["dp_alignment_cost"]["A"] < ev["dp_alignment_cost"]["D"]
    assert set(ev["stage_physical_profile"]) == {"A", "B"}


def test_joint_dp_weights_and_missing_scalar_profile():
    tr = track(np.arange(101.))
    tr.alt_valid[:] = False
    ev = {"joint_timeline": [dict(seg("直线飞行", 0, 100), planar="直线飞行", alt=None, spd="速度保持")],
          "time_blocks_12": [{}]*12, "blocks_8": [{}]*8}
    with patch.object(solver, "_sequence_distance", return_value=.6), \
         patch.object(solver, "_observed_joint_cost", side_effect=[.2, .4]):
        score = solver._sequence_option_costs({"A": "加速爬升"}, ev, track=tr)["A"]
    assert score == pytest.approx(.45*.6 + .25*.3 + .30*ev["dp_alignment_cost"]["A"])
    assert ev["stage_physical_profile"]["A"][0][3] is None
    json.dumps(ev, allow_nan=False)


def test_dp_figure_eight_and_periodic_scalars():
    t = np.arange(129.)
    theta = 2*np.pi*t/t[-1]
    tr = track(t, 2000+300*np.sin(2*theta), 100+20*np.sin(2*theta))
    tr.x_m[:] = 2000*np.sin(theta)
    tr.y_m[:] = 1000*np.sin(2*theta)
    for axis, expected in [("planar", "八字绕飞"), ("alt", "高度周期波动"), ("spd", "速度周期波动")]:
        candidates = {k: [k] for k in solver.neural_segmenter.HEADS[axis]}
        scores, _ = solver._dp_stage_alignment(tr, candidates, axis)
        assert min(scores, key=scores.get) == expected


def test_v8_audit_p1_1a_negation_modifiers_and_de_denial():
    t = np.arange(0., 181., 3.)
    tr = track(t, 2000. + 2. * t)
    prefix = "00时00分00秒至00时03分00秒"
    checks = solver._narrative_checks(tr, {
        "A": prefix + "未保持平飞，持续爬升",
        "B": prefix + "并非始终平飞",
        "C": prefix + "未出现明显的高度提升",
    })
    assert not any(solver._hard_1a_contradiction(x) for x in checks["A"])
    assert not any(solver._hard_1a_contradiction(x) for x in checks["B"])
    assert any(solver._hard_1a_contradiction(x) for x in checks["C"])


def test_v8_audit_p1_1c_temporal_contrast_and_negated_zero_visit():
    text = "区域a进入时处于航路巡航阶段，而非航路爬升阶段；随后进入航路爬升阶段"
    assert not solver._internal_region_contradictions(text)
    empty_b = dict(visited=False, visits=[], speed_violation_seconds=0., altitude_violation_seconds=0.,
                   speed_violation_intervals_rel=[], altitude_violation_intervals_rel=[])
    ev = {"regions": {"a": region([2000., 2005., 2300., 2650.]), "b": empty_b}}
    res = solver._region_checks({
        "A": "区域a进入时处于航路巡航阶段，而非航路爬升阶段；区域b不曾被进入",
    }, ev)
    assert not any("矛盾" in line for line in res["A"])


def test_v8_audit_p2_subset_remap_filters_excluded_options():
    ev = {"option_claim_checks": {"A": ["a"], "B": ["b"], "C": ["c"], "D": ["矛盾"]},
          "min_cost_options": ["B", "D"]}
    remapped = solver._remap_evidence(ev, {"A": "A", "B": "B", "C": "C"})
    assert set(remapped["option_claim_checks"]) == {"A", "B", "C"}
    assert remapped["min_cost_options"] == ["B"]
