"""Clock-relative, offline regression cases for Task 1 evidence and voting."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import task1_solver as solver
from track_cleaner import clean_track_from_arrays


def flight(times, alt=220., spd=60., stationary=False):
    t = np.asarray(times, dtype=float)
    lon = np.zeros_like(t) if stationary else t / 2000.
    return clean_track_from_arrays("synthetic", t, lon, np.zeros_like(t),
                                   np.broadcast_to(alt, t.shape), np.broadcast_to(spd, t.shape))


def stage(label, a, b):
    return dict(label=label, start_rel_t=a, end_rel_t=b, duration_s=b-a, confidence=.9)


@pytest.mark.parametrize("start", ["后", "起", "开始"])
@pytest.mark.parametrize("end", ["直至", "至", "到"])
def test_stationary_interval_binds_embedded_claim(start, end):
    tr = flight([0, 50, 90, 150, 220, 270, 300], spd=0., stationary=True)
    claim = f"00时00分0秒{start}速度保持约51 m/s{end}00时05分0秒"
    assert list(solver._claim_spans(claim, tr)) == [(0., 300., "速度保持约51 m/s")]
    checks = solver._narrative_checks(tr, {"A": claim, "B": claim.replace("速度保持约51 m/s", "持续向东滑行")})
    assert solver._hard_conflict_options("1A", checks, {"option_claim_checks": checks}) == {"A", "B"}


def test_unbounded_prose_and_gaps_do_not_make_intervals():
    tr = flight([0, 10, 280, 300], spd=0., stationary=True)
    claim = "00时00分后速度保持80 m/s"
    assert not list(solver._claim_spans(claim, tr))
    assert not list(solver._claim_spans(claim + "。随后至00时05分", tr))
    checks = solver._narrative_checks(tr, {"A": claim + "直至00时05分"})
    assert not any("矛盾" in row for row in checks["A"])


def numeric(text, alt, speed=60.):
    tr = flight(np.arange(11.), np.linspace(*alt, 11), np.broadcast_to(speed, (11,)))
    return solver._numeric_claim(tr, np.arange(11), text, solver._MEASURE.search(text), False)


@pytest.mark.parametrize("observed,claim,status", [
    ((190., 221.), "高度228至259米", "矛盾"),
    ((42., 50.), "高度59至65米", "矛盾"),
    ((100., 105.), "高度90至94米", "待核"),
    ((100., 103.), "高度90至95米", "吻合"),
    ((0., 5.), "高度0至10米", "吻合"),
    ((92., 109.), "高度100至105米", "吻合"),
    ((91., 109.), "高度100至105米", "待核"),
    ((310., 360.), "高度320至340米", "吻合"),
    ((380., 400.), "高度410至420米", "待核"),
    ((550., 640.), "高度570至610米", "吻合"),
])
def test_altitude_envelopes(observed, claim, status):
    assert numeric(claim, observed)[0] == status


@pytest.mark.parametrize("observed,limit", [((80., 128.), "下限"), ((105., 150.), "上限")])
def test_range_breach_detected_with_overlap(observed, limit):
    status, note = numeric("高度100至130米", observed)
    assert status == "矛盾" and limit in note


@pytest.mark.parametrize("unit", ["m/s", "km/h", "公里/小时"])
def test_speed_breach_in_matching_units(unit):
    status, note = numeric("速度157–224 " + unit, (200., 200.), np.linspace(41., 70., 11))
    assert status == "矛盾" and "上限" in note
    assert numeric("速度145–255 " + unit, (200., 200.), np.linspace(41., 70., 11))[0] == "吻合"


def phase(name, start, end, speed=0., altitude=0.):
    return dict(flight_phase=name, start_rel_t=start, end_rel_t=end,
                speed_violation={"overlap_s": speed}, altitude_violation={"overlap_s": altitude})


def visit(*phases):
    return dict(start_rel_t=phases[0]["start_rel_t"], end_rel_t=phases[-1]["end_rel_t"],
                phases=list(phases))


def region_facts(claim, region, track=None):
    return solver._region_checks({"A": "区域a" + claim}, {"regions": {"a": region}}, track)["A"]


@pytest.mark.parametrize("kind,word", [("speed", "超速"), ("altitude", "高度违规")])
def test_all_occurrences_and_violation_types(kind, word):
    first = phase("进近", 0., 80.)
    other = phase("航路巡航", 80., 180.)
    last = phase("进近", 300., 360.)
    region = {"visits": [visit(first, other), visit(last)]}
    claim = f"在进近阶段内存在{word}记录"
    assert not region_facts(claim, region)
    other[kind+"_violation"]["overlap_s"] = 12.
    assert "矛盾" in region_facts(claim, region)[0]
    assert not region_facts(claim.replace("存在", "不存在"), region)
    assert not region_facts(claim.replace("进近", "滑行"), region)
    last[kind+"_violation"]["overlap_s"] = .01
    assert not region_facts(claim, region)
    assert "矛盾" in region_facts("第一次访问" + claim, region)[0]
    del last[kind+"_violation"]
    assert not region_facts(claim, region)


@pytest.mark.parametrize("metric,key", [("最低速度", "speed_min"), ("最高速度", "speed_max"),
                                         ("最低高度", "altitude_min"), ("最高高度", "altitude_max")])
@pytest.mark.parametrize("time_field", ["time_rel", "t_rel"])
def test_extremum_compared_to_phase_edges(metric, key, time_field):
    r = {"visits": [visit(phase("航路巡航", 0., 120.), phase("进近", 120., 200.))],
         key: {time_field: 145., "value": 65.}}
    prefix = metric + "出现在进近阶段"
    assert "矛盾" in region_facts(prefix + "开始之前", r)[0]
    assert "吻合" in region_facts(prefix + "开始之后", r)[0]
    assert "吻合" in region_facts(prefix + "结束之前", r)[0]
    r["visits"].append(visit(phase("进近", 300., 350.)))
    assert "阶段估计" in region_facts(prefix + "开始之后", r)[0]


@pytest.mark.parametrize("label", ["航迹8字形机动", "盘旋机动", "跑道形机动"])
@pytest.mark.parametrize("kind,word", [("speed", "速度"), ("altitude", "高度")])
def test_ordinal_onset_checks_dual_windows_and_skips_missing_fixes(label, kind, word):
    tr = flight(np.arange(401.))
    tr.pos_outlier[205] = True
    v = visit(phase("航路下降", 180., 265.))
    r = {"visits": [visit(phase("进近", 0., 120.)), v],
         kind+"_violation_intervals_rel": [(10., 35.), (200., 215.)]}
    claim = f"中第二个{word}违规区间的起始时刻处于{label}阶段之内"
    with patch.object(solver, "_motion_metrics", wraps=solver._motion_metrics) as metrics:
        assert "矛盾" in region_facts(claim, r, tr)[0]
        assert metrics.call_count == 2
        assert 205 not in metrics.call_args_list[0].args[1]
    assert not region_facts(claim.replace("第二个", "第三个"), r, tr)
    tr.pos_outlier[140:321] = True
    assert not region_facts(claim, r, tr)


@pytest.mark.parametrize("straight,turn,conflict", [(.86, 79.9, True), (.859, 10., False), (.99, 80., False)])
def test_maneuver_thresholds(straight, turn, conflict):
    tr = flight(np.arange(401.))
    v = visit(phase("进近", 0., 400.))
    with patch.object(solver, "_motion_metrics", return_value={"straightness": straight, "abs_turn_deg": turn}):
        assert bool(solver._violation_start_motion(tr, v, 160.)) == conflict


def test_turn_before_violation_onset_not_falsely_refuted():
    # A violation onset right as a large figure-8 / loop exits into straight flight must NOT
    # be contradicted just because the post-onset tail is straight (prevents false positive on A).
    tr = flight(np.arange(301.))
    tr.y_m[:100] = 1200.*np.sin(np.linspace(0, 2*np.pi, 100))
    v = visit(phase("进近", 0., 300.))
    v["maneuver_summary"] = {"physics_planar": [["直线飞行", 100., 250., 0., 0.]]}
    assert solver._violation_start_motion(tr, v, 100.) is None


@pytest.mark.parametrize("head,hold,ramp", [("alt", "巡航保持", "爬升"), ("spd", "速度保持", "减速")])
@pytest.mark.parametrize("duration,tail,sparse,keep", [(400, 44, False, False), (400, 45, False, True),
                                                        (3000, 100, False, False), (400, 60, True, False)])
def test_remove_only_overlay_residue(head, hold, ramp, duration, tail, sparse, keep):
    tr = flight(np.arange(duration+1))
    end = duration-tail
    if sparse:
        getattr(tr, head+"_valid")[end:-3] = False
    background = stage(hold, 0, duration)
    rows = [background, stage(ramp, end-80, end)]
    sem = {"physics_segments": {head+"_segments": rows}}
    result = solver._physics_chronological_sequence(tr, sem, head)
    assert [r["label"] for r in result] == [hold, ramp] + ([hold] if keep else [])
    assert background == stage(hold, 0, duration)
    separate = [(2, stage(ramp, 0., 100.)), (1, stage(hold, 100., 125.))]
    assert len(solver._overlay_stages(separate, track=tr, head=head)) == 2


def loop_track(separator=False):
    tr = flight(np.arange(257.))
    angle = np.linspace(0, 4*np.pi, 256, endpoint=False)
    if separator:
        angle = np.r_[np.linspace(0., 2*np.pi, 96, endpoint=False), np.zeros(64),
                      np.linspace(0., 2*np.pi, 96, endpoint=False)]
    tr.x_m[1:] = np.cumsum(60.*np.cos(angle))
    tr.y_m[1:] = np.cumsum(60.*np.sin(angle))
    return tr


@pytest.mark.parametrize("label", ["跑道巡逻", "盘旋绕飞", "八字绕飞"])
@pytest.mark.parametrize("joint", [True, False])
def test_repeat_maneuver_cost_depends_on_separator(label, joint):
    state = (label, "巡航保持", "速度保持") if joint else label
    states = {"A": [state, state]}
    head = None if joint else "planar"
    original = solver._dp_planar_costs
    with patch.object(solver, "_dp_planar_costs") as costs:
        def neutral_geometry(track, ix, a, b):
            _, motion = original(track, ix, a, b)
            return {label: np.zeros_like(a, dtype=float), "直线飞行": np.ones_like(a)}, motion
        costs.side_effect = neutral_geometry
        continuous, _ = solver._dp_stage_alignment(loop_track(), states, head)
        separate, _ = solver._dp_stage_alignment(loop_track(True), states, head)
    assert continuous["A"] > separate["A"] + .05
    assert separate["A"] == pytest.approx(0.)


def test_racetrack_prefix_not_counted_twice():
    tr = loop_track()
    states = {"A": ["巡航", "直线飞行", "跑道巡逻"], "B": ["直线飞行", "直线飞行", "跑道巡逻"]}
    scores, _ = solver._dp_stage_alignment(tr, states, "planar")
    assert scores["A"] > scores["B"]


@pytest.mark.parametrize("missing", [None, np.nan, np.inf])
def test_partial_dynamic_alignment_does_not_bias_comparable_costs(missing):
    opts = dict(zip("ABCD", ["爬升", "下降", "巡航保持", "高度周期波动"]))
    evidence = {"alt_segments": [stage("爬升", 0, 300)], "dp_alignment_cost": dict(zip(opts, [.5, 0., .1, missing]))}
    assert solver._sequence_option_costs(opts, evidence, head="alt") == dict(zip(opts, [0., 1., 1., 1.]))


def test_single_head_cost_fuses_once_and_breaks_edit_tie():
    tr = flight(np.arange(241.), spd=np.linspace(100., 70., 241))
    opts = dict(zip("ABCD", ["加速", "减速", "速度保持", "阶梯型加速"]))
    evidence = {"spd_segments": [stage("速度周期波动", 0., 240.)]}
    with patch.object(solver, "_dp_stage_alignment", wraps=solver._dp_stage_alignment) as dp:
        scores = solver._sequence_option_costs(opts, evidence, head="spd", track=tr)
    assert dp.call_count == 1
    assert min(scores, key=scores.get) == min(evidence["dp_alignment_cost"], key=evidence["dp_alignment_cost"].get) == "B"
    assert scores["B"] < 1.


@pytest.mark.parametrize("change,label", [(-5., "减速"), (5., "加速")])
def test_gradual_change_outweighs_speed_hold_with_noisy_turns(change, label):
    block = dict(straightness=.55, net_turn_deg=45., abs_turn_deg=820.,
                 spd_slope_ms2=change/600., spd_start=70., spd_end=70.+change, alt_slope_ms=1.)
    def cost(speed):
        return solver._observed_joint_cost([("直线飞行", "爬升", speed)], [block])
    assert cost(label) < cost("速度保持")
    times = np.arange(601.)
    tr = flight(times, spd=70. + change*times/600.)
    row = dict(start_rel_t=0., end_rel_t=600., spd="速度保持")
    assert solver._joint_speed_trend(tr, row)["spd"] == label
    assert row["spd"] == "速度保持"
    tr.spd[:] = 70. + np.sin(times/8.)
    assert solver._joint_speed_trend(tr, row)["spd"] == "速度保持"


@pytest.mark.parametrize("direction", [-1, 1])
def test_subthreshold_blocks_form_a_gradual_ramp_but_not_across_a_gap(direction):
    blocks = [dict(t0=100*i, t1=100*(i+1), spd_start=70.+direction*2*i,
                   spd_end=70.+direction*2*(i+1), spd_slope_ms2=.02*direction,
                   straightness=.5, net_turn_deg=35., abs_turn_deg=700.) for i in range(3)]
    label = "加速" if direction > 0 else "减速"

    def cost(speed):
        return solver._observed_joint_cost([("盘旋绕飞", None, speed)], blocks)

    assert cost(label) < cost("速度保持")
    blocks[-1].update(t0=400, t1=500)
    assert cost(label) > cost("速度保持")


OPTIONS = dict(zip("ABCD", "甲乙丙丁"))
SAMPLE = {"样本编号": "synthetic", "文本查询": "选择\nA.甲\nB.乙\nC.丙\nD.丁"}


def votes(kind, checks, answers):
    evidence = {"option_claim_checks": checks, "phase_contrasts": [[1]]}
    if kind == "1C":
        evidence.update(regions={}, ground_milestones_rel={}, track_speed_max=None,
                        cross_region_timing=dict(first_speed_violations=[], first_altitude_violations=[],
                                                 earlier_first_speed_violation=[], earlier_first_altitude_violation=[],
                                                 phase_switches=[]))
    replies = [{"answer": v} if isinstance(v, str) else v for v in answers]
    with patch.object(solver, "build_task1_evidence", return_value=(kind, evidence, OPTIONS)), \
            patch.object(solver, "call_llm_json", side_effect=replies) as hub, patch("builtins.print") as output:
        result = solver.solve_task1_sample(SAMPLE, None, precomputed_track=object(), precomputed_sem={}, simulate=False)
    calls = hub.call_args_list
    assert all(c.kwargs["enable_thinking"] and c.kwargs["max_tokens"] == 3072 for c in calls)
    assert len({c.kwargs["deadline"] for c in calls}) == 1
    assert len({c.args[0][0]["content"] for c in calls}) == 1
    metric = json.loads(output.call_args.args[0].removeprefix("[METRIC] "))
    return result["结果"], calls, metric


@pytest.mark.parametrize("kind", ["1A", "1C"])
@pytest.mark.parametrize("initial,other", [(["待核"], []), (["吻合"], ["吻合", "吻合"]),
                                           ([], ["吻合", "吻合", "矛盾 实测不符"])])
def test_clean_agreement_stops_at_two(kind, initial, other):
    winner, calls, metric = votes(kind, {"A": initial, "B": other}, "AD")
    assert (winner, len(calls), metric["tiebreak"]) == ("A", 2, "agree2")


@pytest.mark.parametrize("kind", ["1A", "1C"])
@pytest.mark.parametrize("checks,answers,expected", [
    ({"A": ["待核"], "C": ["吻合", "吻合"]}, "ADC", "A"),
    ({"A": ["矛盾 实测偏差"]}, "ADA", "C"),
    ({}, "AAD", "B"),
])
def test_justified_third_vote(kind, checks, answers, expected):
    winner, calls, _ = votes(kind, checks, answers)
    assert len(calls) == 3 and winner == expected
    assert "独立逐项" in calls[-1].args[0][-1]["content"].splitlines()[-1]


@pytest.mark.parametrize("kind", ["1A", "1C"])
def test_focus_fourth_vote_filters_question_and_evidence(kind):
    checks = {"A": [], "B": ["吻合"], "C": [], "D": ["排除标记"]}
    winner, calls, metric = votes(kind, checks, "AAAB")
    assert (winner, len(calls), metric["votes"]) == ("B", 4, 4)
    assert calls[-1].kwargs["sample_id"].endswith(":vote4")
    user = calls[-1].args[0][-1]["content"]
    assert "D. 丁" not in user and "排除标记" not in user
    assert "A. 甲\nB. 乙\nC. 丙" in user and "['A', 'B', 'C']" in user.splitlines()[-1]


@pytest.mark.parametrize("checks,expected", [
    ({"A": ["吻合", "吻合"], "B": ["吻合"]}, "A"),
    ({"A": ["吻合"], "B": ["吻合"]}, "B"),
    ({"C": ["矛盾 推断", "吻合", "吻合"]}, "B"),
    ({}, "C"),
])
@pytest.mark.parametrize("reply", [TimeoutError(), "D"])
def test_unresolved_focus_uses_contradictions_support_and_recency(checks, expected, reply):
    winner, calls, metric = votes("1A", checks, ["A", "A", "A", reply])
    assert len(calls) == 4 and winner == expected
    assert (metric["votes"], metric["tiebreak"]) == (3, "clean_tiebreak")


def test_expired_deadline_skips_focus():
    evidence = {"option_claim_checks": {"B": ["吻合"]}}
    with patch.object(solver.time, "monotonic", side_effect=[0., 1., 3.]), \
            patch.object(solver, "call_llm_json", return_value={"answer": "A"}) as hub:
        result = solver._self_consistent_choice(SAMPLE, "1A", evidence, OPTIONS, "A", 2.)
    assert hub.call_count == 2 and result == ("B", 3, "clean_tiebreak")


def test_conflict_subset_instruction_is_user_suffix():
    winner, calls, _ = votes("1A", {"A": ["矛盾 实测速度"]}, "ADCB")
    assert len(calls) == 4 and winner == "B"
    assert "['B', 'C', 'D']" in calls[-1].args[0][-1]["content"].splitlines()[-1]
    assert "A. 甲" not in calls[-1].args[0][-1]["content"]


def test_clear_non_thinking_choice_keeps_small_budget():
    ev = {"option_alignment_cost": dict(zip("ABCD", [.01, .6, .7, .8])), "min_cost_options": ["A"]}
    with patch.object(solver, "build_task1_evidence", return_value=("1B", ev, OPTIONS)), \
            patch.object(solver, "call_llm_json", return_value={"answer": "A"}) as hub:
        solver.solve_task1_sample(SAMPLE, None, precomputed_track=object(), precomputed_sem={}, simulate=False)
    assert hub.call_count == 1 and not hub.call_args.kwargs["enable_thinking"]
    assert hub.call_args.kwargs["max_tokens"] == 384
